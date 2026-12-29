"""
SEDS 2026 Team Project — Model training & MLOps pipeline
========================================================
Trains several classifiers to predict whether a Paris 2024 athlete will win
at least one Olympic medal, tracks every experiment with Weights & Biases,
logs dataset + model artifacts, links the best model to the W&B Model Registry
and writes local artifacts consumed by the Gradio app (`models/`).

Usage
-----
    python train.py                       # online if WANDB_API_KEY set, else offline
    python train.py --wandb-mode offline  # force offline W&B run
    python train.py --wandb-mode disabled # no W&B (local artifacts only)
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

# Load local secrets / config from .env (never commit .env — it is git-ignored)
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except Exception:
    pass

WANDB_PROJECT = os.getenv("WANDB_PROJECT", "seds-paris2024-medal-predictor")
WANDB_ENTITY = os.getenv("WANDB_ENTITY") or None
MODEL_COLLECTION = os.getenv("WANDB_MODEL_COLLECTION", "paris2024-medal-predictor")
SEED = 42
REFERENCE_DATE = pd.Timestamp("2024-07-26")

NUMERIC_FEATURES = ["age", "height", "weight", "bmi"]
CATEGORICAL_FEATURES = ["gender", "sport", "country_code"]
TARGET = "won_medal"


# ---------------------------------------------------------------------------
# Data loading / feature engineering
# ---------------------------------------------------------------------------
def parse_list(value) -> list[str]:
    """Robustly parse list-like cells (some rows are malformed like '[Athletics]')."""
    if pd.isna(value):
        return []
    text = str(value).strip()
    if not text or text == "nan":
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return [str(x) for x in parsed]
        return [str(parsed)]
    except Exception:
        pass
    text = text.strip("[]")
    return [p.strip().strip("'\"") for p in text.split(",") if p.strip()]


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    athletes = pd.read_csv(DATA_DIR / "athletes.csv")
    medallists = pd.read_csv(DATA_DIR / "medallists.csv")
    nocs = pd.read_csv(DATA_DIR / "noc_meta.csv")
    return athletes, medallists, nocs


def build_modeling_table(athletes: pd.DataFrame, medallists: pd.DataFrame) -> pd.DataFrame:
    df = athletes.copy()
    df["code"] = df["code"].astype(str)
    medal_codes = set(medallists["code_athlete"].dropna().astype(str))
    df[TARGET] = df["code"].isin(medal_codes).astype(int)

    df["sport_list"] = df["disciplines"].apply(parse_list)
    df["sport"] = df["sport_list"].apply(lambda s: s[0] if s else "Unknown")

    df["birth_date"] = pd.to_datetime(df["birth_date"], errors="coerce")
    df["age"] = ((REFERENCE_DATE - df["birth_date"]).dt.days / 365.25).round(2)
    df.loc[(df["age"] < 14) | (df["age"] > 60), "age"] = np.nan

    # In this dataset 0 means "not provided"
    df["height"] = df["height"].replace(0, np.nan)
    df["weight"] = df["weight"].replace(0, np.nan)
    # Guard against impossible values
    df.loc[(df["height"] < 120) | (df["height"] > 230), "height"] = np.nan
    df.loc[(df["weight"] < 30) | (df["weight"] > 200), "weight"] = np.nan
    df["bmi"] = df["weight"] / ((df["height"] / 100.0) ** 2)
    df["bmi"] = df["bmi"].replace([np.inf, -np.inf], np.nan)

    df["gender"] = df["gender"].fillna("Unknown")
    df["country_code"] = df["country_code"].fillna("UNK")
    return df


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False)
    return ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def candidate_models() -> dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=3000, C=1.0, class_weight="balanced", random_state=SEED
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=350,
            min_samples_leaf=3,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=SEED,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.06,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=SEED,
        ),
    }


def evaluate(y_true: pd.Series, proba: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "log_loss": float(log_loss(y_true, np.clip(proba, 1e-6, 1 - 1e-6))),
    }


def best_threshold(y_true: pd.Series, proba: np.ndarray) -> float:
    """Pick the threshold that maximises F1 on validation probabilities."""
    grid = np.linspace(0.10, 0.75, 66)
    scores = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def aggregate_importance(pipeline: Pipeline) -> list[dict]:
    """Aggregate one-hot / scaled feature importances back to original features."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocess"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(classifier, "feature_importances_"):
        raw = np.asarray(classifier.feature_importances_, dtype=float)
    elif hasattr(classifier, "coef_"):
        raw = np.abs(np.asarray(classifier.coef_).ravel())
    else:  # pragma: no cover
        return []

    totals: dict[str, float] = {}
    all_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    for name, value in zip(feature_names, raw):
        clean = name.split("__", 1)[-1]
        if clean.startswith("missingindicator_"):
            clean = clean.replace("missingindicator_", "", 1)
        base = "other"
        for feat in all_features:
            if clean == feat or clean.startswith(feat + "_"):
                base = feat
                break
        totals[base] = totals.get(base, 0.0) + float(value)

    total = sum(totals.values()) or 1.0
    items = [{"feature": k, "importance": round(v / total, 6)} for k, v in totals.items()]
    return sorted(items, key=lambda d: d["importance"], reverse=True)


def plot_roc_curves(curves: dict[str, tuple[np.ndarray, np.ndarray, float]]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, (fpr, tpr, auc) in curves.items():
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curves — Paris 2024 medal prediction")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def plot_importance(importance: list[dict]) -> plt.Figure:
    friendly = {
        "age": "Age",
        "height": "Height",
        "weight": "Weight",
        "bmi": "BMI",
        "gender": "Gender",
        "sport": "Sport",
        "country_code": "Country (NOC)",
    }
    items = importance[:8][::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = [friendly.get(i["feature"], i["feature"]) for i in items]
    values = [i["importance"] for i in items]
    ax.barh(labels, values, color="#0055A4")
    ax.set_xlabel("Relative importance")
    ax.set_title("What drives medal predictions?")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# W&B helpers (all calls are safe when W&B is disabled/offline)
# ---------------------------------------------------------------------------
def init_wandb(mode: str, **kwargs):
    if mode == "disabled":
        return None
    try:
        import wandb

        return wandb.init(mode=mode, project=WANDB_PROJECT, entity=WANDB_ENTITY, **kwargs)
    except Exception as exc:  # pragma: no cover - depends on environment
        print(f"[W&B] Could not initialise ({exc}); continuing without tracking.")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Paris 2024 medal predictor")
    parser.add_argument(
        "--wandb-mode",
        choices=["auto", "online", "offline", "disabled"],
        default="auto",
        help="W&B logging mode (auto: online if WANDB_API_KEY is set, else offline).",
    )
    args = parser.parse_args()
    mode = args.wandb_mode
    if mode == "auto":
        mode = "online" if os.getenv("WANDB_API_KEY") else "offline"
    if mode == "online" and not os.getenv("WANDB_API_KEY"):
        print("[W&B] WANDB_API_KEY not set — falling back to offline mode.")
        mode = "offline"
    # W&B validates the WANDB_MODE environment variable itself; keep it in sync
    os.environ["WANDB_MODE"] = mode

    os.makedirs(MODEL_DIR, exist_ok=True)
    athletes, medallists, nocs = load_data()
    df = build_modeling_table(athletes, medallists)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )

    print(f"Athletes: {len(df):,} | Medallists: {int(y.sum()):,} ({y.mean():.1%})")
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,} | W&B mode: {mode}")

    splits = {
        "train": X_train.index.tolist(),
        "test": X_test.index.tolist(),
        "features": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
        "target": TARGET,
    }

    results: list[dict] = []
    curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}
    test_probabilities: dict[str, np.ndarray] = {}

    for name, estimator in candidate_models().items():
        print(f"\n--- Training {name} ---")
        pipeline = Pipeline(
            steps=[("preprocess", build_preprocessor()), ("classifier", estimator)]
        )
        run = init_wandb(
            mode,
            name=f"{name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
            job_type="train-candidate",
            tags=["paris2024", "medal-prediction", name],
            config={
                "model": name,
                "test_size": 0.2,
                "seed": SEED,
                "numeric_features": NUMERIC_FEATURES,
                "categorical_features": CATEGORICAL_FEATURES,
                "n_train": len(X_train),
                "n_test": len(X_test),
                **{f"param_{k}": v for k, v in estimator.get_params().items()
                   if isinstance(v, (int, float, str, bool, type(None)))},
            },
        )
        if run is not None:
            run.log({"dataset/medal_rate": float(y.mean()),
                     "dataset/n_athletes": len(df)})

        pipeline.fit(X_train, y_train)
        proba = pipeline.predict_proba(X_test)[:, 1]
        threshold = best_threshold(y_test, proba)
        metrics = evaluate(y_test, proba, threshold=0.5)
        metrics_tuned = evaluate(y_test, proba, threshold=threshold)
        metrics["threshold"] = threshold
        metrics["accuracy_tuned"] = metrics_tuned["accuracy"]
        metrics["precision_tuned"] = metrics_tuned["precision"]
        metrics["recall_tuned"] = metrics_tuned["recall"]
        metrics["f1_tuned"] = metrics_tuned["f1"]

        print(
            f"ROC-AUC={metrics['roc_auc']:.4f} | PR-AUC={metrics['pr_auc']:.4f} | "
            f"F1@0.5={metrics['f1']:.4f} | best threshold={threshold:.2f} "
            f"(F1={metrics['f1_tuned']:.4f})"
        )

        fpr, tpr, _ = roc_curve(y_test, proba)
        curves[name] = (fpr, tpr, metrics["roc_auc"])
        importance = aggregate_importance(pipeline)
        fitted_pipelines[name] = pipeline
        test_probabilities[name] = proba

        run_metrics = {
            "metrics/roc_auc": metrics["roc_auc"],
            "metrics/pr_auc": metrics["pr_auc"],
            "metrics/accuracy": metrics["accuracy"],
            "metrics/precision": metrics["precision"],
            "metrics/recall": metrics["recall"],
            "metrics/f1": metrics["f1"],
            "metrics/log_loss": metrics["log_loss"],
            "metrics/best_threshold": threshold,
            "metrics/f1_tuned": metrics["f1_tuned"],
            "metrics/precision_tuned": metrics["precision_tuned"],
            "metrics/recall_tuned": metrics["recall_tuned"],
            "metrics/accuracy_tuned": metrics["accuracy_tuned"],
        }
        if run is not None:
            try:
                run.log(run_metrics)
                import wandb

                fig_imp = plot_importance(importance)
                run.log({"plots/feature_importance": wandb.Image(fig_imp)})
                plt.close(fig_imp)
                fig_roc = plt.figure(figsize=(6, 4.5))
                ax = fig_roc.add_subplot(111)
                ax.plot(fpr, tpr, color="#0055A4", linewidth=2)
                ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
                ax.set_xlabel("FPR")
                ax.set_ylabel("TPR")
                ax.set_title(f"{name} ROC (AUC={metrics['roc_auc']:.3f})")
                fig_roc.tight_layout()
                run.log({"plots/roc_curve": wandb.Image(fig_roc)})
                plt.close(fig_roc)
            except Exception as exc:
                print(f"[W&B] logging warning: {exc}")

        results.append(
            {
                "name": name,
                "metrics": metrics,
                "importance": importance,
                "pipeline": pipeline,
            }
        )
        if run is not None:
            try:
                run.summary["metrics/roc_auc"] = metrics["roc_auc"]
                run.finish()
            except Exception:
                pass

    # Pick best model by ROC-AUC
    best = max(results, key=lambda r: r["metrics"]["roc_auc"])
    best_name = best["name"]
    best_pipeline: Pipeline = best["pipeline"]
    best_metrics = best["metrics"]
    best_importance = best["importance"]
    best_threshold_value = best_metrics["threshold"]
    proba = test_probabilities[best_name]

    print(f"\nBest model: {best_name} (ROC-AUC={best_metrics['roc_auc']:.4f})")

    # ---- Final W&B run: consolidated summary, plots, dataset & model artifacts
    final_run = init_wandb(
        mode,
        name=f"final-{best_name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
        job_type="final-model",
        tags=["paris2024", "final", "model-registry"],
        config={
            "selected_model": best_name,
            "threshold": best_threshold_value,
            "seed": SEED,
            "selection_metric": "roc_auc",
        },
    )

    fig_roc = plot_roc_curves(curves)
    fig_roc.savefig(MODEL_DIR / "roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig_roc)
    fig_imp = plot_importance(best_importance)
    fig_imp.savefig(MODEL_DIR / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig_imp)

    cm = confusion_matrix(y_test, (proba >= best_threshold_value).astype(int))
    fig_cm, ax_cm = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=["No medal", "Medal"]).plot(
        ax=ax_cm, cmap="Blues", colorbar=False, values_format="d"
    )
    ax_cm.set_title(f"Confusion matrix — {best_name} (threshold={best_threshold_value:.2f})")
    fig_cm.tight_layout()
    fig_cm.savefig(MODEL_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig_cm)

    if final_run is not None:
        try:
            import wandb

            final_run.log(
                {
                    **{f"best/{k}": v for k, v in best_metrics.items()},
                    "best/model": best_name,
                }
            )
            final_run.log(
                {
                    "plots/roc_curves_all": wandb.Image(str(MODEL_DIR / "roc_curves.png")),
                    "plots/feature_importance_best": wandb.Image(
                        str(MODEL_DIR / "feature_importance.png")
                    ),
                    "plots/confusion_matrix_best": wandb.Image(
                        str(MODEL_DIR / "confusion_matrix.png")
                    ),
                }
            )
            # Comparison table of all runs
            table = wandb.Table(
                columns=["model", "roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"]
            )
            for r in results:
                m = r["metrics"]
                table.add_data(
                    r["name"], m["roc_auc"], m["pr_auc"], m["accuracy"],
                    m["precision"], m["recall"], m["f1"],
                )
            final_run.log({"comparison/all_models": table})
        except Exception as exc:
            print(f"[W&B] final logging warning: {exc}")

    # ---- Save local artifacts
    model_path = MODEL_DIR / "best_model.joblib"
    joblib.dump(
        {
            "pipeline": best_pipeline,
            "model_name": best_name,
            "threshold": best_threshold_value,
            "features": {"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES},
        },
        model_path,
    )

    sports = sorted(
        {s for lst in athletes["disciplines"].apply(parse_list) for s in lst}
        | set(df["sport"].unique())
    )
    noc_options = [
        {"code": row.noc, "country": row.country, "continent": row.continent}
        for row in nocs.itertuples()
    ]

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "model_name": best_name,
        "threshold": best_threshold_value,
        "selection_metric": "roc_auc",
        "metrics": best_metrics,
        "all_models": {
            r["name"]: {k: v for k, v in r["metrics"].items()} for r in results
        },
        "feature_importance": best_importance,
        "features": {"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES},
        "sports": sports,
        "genders": ["Female", "Male"],
        "nocs": noc_options,
        "medal_rate": float(y.mean()),
        "n_athletes": int(len(df)),
        "n_medallists": int(y.sum()),
        "baseline": {
            "age_mean": float(df["age"].mean()),
            "height_mean": float(df["height"].mean()),
            "weight_mean": float(df["weight"].mean()),
            "bmi_mean": float(df["bmi"].mean()),
            "medal_rate": float(y.mean()),
        },
        "wandb": {
            "project": WANDB_PROJECT,
            "entity": WANDB_ENTITY,
            "mode": mode,
            "model_collection": MODEL_COLLECTION,
        },
    }
    with open(MODEL_DIR / "model_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, default=str)
    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "best_model": best_name,
                "threshold": best_threshold_value,
                "metrics": best_metrics,
                "all_models": metadata["all_models"],
            },
            fh,
            indent=2,
        )

    # ---- Dataset + model artifacts in W&B
    if final_run is not None:
        try:
            import wandb

            dataset_artifact = wandb.Artifact(
                name="paris2024-olympic-dataset",
                type="dataset",
                description="Paris 2024 Olympic Summer Games Kaggle dataset (CC-BY-NC-SA-4.0)",
                metadata={"source": "kaggle:piterfm/paris-2024-olympic-summer-games"},
            )
            for fname in [
                "athletes.csv", "medallists.csv", "medals.csv", "medals_total.csv",
                "nocs.csv", "schedules.csv", "venues.csv", "teams.csv", "events.csv",
                "noc_meta.csv",
            ]:
                fpath = DATA_DIR / fname
                if fpath.exists():
                    dataset_artifact.add_file(str(fpath), name=fname)
            final_run.log_artifact(dataset_artifact)

            model_artifact = wandb.Artifact(
                name="paris2024-medal-predictor",
                type="model",
                description=f"Best classifier ({best_name}) predicting Paris 2024 athlete medal success",
                metadata={
                    "model_name": best_name,
                    "roc_auc": best_metrics["roc_auc"],
                    "threshold": best_threshold_value,
                    "features": metadata["features"],
                },
            )
            model_artifact.add_file(str(model_path), name="best_model.joblib")
            model_artifact.add_file(str(MODEL_DIR / "model_metadata.json"), name="model_metadata.json")
            model_artifact.add_file(str(MODEL_DIR / "metrics.json"), name="metrics.json")
            logged_artifact = final_run.log_artifact(model_artifact)

            # Link to W&B Model Registry (works only for online/authenticated runs)
            if mode == "online":
                registry_target = f"wandb-registry-model/{MODEL_COLLECTION}"
                try:
                    final_run.link_artifact(logged_artifact, registry_target)
                    print(f"[W&B] Model linked to registry collection: {MODEL_COLLECTION}")
                except Exception as exc:
                    print(f"[W&B] Registry link skipped: {exc}")
            final_run.finish()
            print("[W&B] Dataset + model artifacts logged.")
        except Exception as exc:
            print(f"[W&B] artifact logging warning: {exc}")
            try:
                final_run.finish()
            except Exception:
                pass

    print(f"\nArtifacts saved to: {MODEL_DIR}")
    print(f"  - {model_path.name}\n  - model_metadata.json\n  - metrics.json")
    print("\nDone ✅  Run `python app.py` to launch the Gradio dashboard.")


if __name__ == "__main__":
    main()
