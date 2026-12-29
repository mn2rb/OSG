"""
SEDS 2026 Team Project — Model training & MLOps pipeline
========================================================
Trains and tunes classifiers to predict whether a Paris 2024 athlete wins
at least one Olympic medal, with full Weights & Biases experiment tracking:

  • 3 hyperparameter sweeps (Logistic Regression, Random Forest, HistGradientBoosting)
  • 18 sweep trial runs + 1 final consolidated run
  • Validation loss curves (log loss / ROC-AUC vs. boosting iteration)
  • Dataset + model artifacts and W&B Model Registry link
  • Local artifacts consumed by the Gradio app (`models/`)

Usage
-----
    python train.py                       # online if WANDB_API_KEY set, else offline
    python train.py --wandb-mode offline  # force offline W&B run
    python train.py --wandb-mode disabled # no W&B (local artifacts only)
"""
from __future__ import annotations

import argparse
import ast
import itertools
import json
import math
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
# Hyperparameter sweep definitions (grid search → 4 + 6 + 8 = 18 trial runs)
# ---------------------------------------------------------------------------
SWEEPS = [
    {
        "name": "logreg-hpo-sweep",
        "family": "logistic_regression",
        "parameters": {"C": {"values": [0.05, 0.5, 2.0, 10.0]}},
    },
    {
        "name": "random-forest-hpo-sweep",
        "family": "random_forest",
        "parameters": {
            "n_estimators": {"values": [150, 300]},
            "min_samples_leaf": {"values": [1, 3, 5]},
        },
    },
    {
        "name": "hist-gbdt-hpo-sweep",
        "family": "hist_gradient_boosting",
        "parameters": {
            "learning_rate": {"values": [0.04, 0.10]},
            "max_iter": {"values": [150, 250]},
            "max_leaf_nodes": {"values": [15, 31]},
        },
    },
]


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
    """Reference candidate models (used for the final comparison / fallback)."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=3000, C=1.0, class_weight="balanced", random_state=SEED
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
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
            early_stopping=False,
            random_state=SEED,
        ),
    }


def make_estimator(family: str, params: dict) -> object:
    if family == "logistic_regression":
        return LogisticRegression(
            max_iter=3000,
            C=float(params.get("C", 1.0)),
            class_weight="balanced",
            random_state=SEED,
        )
    if family == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 300)),
            min_samples_leaf=int(params.get("min_samples_leaf", 3)),
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=SEED,
        )
    if family == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=int(params.get("max_iter", 250)),
            learning_rate=float(params.get("learning_rate", 0.06)),
            max_leaf_nodes=int(params.get("max_leaf_nodes", 31)),
            l2_regularization=1.0,
            class_weight="balanced",
            early_stopping=False,
            random_state=SEED,
        )
    raise ValueError(f"Unknown model family: {family}")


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
    """Pick the threshold that maximises F1 on held-out probabilities."""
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


def compute_validation_curve(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> list[dict]:
    """Validation log-loss / ROC-AUC curve per boosting iteration (HGB only)."""
    classifier = pipeline.named_steps["classifier"]
    if not hasattr(classifier, "staged_predict_proba"):
        return []
    X_transformed = pipeline.named_steps["preprocess"].transform(X_test)
    curve: list[dict] = []
    n_total = int(getattr(classifier, "n_iter_", 0))
    for iteration, proba_iter in enumerate(classifier.staged_predict_proba(X_transformed), start=1):
        if iteration % 5 == 0 or iteration == n_total:
            p1 = proba_iter[:, 1]
            curve.append(
                {
                    "iteration": iteration,
                    "val_log_loss": float(log_loss(y_test, np.clip(p1, 1e-6, 1 - 1e-6))),
                    "val_roc_auc": float(roc_auc_score(y_test, p1)),
                }
            )
    return curve


def evaluate_config(
    family: str,
    params: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    estimator = make_estimator(family, params)
    pipeline = Pipeline(
        steps=[("preprocess", build_preprocessor()), ("classifier", estimator)]
    )
    pipeline.fit(X_train, y_train)
    proba = pipeline.predict_proba(X_test)[:, 1]
    threshold = best_threshold(y_test, proba)
    metrics = evaluate(y_test, proba, threshold=0.5)
    tuned = evaluate(y_test, proba, threshold=threshold)
    metrics.update(
        {
            "threshold": threshold,
            "accuracy_tuned": tuned["accuracy"],
            "precision_tuned": tuned["precision"],
            "recall_tuned": tuned["recall"],
            "f1_tuned": tuned["f1"],
        }
    )
    curve = compute_validation_curve(pipeline, X_test, y_test)
    importance = aggregate_importance(pipeline)
    return {
        "pipeline": pipeline,
        "proba": proba,
        "metrics": metrics,
        "curve": curve,
        "importance": importance,
    }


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


def plot_learning_curve(curve: list[dict], title: str) -> plt.Figure:
    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    iters = [p["iteration"] for p in curve]
    losses = [p["val_log_loss"] for p in curve]
    aucs = [p["val_roc_auc"] for p in curve]
    ax1.plot(iters, losses, color="#EF4135", linewidth=2, label="Validation log loss")
    ax1.set_xlabel("Boosting iteration")
    ax1.set_ylabel("Log loss", color="#EF4135")
    ax1.tick_params(axis="y", labelcolor="#EF4135")
    ax1.grid(alpha=0.25)
    ax2 = ax1.twinx()
    ax2.plot(iters, aucs, color="#0055A4", linewidth=2, label="Validation ROC-AUC")
    ax2.set_ylabel("ROC-AUC", color="#0055A4")
    ax2.tick_params(axis="y", labelcolor="#0055A4")
    ax1.set_title(title)
    fig.tight_layout()
    return fig


def pretty_params(params: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items())


def config_count(parameters: dict) -> int:
    return int(math.prod(len(v["values"]) for v in parameters.values()))


def log_trial_to_wandb(
    run,
    family: str,
    sweep_name: str,
    params: dict,
    out: dict,
) -> None:
    """Log metrics, curves, feature importance and ROC for one sweep trial."""
    import wandb

    metrics = out["metrics"]
    final_metrics = {
        **{f"metrics/{k}": v for k, v in metrics.items()},
        "sweep/family": family,
        "sweep/name": sweep_name,
    }
    run.log(final_metrics)

    curve = out.get("curve") or []
    for point in curve:
        run.log(
            {
                "loss/val_log_loss": point["val_log_loss"],
                "metrics/val_roc_auc": point["val_roc_auc"],
            },
            step=point["iteration"],
        )

    try:
        fig_imp = plot_importance(out["importance"])
        run.log({"plots/feature_importance": wandb.Image(fig_imp)})
        plt.close(fig_imp)

        y_true = out.get("y_test")
        if y_true is not None:
            fpr, tpr, _ = roc_curve(y_true, out["proba"])
            fig_roc_trial, ax_roc = plt.subplots(figsize=(6, 4.5))
            ax_roc.plot(fpr, tpr, color="#0055A4", linewidth=2)
            ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5)
            ax_roc.set_xlabel("False Positive Rate")
            ax_roc.set_ylabel("True Positive Rate")
            ax_roc.set_title(
                f"{family} ROC (AUC={metrics['roc_auc']:.3f})"
            )
            ax_roc.grid(alpha=0.25)
            fig_roc_trial.tight_layout()
            run.log({"plots/roc_curve": wandb.Image(fig_roc_trial)})
            plt.close(fig_roc_trial)
    except Exception as exc:
        print(f"[W&B] trial plot warning: {exc}")

    if curve:
        try:
            fig_curve = plot_learning_curve(
                curve,
                f"{family} validation learning curve ({pretty_params(params)})",
            )
            run.log({"plots/learning_curve": wandb.Image(fig_curve)})
            plt.close(fig_curve)
        except Exception as exc:
            print(f"[W&B] curve plot warning: {exc}")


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
    parser = argparse.ArgumentParser(description="Train Paris 2024 medal predictor with W&B sweeps")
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

    total_trials = sum(config_count(s["parameters"]) for s in SWEEPS)
    print(f"Athletes: {len(df):,} | Medallists: {int(y.sum()):,} ({y.mean():.1%})")
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,} | W&B mode: {mode}")
    print(f"Hyperparameter sweep configs: {total_trials} trials ({len(SWEEPS)} sweeps)")

    results: list[dict] = []
    best_holder: dict = {"record": None}
    sweep_records: list[dict] = []
    enabled = mode != "disabled"

    def register_result(family: str, sweep_name: str, params: dict, out: dict) -> dict:
        metrics = out["metrics"]
        record = {
            "name": f"{family} [{pretty_params(params)}]",
            "family": family,
            "sweep": sweep_name,
            "params": dict(params),
            "metrics": metrics,
            "proba": out["proba"],
            "curve": out["curve"],
            "importance": out["importance"],
            "out": out,
        }
        results.append(record)
        if best_holder["record"] is None or metrics["roc_auc"] > best_holder["record"]["metrics"]["roc_auc"]:
            best_holder["record"] = record
            print(
                f"  ★ New best: {family} [{pretty_params(params)}] "
                f"ROC-AUC={metrics['roc_auc']:.4f} F1={metrics['f1']:.4f}"
            )
        print(
            f"  {family:24s} {pretty_params(params):48s} "
            f"ROC-AUC={metrics['roc_auc']:.4f} PR-AUC={metrics['pr_auc']:.4f} "
            f"F1={metrics['f1']:.4f}"
        )
        return record

    # ------------------------------------------------------------------
    # Hyperparameter sweeps (actual W&B Sweeps when W&B is enabled)
    # ------------------------------------------------------------------
    if enabled:
        import wandb

        for spec in SWEEPS:
            sweep_name = spec["name"]
            family = spec["family"]
            parameters = spec["parameters"]
            expected = config_count(parameters)
            sweep_config = {
                "name": sweep_name,
                "method": "grid",
                "metric": {"name": "metrics/roc_auc", "goal": "maximize"},
                "parameters": parameters,
            }
            sweep_id = wandb.sweep(
                sweep_config,
                project=WANDB_PROJECT,
                entity=WANDB_ENTITY,
            )
            sweep_records.append(
                {"name": sweep_name, "family": family, "id": sweep_id, "expected_runs": expected}
            )
            print(f"\n=== Sweep {sweep_name} ({family}, {expected} trials) — id={sweep_id} ===")

            def make_trial_fn(family=family, sweep_name=sweep_name, parameters=parameters):
                def trial_fn():
                    run = wandb.init(
                        project=WANDB_PROJECT,
                        entity=WANDB_ENTITY,
                        job_type="hpo-sweep-trial",
                        group=sweep_name,
                        tags=["paris2024", "hpo-sweep", family],
                    )
                    param_names = list(parameters.keys())
                    params = {k: wandb.config.get(k) for k in param_names}
                    # Normalise numpy-ish values and set readable run name
                    params = {
                        k: (int(v) if isinstance(v, (np.integer,)) else float(v) if isinstance(v, (np.floating,)) else v)
                        for k, v in params.items()
                    }
                    try:
                        run.name = f"{family} | {pretty_params(params)}"
                    except Exception:
                        pass
                    out = evaluate_config(family, params, X_train, y_train, X_test, y_test)
                    out["y_test"] = y_test
                    log_trial_to_wandb(run, family, sweep_name, params, out)
                    register_result(family, sweep_name, params, out)
                    try:
                        run.finish()
                    except Exception:
                        pass

                return trial_fn

            wandb.agent(
                sweep_id,
                function=make_trial_fn(),
                count=expected,
                project=WANDB_PROJECT,
                entity=WANDB_ENTITY,
            )
    else:
        # Local fallback (no W&B tracking) — run the exact same grid
        for spec in SWEEPS:
            sweep_name = spec["name"]
            family = spec["family"]
            parameters = spec["parameters"]
            param_names = list(parameters.keys())
            combos = list(itertools.product(*[parameters[k]["values"] for k in param_names]))
            print(f"\n=== Local grid: {sweep_name} ({family}, {len(combos)} trials) ===")
            for values in combos:
                params = dict(zip(param_names, values))
                out = evaluate_config(family, params, X_train, y_train, X_test, y_test)
                out["y_test"] = y_test
                register_result(family, sweep_name, params, out)

    if not results:
        raise RuntimeError("No trial results were produced — check the sweep configuration.")

    # Pick best model by held-out ROC-AUC
    best = best_holder["record"]
    best_family = best["family"]
    best_params = best["params"]
    best_pipeline: Pipeline = best["out"]["pipeline"]
    best_metrics = best["metrics"]
    best_importance = best["importance"]
    best_threshold_value = best_metrics["threshold"]
    best_proba = best["proba"]
    best_curve = best["curve"]

    print(
        f"\nBest model after sweep: {best_family} [{pretty_params(best_params)}] "
        f"ROC-AUC={best_metrics['roc_auc']:.4f} F1={best_metrics['f1']:.4f}"
    )

    # ------------------------------------------------------------------
    # Final consolidated W&B run: summary, plots, artifacts, registry
    # ------------------------------------------------------------------
    final_run = init_wandb(
        mode,
        name=f"final-{best_family}-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
        job_type="final-model",
        tags=["paris2024", "final", "model-registry"],
        config={
            "selected_model": best_family,
            "selected_params": best_params,
            "threshold": best_threshold_value,
            "seed": SEED,
            "selection_metric": "roc_auc",
            "n_sweep_trials": len(results),
        },
    )

    # Best trial per model family → ROC comparison
    best_per_family: dict[str, dict] = {}
    for r in results:
        fam = r["family"]
        if fam not in best_per_family or r["metrics"]["roc_auc"] > best_per_family[fam]["metrics"]["roc_auc"]:
            best_per_family[fam] = r
    curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    for fam, r in best_per_family.items():
        fpr, tpr, _ = roc_curve(y_test, r["proba"])
        curves[f"{fam} (best)"] = (fpr, tpr, r["metrics"]["roc_auc"])

    fig_roc = plot_roc_curves(curves)
    fig_roc.savefig(MODEL_DIR / "roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig_roc)
    fig_imp = plot_importance(best_importance)
    fig_imp.savefig(MODEL_DIR / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig_imp)

    # Best learning/loss curve (from HGB sweep, or from the best model if it has one)
    curve_candidates = [r for r in results if r.get("curve")]
    curve_record = None
    if best_curve:
        curve_record = best
    elif curve_candidates:
        curve_record = max(curve_candidates, key=lambda r: r["metrics"]["roc_auc"])
    loss_curve_path = None
    if curve_record is not None:
        fig_curve = plot_learning_curve(
            curve_record["curve"],
            f"Validation learning curve — {curve_record['name']}",
        )
        loss_curve_path = MODEL_DIR / "loss_curve.png"
        fig_curve.savefig(loss_curve_path, dpi=150, bbox_inches="tight")
        plt.close(fig_curve)

    cm = confusion_matrix(y_test, (best_proba >= best_threshold_value).astype(int))
    fig_cm, ax_cm = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=["No medal", "Medal"]).plot(
        ax=ax_cm, cmap="Blues", colorbar=False, values_format="d"
    )
    ax_cm.set_title(
        f"Confusion matrix — {best_family} [{pretty_params(best_params)}] "
        f"(threshold={best_threshold_value:.2f})"
    )
    fig_cm.tight_layout()
    fig_cm.savefig(MODEL_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig_cm)

    if final_run is not None:
        try:
            import wandb

            final_run.log(
                {
                    **{f"best/{k}": v for k, v in best_metrics.items()},
                    "best/model": best_family,
                    "best/params": json.dumps(best_params),
                    "best/n_sweep_trials": len(results),
                    "sweeps/ids": json.dumps(
                        {s["name"]: s["id"] for s in sweep_records}
                    ),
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
            if loss_curve_path is not None:
                final_run.log({"plots/learning_curve_best": wandb.Image(str(loss_curve_path))})
            if best_curve:
                for point in best_curve:
                    final_run.log(
                        {
                            "loss/val_log_loss": point["val_log_loss"],
                            "metrics/val_roc_auc": point["val_roc_auc"],
                        },
                        step=point["iteration"],
                    )

            # Comparison table of ALL sweep trials
            table = wandb.Table(
                columns=[
                    "run", "model_family", "params", "roc_auc", "pr_auc",
                    "accuracy", "precision", "recall", "f1", "threshold",
                ]
            )
            for r in results:
                m = r["metrics"]
                table.add_data(
                    r["name"], r["family"], json.dumps(r["params"]),
                    m["roc_auc"], m["pr_auc"], m["accuracy"],
                    m["precision"], m["recall"], m["f1"], m["threshold"],
                )
            final_run.log({"comparison/all_sweep_trials": table})
        except Exception as exc:
            print(f"[W&B] final logging warning: {exc}")

    # ------------------------------------------------------------------
    # Local artifacts for the Gradio app
    # ------------------------------------------------------------------
    model_path = MODEL_DIR / "best_model.joblib"
    joblib.dump(
        {
            "pipeline": best_pipeline,
            "model_name": best_family,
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
        "model_name": best_family,
        "best_params": best_params,
        "threshold": best_threshold_value,
        "selection_metric": "roc_auc",
        "metrics": best_metrics,
        "all_models": {
            r["name"]: {
                "family": r["family"],
                "params": r["params"],
                **r["metrics"],
            }
            for r in results
        },
        "sweeps": sweep_records,
        "n_sweep_trials": len(results),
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
                "best_model": best_family,
                "best_params": best_params,
                "threshold": best_threshold_value,
                "metrics": best_metrics,
                "sweeps": sweep_records,
                "n_sweep_trials": len(results),
                "all_models": metadata["all_models"],
            },
            fh,
            indent=2,
            default=str,
        )

    # Dataset + model artifacts in W&B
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
                description=(
                    f"Best classifier ({best_family}, {pretty_params(best_params)}) "
                    "predicting Paris 2024 athlete medal success"
                ),
                metadata={
                    "model_name": best_family,
                    "best_params": best_params,
                    "roc_auc": best_metrics["roc_auc"],
                    "threshold": best_threshold_value,
                    "features": metadata["features"],
                    "n_sweep_trials": len(results),
                },
            )
            model_artifact.add_file(str(model_path), name="best_model.joblib")
            model_artifact.add_file(str(MODEL_DIR / "model_metadata.json"), name="model_metadata.json")
            model_artifact.add_file(str(MODEL_DIR / "metrics.json"), name="metrics.json")
            if loss_curve_path is not None and Path(loss_curve_path).exists():
                model_artifact.add_file(str(loss_curve_path), name="loss_curve.png")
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
    print(f"  - {model_path.name}\n  - model_metadata.json\n  - metrics.json\n  - roc_curves.png / feature_importance.png / confusion_matrix.png")
    print(f"  - Sweep trials logged: {len(results)} (+ 1 final run = {len(results) + 1} runs)")
    print("\nDone ✅  Run `python app.py` to launch the Gradio dashboard.")


if __name__ == "__main__":
    main()
