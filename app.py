"""
SEDS 2026 Team Project — Paris 2024 Olympic Analytics & ML Dashboard
====================================================================
A multi-tab Gradio application combining:
  • Descriptive analytics (KPIs, medal charts, world map, hierarchy, athlete
    profile cards, age/gender distributions, Gantt schedule, venue map)
  • An interactive ML inference tab (medal probability, confidence, local
    explanations, global feature importance)
  • Live W&B inference monitoring (latency, prediction distribution, drift,
    user feedback, recent predictions table) when W&B is available.

Run:
    python train.py      # creates models/ artifacts (already shipped)
    python app.py
"""
from __future__ import annotations

import ast
import base64
import hashlib
import html
import json
import os
import threading
import time
import warnings
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path

# ZeroGPU Spaces require at least one @spaces.GPU-decorated function at startup.
# Our model is CPU-based, so this lightweight marker simply satisfies the runtime check.
try:
    import spaces
except Exception:  # local / non-Space environments
    spaces = None

if spaces is not None:
    try:
        @spaces.GPU
        def _spaces_gpu_marker(x=None):
            return x
    except Exception:
        pass

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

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
REFERENCE_DATE = pd.Timestamp("2024-07-26")
SCHEDULE_DAY0 = pd.Timestamp("2024-07-24")

MEDAL_COLORS = {"Gold": "#D4A017", "Silver": "#9CA3AF", "Bronze": "#B87333"}
GENDER_COLORS = {"Female": "#EF4135", "Male": "#0055A4", "Unknown": "#6B7280"}
CONTINENT_COLORS = {
    "Europe": "#0055A4",
    "Asia": "#EF4135",
    "Americas": "#16A34A",
    "Africa": "#F59E0B",
    "Oceania": "#8B5CF6",
    "Other": "#6B7280",
}

FEATURE_LABELS = {
    "age": "Age",
    "height": "Height",
    "weight": "Weight",
    "bmi": "BMI",
    "gender": "Gender",
    "sport": "Sport",
    "country_code": "Country (NOC)",
    "other": "Other",
}

# Approximate coordinates (lat, lon) for every venue name used in the dataset
VENUE_COORDS: dict[str, tuple[float, float]] = {
    # schedules.csv names
    "Aquatics Centre": (48.9236, 2.3564),
    "BMX Stadium": (48.7883, 2.0347),
    "Bercy Arena": (48.8383, 2.3789),
    "Bordeaux Stadium": (44.8975, -0.5617),
    "Champ-de-Mars Arena": (48.8560, 2.2980),
    "Chateauroux Shooting Ctr": (46.8100, 1.6917),
    "Château de Versailles": (48.8049, 2.1204),
    "Eiffel Tower Stadium": (48.8584, 2.2945),
    "Elancourt Hill": (48.7847, 1.9611),
    "Geoffroy-Guichard Stadium": (45.4600, 4.3900),
    "Grand Palais": (48.8661, 2.3125),
    "Invalides": (48.8566, 2.3128),
    "La Beaujoire Stadium": (47.2560, -1.5250),
    "La Chapelle Arena": (48.8990, 2.3610),
    "La Concorde 1": (48.8656, 2.3212),
    "La Concorde 2": (48.8656, 2.3212),
    "La Concorde 3": (48.8656, 2.3212),
    "La Concorde 4": (48.8656, 2.3212),
    "Le Bourget Climbing Venue": (48.9333, 2.4250),
    "Le Golf National": (48.7580, 2.0750),
    "Lyon Stadium": (45.7650, 4.9820),
    "Marseille Marina": (43.2700, 5.3700),
    "Marseille Stadium": (43.2700, 5.3960),
    "National Velodrome": (48.7890, 2.0360),
    "Nautical St - Flat water": (48.8650, 2.6350),
    "Nautical St - White water": (48.8650, 2.6350),
    "Nice Stadium": (43.7050, 7.1930),
    "North Paris Arena": (48.9550, 2.5320),
    "Parc des Princes": (48.8414, 2.2530),
    "Paris La Defense Arena": (48.8930, 2.2310),
    "Pierre Mauroy Stadium": (50.6120, 3.1300),
    "Pont Alexandre III": (48.8640, 2.3140),
    "Roland-Garros Stadium": (48.8470, 2.2530),
    "South Paris Arena 1": (48.8320, 2.2880),
    "South Paris Arena 4": (48.8320, 2.2880),
    "South Paris Arena 6": (48.8320, 2.2880),
    "Stade de France": (48.9245, 2.3601),
    "Teahupo'o, Tahiti": (-17.8330, -149.2670),
    "Trocadéro": (48.8629, 2.2880),
    "Yves-du-Manoir Stadium": (48.9290, 2.2460),
    # venues.csv extra names
    "Champ de Mars Arena": (48.8560, 2.2980),
    "Chateauroux Shooting Centre": (46.8100, 1.6917),
    "Hôtel de Ville": (48.8566, 2.3522),
    "La Concorde": (48.8656, 2.3212),
    "Le Bourget Sport Climbing Venue": (48.9333, 2.4250),
    "Golf National": (48.7580, 2.0750),
    "Porte de La Chapelle Arena": (48.8990, 2.3610),
    "Saint-Quentin-en-Yvelines BMX Stadium": (48.7883, 2.0347),
    "Saint-Quentin-en-Yvelines Velodrome": (48.7890, 2.0360),
    "South Paris Arena": (48.8320, 2.2880),
    "Stade Roland-Garros": (48.8470, 2.2530),
    "Vaires-sur-Marne Nautical Stadium": (48.8650, 2.6350),
}


# ---------------------------------------------------------------------------
# Data loading & preprocessing
# ---------------------------------------------------------------------------
def parse_list(value) -> list[str]:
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


def flag_emoji(code: str) -> str:
    if not isinstance(code, str) or len(code) != 3 or not code.isalpha():
        return "🏳️"
    # Special teams
    if code in {"AIN", "EOR"}:
        return "🏳️"
    # Use the two-letter ISO-ish prefix for common NOCs; fall back to first two
    iso2_map = {
        "USA": "US", "GBR": "GB", "CHN": "CN", "FRA": "FR", "GER": "DE", "ITA": "IT",
        "ESP": "ES", "NED": "NL", "AUS": "AU", "JPN": "JP", "CAN": "CA", "BRA": "BR",
        "KOR": "KR", "PRK": "KP", "IND": "IN", "RUS": "RU", "UKR": "UA", "POL": "PL",
        "TUR": "TR", "IRI": "IR", "SUI": "CH", "BEL": "BE", "SWE": "SE", "NOR": "NO",
        "DEN": "DK", "FIN": "FI", "AUT": "AT", "POR": "PT", "GRE": "GR", "CZE": "CZ",
        "HUN": "HU", "ROU": "RO", "BUL": "BG", "SRB": "RS", "CRO": "HR", "SLO": "SI",
        "SVK": "SK", "NZL": "NZ", "RSA": "ZA", "MEX": "MX", "ARG": "AR", "COL": "CO",
        "CHI": "CL", "PER": "PE", "VEN": "VE", "CUB": "CU", "JAM": "JM", "THA": "TH",
        "INA": "ID", "MAS": "MY", "SGP": "SG", "PHI": "PH", "VIE": "VN", "EGY": "EG",
        "MAR": "MA", "ALG": "DZ", "TUN": "TN", "NGR": "NG", "KEN": "KE", "ETH": "ET",
        "IRL": "IE", "ISR": "IL", "KSA": "SA", "UAE": "AE", "QAT": "QA", "KUW": "KW",
        "HKG": "HK", "TPE": "TW", "MGL": "MN", "KAZ": "KZ", "UZB": "UZ", "AZE": "AZ",
        "GEO": "GE", "ARM": "AM", "BLR": "BY", "MDA": "MD", "LTU": "LT", "LAT": "LV",
        "EST": "EE", "ISL": "IS", "LUX": "LU", "MON": "MC", "SMR": "SM", "KOS": "XK",
    }
    iso2 = iso2_map.get(code) or code[:2]
    try:
        return "".join(chr(0x1F1E6 + ord(ch) - ord("A")) for ch in iso2.upper())
    except Exception:
        return "🏳️"


def load_data():
    athletes = pd.read_csv(DATA_DIR / "athletes.csv")
    medallists = pd.read_csv(DATA_DIR / "medallists.csv")
    medals = pd.read_csv(DATA_DIR / "medals.csv")
    schedules = pd.read_csv(DATA_DIR / "schedules.csv")
    venues = pd.read_csv(DATA_DIR / "venues.csv")
    noc_meta = pd.read_csv(DATA_DIR / "noc_meta.csv")

    # ---- NOC metadata
    noc_meta["code"] = noc_meta["noc"].astype(str)
    noc_lookup = noc_meta.set_index("code").to_dict("index")

    # ---- Athletes
    athletes["code"] = athletes["code"].astype(str)
    medal_codes = set(medallists["code_athlete"].dropna().astype(str))
    athletes["won_medal"] = athletes["code"].isin(medal_codes)
    athletes["sport_list"] = athletes["disciplines"].apply(parse_list)
    athletes["event_list"] = athletes["events"].apply(parse_list)
    athletes["birth_dt"] = pd.to_datetime(athletes["birth_date"], errors="coerce")
    athletes["age"] = ((REFERENCE_DATE - athletes["birth_dt"]).dt.days / 365.25).round(1)
    athletes.loc[(athletes["age"] < 14) | (athletes["age"] > 60), "age"] = np.nan
    athletes["height"] = athletes["height"].replace(0, np.nan)
    athletes["weight"] = athletes["weight"].replace(0, np.nan)
    athletes.loc[(athletes["height"] < 120) | (athletes["height"] > 230), "height"] = np.nan
    athletes.loc[(athletes["weight"] < 30) | (athletes["weight"] > 200), "weight"] = np.nan
    athletes["bmi"] = athletes["weight"] / ((athletes["height"] / 100.0) ** 2)
    athletes["bmi"] = athletes["bmi"].replace([np.inf, -np.inf], np.nan)
    athletes["primary_sport"] = athletes["sport_list"].apply(lambda s: s[0] if s else "Unknown")
    athletes["search_label"] = (
        athletes["name"].astype(str)
        + " (" + athletes["country_code"].astype(str) + ") — "
        + athletes["primary_sport"].astype(str)
    )
    athletes["flag"] = athletes["country_code"].apply(flag_emoji)

    athlete_sport = athletes[["code", "country_code", "sport_list"]].explode("sport_list")
    athlete_sport = athlete_sport.rename(columns={"sport_list": "sport"}).dropna(subset=["sport"])

    # ---- Medals (one row per awarded medal / team)
    medals["medal_short"] = medals["medal_type"].str.replace(" Medal", "", regex=False)
    medals["noc"] = medals["country_code"].astype(str)
    medals = medals.merge(
        noc_meta[["code", "iso3", "continent", "country", "country_long"]],
        left_on="noc", right_on="code", how="left", suffixes=("", "_meta")
    )
    medals["country"] = medals["country_meta"].fillna(medals["country"]).fillna(medals["noc"])
    medals["continent"] = medals["continent"].fillna("Other")
    medals["iso3"] = medals["iso3"].where(medals["iso3"].notna(), None)
    medals["discipline"] = medals["discipline"].fillna("Unknown")

    # ---- Medallists (athlete-level, used for profile medal history)
    medallists["code_athlete"] = medallists["code_athlete"].astype(str)
    medallists["medal_short"] = medallists["medal_type"].str.replace(" Medal", "", regex=False)
    athlete_medals = (
        medallists.dropna(subset=["code_athlete"])
        .groupby("code_athlete")
        .agg(
            medals_won=("medal_type", "count"),
            medal_list=("medal_short", lambda s: ", ".join(s.astype(str))),
            medal_events=("event", lambda s: " | ".join(sorted(set(s.astype(str))))),
        )
        .to_dict("index")
    )

    # ---- Schedules
    schedules["discipline"] = schedules["discipline"].fillna("Unknown")
    schedules["venue"] = schedules["venue"].fillna("Unknown venue")
    schedules["start_dt"] = pd.to_datetime(schedules["start_date"], errors="coerce")
    schedules["end_dt"] = pd.to_datetime(schedules["end_date"], errors="coerce")
    if getattr(schedules["start_dt"].dt, "tz", None) is not None:
        schedules["start_dt"] = schedules["start_dt"].dt.tz_localize(None)
    if getattr(schedules["end_dt"].dt, "tz", None) is not None:
        schedules["end_dt"] = schedules["end_dt"].dt.tz_localize(None)
    schedules["start_dt"] = schedules["start_dt"].fillna(schedules["end_dt"])
    schedules["end_dt"] = schedules["end_dt"].fillna(schedules["start_dt"])
    schedules["lat"] = schedules["venue"].map(lambda v: VENUE_COORDS.get(v, (np.nan, np.nan))[0])
    schedules["lon"] = schedules["venue"].map(lambda v: VENUE_COORDS.get(v, (np.nan, np.nan))[1])
    schedules["day_date"] = schedules["start_dt"].dt.normalize()

    venues["lat"] = venues["venue"].map(lambda v: VENUE_COORDS.get(v, (np.nan, np.nan))[0])
    venues["lon"] = venues["venue"].map(lambda v: VENUE_COORDS.get(v, (np.nan, np.nan))[1])

    return athletes, athlete_sport, medals, medallists, schedules, venues, noc_meta, noc_lookup, athlete_medals


(
    ATHLETES,
    ATHLETE_SPORT,
    MEDALS,
    MEDALLISTS,
    SCHEDULES,
    VENUES,
    NOC_META,
    NOC_LOOKUP,
    ATHLETE_MEDALS,
) = load_data()

ATHLETES_BY_CODE = ATHLETES.set_index("code").to_dict("index")
ALL_NOCS = sorted(NOC_META["code"].dropna().unique().tolist())
NOC_LABELS = {
    r.noc: f"{r.noc} — {r.country}" for r in NOC_META.itertuples()
}
ALL_SPORTS = sorted(ATHLETE_SPORT["sport"].dropna().unique().tolist())
ALL_DISCIPLINES = sorted(SCHEDULES["discipline"].dropna().unique().tolist())
MEDAL_TYPES = ["Gold", "Silver", "Bronze"]

# Reference values used for local explanation (dataset medians / modes)
_MEDAL_MOD = ATHLETES.copy()
REFERENCE_ROW = {
    "age": float(ATHLETES["age"].median()),
    "height": float(ATHLETES["height"].median()),
    "weight": float(ATHLETES["weight"].median()),
    "bmi": float(ATHLETES["bmi"].median()),
    "gender": ATHLETES["gender"].mode().iloc[0],
    "sport": ATHLETES["primary_sport"].mode().iloc[0],
    "country_code": ATHLETES["country_code"].mode().iloc[0],
}

# Precomputed lookup tables used by inference explanations
SPORT_MEDAL_RATE = (
    _MEDAL_MOD.groupby("primary_sport")["won_medal"].mean().to_dict()
)
NOC_MEDAL_STRENGTH = (
    MEDALS.groupby("noc").size().to_dict()
)
SPORT_GENDER_MEDALLIST_STATS = (
    _MEDAL_MOD[_MEDAL_MOD["won_medal"]]
    .groupby(["primary_sport", "gender"])
    .agg(avg_age=("age", "mean"), avg_height=("height", "mean"), avg_weight=("weight", "mean"))
    .to_dict("index")
)

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
MODEL_BUNDLE = None
MODEL_META = None
MODEL_ERROR = None
try:
    MODEL_BUNDLE = joblib.load(MODEL_DIR / "best_model.joblib")
    with open(MODEL_DIR / "model_metadata.json", "r", encoding="utf-8") as fh:
        MODEL_META = json.load(fh)
except Exception as exc:  # pragma: no cover
    MODEL_ERROR = str(exc)
    MODEL_BUNDLE = None
    MODEL_META = None


# ---------------------------------------------------------------------------
# W&B monitoring state (gracefully disabled/offline when not configured)
# ---------------------------------------------------------------------------
WANDB_RUN = None
WANDB_ENABLED = False
WANDB_MODE_USED = "disabled"
WANDB_MESSAGE = "W&B not initialised"
WANDB_URL = None

_monitor_lock = threading.Lock()
MONITOR = {
    "n": 0,
    "latencies": deque(maxlen=200),
    "probas": deque(maxlen=500),
    "preds": deque(maxlen=500),
    "ages": deque(maxlen=500),
    "recent": deque(maxlen=15),
}


def init_inference_wandb():
    global WANDB_RUN, WANDB_ENABLED, WANDB_MODE_USED, WANDB_MESSAGE, WANDB_URL
    try:
        import wandb
    except Exception as exc:
        WANDB_MESSAGE = f"wandb not installed ({exc})"
        return
    mode = os.getenv("WANDB_MODE", "").strip().lower()
    if not mode or mode == "auto":
        mode = "online" if os.getenv("WANDB_API_KEY") else "offline"
    if mode in {"disabled", "off", "none"}:
        WANDB_MODE_USED = "disabled"
        WANDB_MESSAGE = "W&B logging disabled (WANDB_MODE)"
        return
    if mode == "online" and not os.getenv("WANDB_API_KEY"):
        mode = "offline"
    os.environ["WANDB_MODE"] = mode
    try:
        WANDB_RUN = wandb.init(
            project=WANDB_PROJECT,
            entity=WANDB_ENTITY,
            mode=mode,
            job_type="gradio-inference",
            name=f"gradio-inference-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}",
            config={
                "app": "gradio-paris2024-dashboard",
                "model_name": MODEL_META.get("model_name") if MODEL_META else None,
                "threshold": MODEL_BUNDLE.get("threshold") if MODEL_BUNDLE else None,
            },
        )
        WANDB_ENABLED = True
        WANDB_MODE_USED = mode
        WANDB_MESSAGE = f"W&B connected ({mode}) · project: {WANDB_PROJECT}"
        try:
            WANDB_URL = WANDB_RUN.get_url()
        except Exception:
            WANDB_URL = None
    except Exception as exc:
        WANDB_ENABLED = False
        WANDB_MODE_USED = "disabled"
        WANDB_MESSAGE = f"W&B unavailable: {exc}"
        WANDB_RUN = None


def log_inference_wandb(payload: dict) -> None:
    if not WANDB_ENABLED or WANDB_RUN is None:
        return
    try:
        WANDB_RUN.log(payload)
        with _monitor_lock:
            n = MONITOR["n"]
            if n > 0 and n % 25 == 0:
                probs = list(MONITOR["probas"])
                lats = list(MONITOR["latencies"])
                ages = [a for a in MONITOR["ages"] if a is not None]
                baseline = (MODEL_META or {}).get("baseline", {})
                WANDB_RUN.log(
                    {
                        "monitor/query_count": n,
                        "monitor/mean_predicted_probability": float(np.mean(probs)) if probs else 0.0,
                        "monitor/positive_prediction_rate": float(np.mean(list(MONITOR["preds"]))) if probs else 0.0,
                        "monitor/avg_latency_ms": float(np.mean(lats)) if lats else 0.0,
                        "monitor/mean_age": float(np.mean(ages)) if ages else 0.0,
                        "monitor/age_drift_vs_baseline": (
                            float(np.mean(ages) - baseline.get("age_mean", np.mean(ages)))
                            if ages else 0.0
                        ),
                    }
                )
                import wandb

                recent = list(MONITOR["recent"])
                if recent:
                    table = wandb.Table(
                        columns=[
                            "timestamp", "gender", "sport", "noc", "age",
                            "medal_probability", "prediction", "confidence", "latency_ms",
                        ]
                    )
                    for r in recent:
                        table.add_data(
                            r["timestamp"], r["gender"], r["sport"], r["noc"], r["age"],
                            r["probability"], r["prediction"], r["confidence"], r["latency_ms"],
                        )
                    WANDB_RUN.log({"monitor/recent_predictions": table})
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Chart / HTML helpers
# ---------------------------------------------------------------------------
def empty_fig(message: str, height: int = 360) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message, showarrow=False, xref="paper", yref="paper",
        x=0.5, y=0.5, font=dict(size=15, color="#64748B"),
    )
    fig.update_layout(
        height=height, margin=dict(l=20, r=20, t=30, b=20),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False), yaxis=dict(visible=False),
    )
    return fig


def style_fig(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        height=height,
        template="plotly_white",
        font=dict(family="Inter, system-ui, -apple-system, sans-serif", size=12, color="#1E293B"),
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    return fig


def _apply_medal_filters(nocs, sports, medal_types) -> pd.DataFrame:
    df = MEDALS
    if nocs:
        df = df[df["noc"].isin(nocs)]
    if sports:
        df = df[df["discipline"].isin(sports)]
    if medal_types:
        df = df[df["medal_short"].isin(medal_types)]
    else:
        df = df.iloc[0:0]
    return df


def _apply_athlete_filters(nocs, sports) -> pd.DataFrame:
    codes = None
    if nocs:
        codes = set(ATHLETES.loc[ATHLETES["country_code"].isin(nocs), "code"])
    if sports:
        sport_codes = set(ATHLETE_SPORT.loc[ATHLETE_SPORT["sport"].isin(sports), "code"])
        codes = sport_codes if codes is None else (codes & sport_codes)
    df = ATHLETES if codes is None else ATHLETES[ATHLETES["code"].isin(codes)]
    return df


def make_kpi_html(med: pd.DataFrame, ath: pd.DataFrame) -> str:
    n_athletes = int(ath["code"].nunique()) if len(ath) else 0
    countries = set(ath["country_code"].dropna()) | set(med["noc"].dropna())
    sports = set(ath["primary_sport"].dropna())
    # include sports that appear through multi-discipline athletes or filtered medals
    if len(ath):
        sports |= set(ath["code"].map(lambda c: ATHLETES_BY_CODE.get(c, {}).get("primary_sport", "")))
    if len(med):
        sports |= set(med["discipline"].dropna())
    sports.discard("")
    n_countries = len(countries)
    n_sports = len(sports)
    n_medals = int(len(med))
    n_events = int(med["event"].nunique()) if len(med) else 0

    cards = [
        ("Total Athletes", f"{n_athletes:,}", "🏃"),
        ("Countries", f"{n_countries:,}", "🌍"),
        ("Sports", f"{n_sports:,}", "🏅"),
        ("Medals", f"{n_medals:,}", "🥇"),
        ("Events", f"{n_events:,}", "🗓️"),
    ]
    inner = "".join(
        f"""<div class="kpi-card">
              <div class="kpi-icon">{icon}</div>
              <div class="kpi-value">{val}</div>
              <div class="kpi-label">{label}</div>
            </div>"""
        for label, val, icon in cards
    )
    return f'<div class="kpi-grid">{inner}</div>'


def make_donut(med: pd.DataFrame) -> go.Figure:
    if len(med) == 0:
        return empty_fig("No medals match the current filters", 400)
    counts = (
        med["medal_short"].value_counts()
        .reindex(MEDAL_TYPES).fillna(0).astype(int)
    )
    counts = counts[counts > 0]
    fig = go.Figure(
        go.Pie(
            labels=counts.index,
            values=counts.values,
            hole=0.58,
            sort=False,
            direction="clockwise",
            marker=dict(colors=[MEDAL_COLORS[k] for k in counts.index], line=dict(color="white", width=2)),
            textinfo="label+percent",
            textfont=dict(size=13),
            hovertemplate="<b>%{label}</b><br>%{value} medals (%{percent})<extra></extra>",
        )
    )
    fig.add_annotation(
        text=f"<b>{int(counts.sum())}</b><br><span style='font-size:12px;color:#64748B'>medals</span>",
        showarrow=False, x=0.5, y=0.5, font=dict(size=20, color="#0F172A"),
    )
    fig.update_layout(
        title=dict(text="Medal distribution", x=0.02, xanchor="left"),
        showlegend=False,
        height=400,
        template="plotly_white",
        margin=dict(l=20, r=20, t=60, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def make_top10(med: pd.DataFrame) -> go.Figure:
    if len(med) == 0:
        return empty_fig("No medals match the current filters", 420)
    grp = (
        med.groupby(["noc", "country", "medal_short"]).size().unstack(fill_value=0)
    )
    for m in MEDAL_TYPES:
        if m not in grp.columns:
            grp[m] = 0
    grp["Total"] = grp[MEDAL_TYPES].sum(axis=1)
    top = grp.sort_values("Total", ascending=False).head(10)
    top = top.iloc[::-1].reset_index()
    top["label"] = top["noc"]

    fig = go.Figure()
    for m in ["Bronze", "Silver", "Gold"]:
        fig.add_trace(
            go.Bar(
                y=top["label"],
                x=top[m],
                name=m,
                orientation="h",
                marker=dict(color=MEDAL_COLORS[m]),
                customdata=np.stack([top["country"], top["Total"]], axis=-1),
                hovertemplate="<b>%{y}</b> — %{customdata[0]}<br>%{fullData.name}: %{x}<br>Total medals: %{customdata[1]}<extra></extra>",
            )
        )
    fig.update_layout(
        title=dict(text="Top 10 medal standings", x=0.02, xanchor="left"),
        barmode="stack", height=440,
        xaxis=dict(title="Medals", gridcolor="#E2E8F0"),
        yaxis=dict(title=None),
        legend=dict(traceorder="normal"),
    )
    return style_fig(fig, 440)


def make_choropleth(med: pd.DataFrame) -> go.Figure:
    if len(med) == 0:
        return empty_fig("No medals to map", 460)
    d = med.dropna(subset=["iso3"]).copy()
    if len(d) == 0:
        return empty_fig("No geolocatable countries for the current filters", 460)
    grp = (
        d.groupby(["iso3", "noc", "country"], as_index=False)
        .size().rename(columns={"size": "medals"})
    )
    fig = go.Figure(
        go.Choropleth(
            locations=grp["iso3"],
            z=grp["medals"],
            text=grp["country"],
            customdata=grp["noc"],
            colorscale="YlOrRd",
            marker=dict(line=dict(color="white", width=0.6)),
            colorbar=dict(title="Medals", thickness=14, len=0.7),
            hovertemplate="<b>%{text}</b> (%{customdata})<br>Medals: %{z}<extra></extra>",
        )
    )
    fig.update_geos(
        showframe=False, showcoastlines=False,
        projection_type="natural earth",
        bgcolor="rgba(0,0,0,0)",
        landcolor="#F1F5F9", oceancolor="#E0F2FE", showocean=True,
        showcountries=True, countrycolor="#CBD5E1",
    )
    fig.update_layout(
        title=dict(text="Medals by country", x=0.02, xanchor="left"),
        height=460, margin=dict(l=10, r=10, t=55, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color="#1E293B"),
    )
    return fig


def make_sunburst(med: pd.DataFrame) -> go.Figure:
    if len(med) == 0:
        return empty_fig("No medals to show in the hierarchy", 500)
    d = med.copy()
    labels, ids, parents, values = [], [], [], []
    root = "Paris 2024"
    total = len(d)
    labels.append(f"All medals ({total})")
    ids.append("root")
    parents.append("")
    values.append(total)

    cont_counts = d.groupby("continent").size().sort_values(ascending=False)
    for cont, ccount in cont_counts.items():
        cid = f"c::{cont}"
        labels.append(cont)
        ids.append(cid)
        parents.append("root")
        values.append(int(ccount))

        sub_c = d[d["continent"] == cont]
        country_counts = (
            sub_c.groupby(["noc", "country"]).size().sort_values(ascending=False)
        )
        for (noc, country), cocount in country_counts.items():
            coid = f"co::{cont}::{noc}"
            labels.append(f"{noc} — {country}")
            ids.append(coid)
            parents.append(cid)
            values.append(int(cocount))

            sub_co = sub_c[sub_c["noc"] == noc]
            sport_counts = sub_co.groupby("discipline").size().sort_values(ascending=False)
            for sport, scount in sport_counts.items():
                sid = f"sp::{cont}::{noc}::{sport}"
                labels.append(sport)
                ids.append(sid)
                parents.append(coid)
                values.append(int(scount))

    fig = go.Figure(
        go.Sunburst(
            labels=labels,
            ids=ids,
            parents=parents,
            values=values,
            branchvalues="total",
            maxdepth=4,
            insidetextorientation="radial",
            hovertemplate="<b>%{label}</b><br>%{value} medals (%{percentRoot:.1%} of filtered)<extra></extra>",
            marker=dict(line=dict(color="white", width=1.5)),
        )
    )
    fig.update_layout(
        title=dict(text="Medal hierarchy: Continent → Country → Sport", x=0.02, xanchor="left"),
        height=520, margin=dict(l=10, r=10, t=60, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color="#1E293B"),
    )
    return fig


def make_grouped_comparison(med: pd.DataFrame) -> go.Figure:
    if len(med) == 0:
        return empty_fig("No medals to compare", 440)
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Medals by continent & type", "Top countries & medal type"),
        horizontal_spacing=0.14,
    )

    cont = (
        med.groupby(["continent", "medal_short"]).size().unstack(fill_value=0)
    )
    for m in MEDAL_TYPES:
        if m not in cont.columns:
            cont[m] = 0
    cont["Total"] = cont[MEDAL_TYPES].sum(axis=1)
    cont = cont.sort_values("Total", ascending=False).head(7)
    for m in MEDAL_TYPES:
        fig.add_trace(
            go.Bar(
                x=cont.index, y=cont[m], name=m,
                marker=dict(color=MEDAL_COLORS[m]),
                legendgroup=m, showlegend=True,
                hovertemplate="<b>%{x}</b><br>" + m + ": %{y}<extra></extra>",
            ),
            row=1, col=1,
        )

    ctry = (
        med.groupby(["noc", "medal_short"]).size().unstack(fill_value=0)
    )
    for m in MEDAL_TYPES:
        if m not in ctry.columns:
            ctry[m] = 0
    ctry["Total"] = ctry[MEDAL_TYPES].sum(axis=1)
    ctry = ctry.sort_values("Total", ascending=False).head(10)
    for m in MEDAL_TYPES:
        fig.add_trace(
            go.Bar(
                x=ctry.index, y=ctry[m], name=m,
                marker=dict(color=MEDAL_COLORS[m]),
                legendgroup=m, showlegend=False,
                hovertemplate="<b>%{x}</b><br>" + m + ": %{y}<extra></extra>",
            ),
            row=1, col=2,
        )

    fig.update_layout(barmode="group", height=450, template="plotly_white")
    fig.update_xaxes(title=None, tickangle=-30)
    fig.update_yaxes(title="Medals", gridcolor="#E2E8F0")
    fig.update_layout(
        margin=dict(l=20, r=20, t=70, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1),
        font=dict(family="Inter, system-ui, sans-serif", color="#1E293B"),
    )
    return fig


def make_avatar(name: str, code: str) -> str:
    initials = "".join(part[0] for part in str(name).replace("-", " ").split()[:2]).upper()
    if not initials:
        initials = "ATH"
    palette = [
        ("#0055A4", "#3B82F6"), ("#EF4135", "#F97316"), ("#16A34A", "#34D399"),
        ("#7C3AED", "#A78BFA"), ("#D4A017", "#FBBF24"), ("#0F766E", "#2DD4BF"),
    ]
    h = int(hashlib.md5(str(code).encode("utf-8")).hexdigest(), 16)
    c1, c2 = palette[h % len(palette)]
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="160" height="160" viewBox="0 0 160 160">
      <defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="{c1}"/><stop offset="100%" stop-color="{c2}"/>
      </linearGradient></defs>
      <rect width="160" height="160" rx="80" fill="url(#g)"/>
      <circle cx="80" cy="62" r="27" fill="rgba(255,255,255,0.25)"/>
      <path d="M29 150c4-35 25-51 51-51s47 16 51 51z" fill="rgba(255,255,255,0.25)"/>
      <text x="80" y="92" font-family="Arial, sans-serif" font-size="46" font-weight="700"
            fill="white" text-anchor="middle">{html.escape(initials)}</text>
    </svg>"""
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


def render_profile(code) -> str:
    if not code or str(code) not in ATHLETES_BY_CODE:
        return "<div class='profile-card profile-empty'>👆 Select an athlete to view their profile card.</div>"
    code = str(code)
    a = ATHLETES_BY_CODE[code]
    name = html.escape(str(a.get("name", "Unknown athlete")))
    noc = str(a.get("country_code", "—"))
    country = html.escape(str(a.get("country_long") or a.get("country") or noc))
    flag = flag_emoji(noc)
    gender = html.escape(str(a.get("gender", "—")))
    age = a.get("age")
    age_s = f"{age:.1f} years" if pd.notna(age) else "N/A"
    height = a.get("height")
    weight = a.get("weight")
    bmi = a.get("bmi")
    height_s = f"{height:.0f} cm" if pd.notna(height) else "N/A"
    weight_s = f"{weight:.0f} kg" if pd.notna(weight) else "N/A"
    bmi_s = f"{bmi:.1f}" if pd.notna(bmi) else "N/A"
    coach = a.get("coach")
    coach_s = html.escape(str(coach)) if pd.notna(coach) and str(coach).strip() else "—"
    disciplines = parse_list(a.get("disciplines"))
    events = parse_list(a.get("events"))
    disc_s = html.escape(", ".join(disciplines)) if disciplines else "—"
    events_s = html.escape(" • ".join(events[:3])) if events else "—"
    if len(events) > 3:
        events_s += f" <span class='muted'>+{len(events) - 3} more</span>"
    birth_place = a.get("birth_place")
    bp_s = html.escape(str(birth_place)) if pd.notna(birth_place) else "—"
    birth_date = a.get("birth_date")
    bd_s = html.escape(str(birth_date)) if pd.notna(birth_date) else "—"
    avatar = make_avatar(a.get("name", "Athlete"), code)

    medal_info = ATHLETE_MEDALS.get(code)
    if medal_info:
        medals_won = int(medal_info.get("medals_won", 0))
        medal_badge = f"<span class='pill pill-gold'>🏅 {medals_won} Olympic medal{'s' if medals_won > 1 else ''}</span>"
        medal_events = html.escape(str(medal_info.get("medal_events", "")))
    else:
        medal_badge = "<span class='pill pill-muted'>No medal in Paris 2024</span>"
        medal_events = ""

    medal_block = (
        f"<div class='profile-row'><span class='profile-key'>Paris 2024 medals</span>"
        f"<span class='profile-val'>{medal_events}</span></div>"
        if medal_events else ""
    )

    return f"""
    <div class="profile-card">
      <div class="profile-head">
        <img class="avatar" src="{avatar}" alt="Generated avatar for {name}" />
        <div class="profile-title">
          <h2>{name}</h2>
          <div class="profile-sub">{flag} <b>{html.escape(noc)}</b> · {country}</div>
          <div class="profile-pills">
            {medal_badge}
            <span class="pill pill-blue">{gender}</span>
            <span class="pill pill-blue">{age_s}</span>
          </div>
        </div>
      </div>
      <div class="profile-grid">
        <div class="profile-row"><span class="profile-key">Disciplines</span><span class="profile-val">{disc_s}</span></div>
        <div class="profile-row"><span class="profile-key">Events</span><span class="profile-val">{events_s}</span></div>
        <div class="profile-row"><span class="profile-key">Height</span><span class="profile-val">{height_s}</span></div>
        <div class="profile-row"><span class="profile-key">Weight</span><span class="profile-val">{weight_s}</span></div>
        <div class="profile-row"><span class="profile-key">BMI</span><span class="profile-val">{bmi_s}</span></div>
        <div class="profile-row"><span class="profile-key">Coach</span><span class="profile-val">{coach_s}</span></div>
        <div class="profile-row"><span class="profile-key">Born</span><span class="profile-val">{bd_s} · {bp_s}</span></div>
        {medal_block}
      </div>
    </div>
    """


def make_age_plot(ath: pd.DataFrame) -> go.Figure:
    if len(ath) == 0:
        return empty_fig("No athletes match the current filters", 400)
    df = ath.dropna(subset=["age"])
    if len(df) == 0:
        return empty_fig("Age data unavailable for this selection", 400)
    fig = go.Figure()
    for g in ["Female", "Male", "Unknown"]:
        sub = df[df["gender"] == g]
        if len(sub) == 0:
            continue
        fig.add_trace(
            go.Violin(
                x=sub["gender"],
                y=sub["age"],
                name=g,
                line_color=GENDER_COLORS.get(g, "#6B7280"),
                fillcolor=GENDER_COLORS.get(g, "#6B7280"),
                opacity=0.55,
                box_visible=True,
                meanline_visible=True,
                points="outliers",
                pointpos=0,
                jitter=0.25,
                scalemode="width",
                width=0.75,
                hovertemplate="<b>" + g + "</b><br>Age: %{y:.1f}<extra></extra>",
            )
        )
    fig.update_layout(
        title=dict(text=f"Age distribution by gender (n={len(df):,})", x=0.02, xanchor="left"),
        showlegend=False,
        xaxis=dict(title=None),
        yaxis=dict(title="Age (years)", gridcolor="#E2E8F0"),
    )
    return style_fig(fig, 410)


def make_gender_plot(ath: pd.DataFrame) -> go.Figure:
    if len(ath) == 0:
        return empty_fig("No athletes match the current filters", 400)
    counts = ath["gender"].value_counts()
    fig = go.Figure(
        go.Pie(
            labels=counts.index,
            values=counts.values,
            hole=0.56,
            sort=False,
            marker=dict(colors=[GENDER_COLORS.get(g, "#6B7280") for g in counts.index]),
            textinfo="label+percent",
            hovertemplate="<b>%{label}</b><br>%{value:,} athletes (%{percent})<extra></extra>",
            textfont=dict(size=13),
        )
    )
    fig.add_annotation(
        text=f"<b>{len(ath):,}</b><br><span style='font-size:11px;color:#64748B'>athletes</span>",
        showarrow=False, x=0.5, y=0.5, font=dict(size=18, color="#0F172A"),
    )
    fig.update_layout(
        title=dict(text="Gender distribution", x=0.02, xanchor="left"),
        showlegend=False, height=400,
        margin=dict(l=20, r=20, t=60, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def make_venue_map(sports) -> tuple[go.Figure, pd.DataFrame]:
    df = SCHEDULES
    if sports:
        df = df[df["discipline"].isin(sports)]
    if len(df) == 0:
        return empty_fig("No sessions match the current sport filter", 520), pd.DataFrame(
            columns=["Venue", "Sessions", "Events", "Sports"]
        )
    grp = (
        df.groupby(["venue", "lat", "lon"], as_index=False)
        .agg(
            sessions=("phase", "size"),
            events=("event", "nunique"),
            sports=("discipline", lambda x: ", ".join(sorted(set(x)))),
        )
        .dropna(subset=["lat", "lon"])
    )
    if len(grp) == 0:
        return empty_fig("Venue coordinates unavailable", 520), pd.DataFrame(
            columns=["Venue", "Sessions", "Events", "Sports"]
        )

    fig = go.Figure(
        go.Scattermap(
            lat=grp["lat"],
            lon=grp["lon"],
            mode="markers+text",
            marker=go.scattermap.Marker(
                size=np.sqrt(grp["sessions"].astype(float)) * 4.2 + 8,
                color=grp["sessions"],
                colorscale="Blues",
                showscale=True,
                colorbar=dict(title="Sessions", thickness=14, len=0.65),
                opacity=0.88,
            ),
            text=grp["venue"],
            textposition="top center",
            textfont=dict(size=10, color="#0F172A"),
            customdata=np.stack([grp["events"], grp["sessions"], grp["sports"]], axis=-1),
            hovertemplate=(
                "<b>%{text}</b><br>Events: %{customdata[0]}<br>"
                "Sessions: %{customdata[1]}<br>Sports: %{customdata[2]}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=dict(text="Paris 2024 competition venues", x=0.02, xanchor="left"),
        map=dict(
            style="open-street-map",
            center=dict(lat=48.8566, lon=2.3522),
            zoom=8.6,
        ),
        height=540,
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color="#1E293B"),
    )

    table = (
        grp[["venue", "events", "sessions", "sports"]]
        .rename(columns={"venue": "Venue", "events": "Events", "sessions": "Sessions", "sports": "Sports"})
        .sort_values("Sessions", ascending=False)
        .reset_index(drop=True)
    )
    return fig, table


def make_timeline(sports_global, timeline_sport, day_start, day_end, medal_only) -> go.Figure:
    df = SCHEDULES
    if timeline_sport and timeline_sport != "All":
        df = df[df["discipline"] == timeline_sport]
    elif sports_global:
        df = df[df["discipline"].isin(sports_global)]
    if df.empty:
        return empty_fig("No sessions match the timeline filters", 440)

    try:
        start_day, end_day = int(day_start), int(day_end)
    except Exception:
        start_day, end_day = 0, 18
    if end_day < start_day:
        start_day, end_day = end_day, start_day
    start_ts = SCHEDULE_DAY0 + pd.Timedelta(days=start_day)
    end_ts = SCHEDULE_DAY0 + pd.Timedelta(days=end_day + 1)
    df = df[(df["start_dt"] >= start_ts) & (df["start_dt"] < end_ts)]
    if medal_only:
        df = df[df["event_medal"] > 0]
    if df.empty:
        return empty_fig("No sessions in this window — widen the date range or untick 'Medal events only'", 440)

    total = len(df)
    shown = df.sort_values("start_dt").head(140).copy()
    shown["session_label"] = (
        shown["event"].astype(str) + " · " + shown["phase"].astype(str)
    )
    shown["Duration (min)"] = (
        (shown["end_dt"] - shown["start_dt"]).dt.total_seconds() / 60.0
    ).round(1)

    fig = px.timeline(
        shown,
        x_start="start_dt",
        x_end="end_dt",
        y="session_label",
        color="discipline",
        hover_name="event",
        hover_data={
            "phase": True,
            "venue": True,
            "start_dt": True,
            "end_dt": True,
            "Duration (min)": True,
            "discipline": False,
            "session_label": False,
        },
        color_discrete_sequence=px.colors.qualitative.Bold,
    )
    fig.update_yaxes(autorange="reversed", title=None, tickfont=dict(size=10))
    fig.update_xaxes(title="Date (Paris time)", gridcolor="#E2E8F0")
    fig.update_layout(
        title=dict(
            text=f"Competition schedule — showing {len(shown)} of {total:,} sessions",
            x=0.02, xanchor="left",
        ),
        height=max(440, min(760, 26 * len(shown) + 130)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10)),
        margin=dict(l=20, r=20, t=70, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color="#1E293B"),
    )
    return fig


def make_importance_plot() -> go.Figure:
    if not MODEL_META:
        return empty_fig("Model metadata unavailable — run train.py", 400)
    importance = MODEL_META.get("feature_importance", [])[:8]
    items = list(reversed(importance))
    labels = [FEATURE_LABELS.get(i["feature"], i["feature"]) for i in items]
    values = [float(i["importance"]) * 100 for i in items]
    colors = ["#0055A4" if v >= (max(values) if values else 0) * 0.5 else "#93C5FD" for v in values]
    fig = go.Figure(
        go.Bar(
            x=values, y=labels, orientation="h",
            marker=dict(color=colors),
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Relative importance: %{x:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="Global model drivers", x=0.02, xanchor="left"),
        xaxis=dict(title="Relative importance (%)", gridcolor="#E2E8F0"),
        yaxis=dict(title=None),
        margin=dict(l=20, r=40, t=60, b=20),
        height=390,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color="#1E293B"),
    )
    return fig


# ---------------------------------------------------------------------------
# Main dashboard update callback
# ---------------------------------------------------------------------------
MAX_ATHLETE_OPTIONS = 300


def search_athletes(nocs, sports, query):
    """Dynamic athlete search across all 11k athletes while keeping the UI payload small."""
    nocs = nocs or []
    sports = sports or []
    ath = _apply_athlete_filters(nocs, sports)
    q = (query or "").strip().lower()
    if q:
        labels = ath["search_label"].astype(str).str.lower()
        ath = ath[labels.str.contains(q, regex=False)]
    ath = ath.sort_values("name")
    choices = [
        (row.search_label, row.code)
        for row in ath[["search_label", "code"]].head(MAX_ATHLETE_OPTIONS).itertuples(index=False)
    ]
    selected = choices[0][1] if choices else None
    return gr.update(choices=choices, value=selected), render_profile(selected)


def update_dashboard(nocs, sports, medal_types, timeline_sport, day_start, day_end, medal_only):
    nocs = nocs or []
    sports = sports or []
    medal_types = medal_types or []

    med = _apply_medal_filters(nocs, sports, medal_types)
    ath = _apply_athlete_filters(nocs, sports)

    kpi_html = make_kpi_html(med, ath)
    donut = make_donut(med)
    top10 = make_top10(med)
    choropleth = make_choropleth(med)
    sunburst = make_sunburst(med)
    grouped = make_grouped_comparison(med)
    age_plot = make_age_plot(ath)
    gender_plot = make_gender_plot(ath)
    venue_map, venue_table = make_venue_map(sports)
    timeline = make_timeline(sports, timeline_sport, day_start, day_end, medal_only)

    # Athlete dropdown choices (cap payload slightly on huge selections? keep all)
    filtered_sorted = ath.sort_values("name")
    choices = [
        (row.search_label, row.code)
        for row in filtered_sorted[["search_label", "code"]]
        .head(MAX_ATHLETE_OPTIONS).itertuples(index=False)
    ]
    selected = choices[0][1] if choices else None
    profile_html = render_profile(selected)

    dropdown_update = gr.update(choices=choices, value=selected)

    return (
        kpi_html, donut, top10, choropleth, sunburst, grouped,
        dropdown_update, profile_html, age_plot, gender_plot,
        venue_map, venue_table, timeline,
    )


def on_athlete_change(code):
    return render_profile(code)


# ---------------------------------------------------------------------------
# ML inference callback
# ---------------------------------------------------------------------------
def _format_pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def predict_medal(gender, sport, noc, age, height, weight, unknown_height, unknown_weight):
    t0 = time.perf_counter()
    if MODEL_BUNDLE is None or MODEL_META is None:
        msg = (
            "<div class='result-card error'>⚠️ Model artifacts not found. "
            "Run <code>python train.py</code> first.</div>"
        )
        return msg, make_importance_plot(), render_monitor_html(), _recent_df()

    h = np.nan if unknown_height else float(height)
    w = np.nan if unknown_weight else float(weight)
    bmi = w / ((h / 100.0) ** 2) if (pd.notna(h) and pd.notna(w) and h > 0) else np.nan

    input_row = {
        "age": float(age) if age is not None else np.nan,
        "height": h,
        "weight": w,
        "bmi": float(bmi) if pd.notna(bmi) else np.nan,
        "gender": str(gender),
        "sport": str(sport),
        "country_code": str(noc),
    }
    feature_order = ["age", "height", "weight", "bmi", "gender", "sport", "country_code"]
    pipeline = MODEL_BUNDLE["pipeline"]
    threshold = float(MODEL_BUNDLE.get("threshold", 0.5))

    # Build original row + one perturbation row per feature for local explanations
    rows = [dict(input_row)]
    for feat in ["age", "height", "weight", "bmi", "gender", "sport", "country_code"]:
        r = dict(input_row)
        r[feat] = REFERENCE_ROW[feat]
        rows.append(r)
    batch = pd.DataFrame(rows, columns=feature_order)
    probs = pipeline.predict_proba(batch)[:, 1]
    proba = float(probs[0])
    pred = int(proba >= threshold)
    confidence = proba if pred else 1.0 - proba
    latency_ms = (time.perf_counter() - t0) * 1000.0

    # Local contribution = original probability minus perturbation-to-baseline probability
    deltas = []
    for i, feat in enumerate(["age", "height", "weight", "bmi", "gender", "sport", "country_code"]):
        delta = proba - float(probs[i + 1])
        deltas.append((feat, delta))
    deltas.sort(key=lambda kv: abs(kv[1]), reverse=True)
    top_local = deltas[:4]

    # Explanation bullets
    local_items = []
    for feat, delta in top_local:
        label = FEATURE_LABELS.get(feat, feat)
        if abs(delta) < 0.005:
            arrow, direction = "•", "little effect"
        elif delta > 0:
            arrow, direction = "▲", "pushes probability up"
        else:
            arrow, direction = "▼", "pushes probability down"
        local_items.append(
            f"<li><b>{label}</b> <span class='delta {'up' if delta > 0 else 'down'}'>{arrow} "
            f"{abs(delta) * 100:.1f} pts</span> — {direction} vs. dataset baseline</li>"
        )
    local_html = "<ul class='explain-list'>" + "".join(local_items) + "</ul>"

    # Contextual insights
    context = []
    sport_rate = SPORT_MEDAL_RATE.get(str(sport))
    if sport_rate is not None:
        context.append(f"<b>{html.escape(str(sport))}</b> athletes won a medal {sport_rate:.1%} of the time in Paris 2024.")
    noc_total = NOC_MEDAL_STRENGTH.get(str(noc))
    if noc_total is not None:
        context.append(f"<b>{html.escape(str(noc))}</b> ({html.escape(NOC_LABELS.get(str(noc), str(noc)))}) collected <b>{int(noc_total)}</b> medals in Paris 2024.")
    group_stats = SPORT_GENDER_MEDALLIST_STATS.get((str(sport), str(gender)))
    if group_stats:
        if pd.notna(group_stats.get("avg_age")):
            context.append(
                f"Medallists in {html.escape(str(sport))} ({gender}) averaged "
                f"<b>{group_stats['avg_age']:.1f} years</b>; this athlete is <b>{float(age):.1f}</b>."
            )
        if pd.notna(h) and pd.notna(group_stats.get("avg_height")):
            context.append(
                f"Medallist average height in this group: <b>{group_stats['avg_height']:.0f} cm</b>; input: <b>{h:.0f} cm</b>."
            )
    context_html = "".join(f"<li>{c}</li>" for c in context)

    # Risk label / colour
    if pred:
        verdict = "Predicted medalist"
        verdict_cls = "verdict-yes"
        risk_label = "High likelihood" if proba >= 0.75 else "Likely medal contender"
    else:
        verdict = "Unlikely to medal"
        verdict_cls = "verdict-no"
        risk_label = "Moderate likelihood" if proba >= threshold * 0.65 else "Low likelihood"

    bar_width = max(0.0, min(100.0, proba * 100.0))
    threshold_pct = max(0.0, min(100.0, threshold * 100.0))
    height_note = "Unknown" if unknown_height else f"{h:.0f} cm"
    weight_note = "Unknown" if unknown_weight else f"{w:.0f} kg"
    bmi_note = f"{bmi:.1f}" if pd.notna(bmi) else "N/A"

    result_html = f"""
    <div class="result-card">
      <div class="result-top">
        <div>
          <div class="result-eyebrow">Predicted Olympic medal probability</div>
          <div class="result-prob">{_format_pct(proba)}</div>
          <div class="result-sub">Decision threshold: {_format_pct(threshold)} · Confidence in predicted class ({verdict}): <b>{_format_pct(confidence)}</b></div>
        </div>
        <div class="verdict {verdict_cls}">{verdict}</div>
      </div>
      <div class="prob-track" title="Medal probability">
        <div class="prob-fill" style="width:{bar_width:.1f}%"></div>
        <div class="prob-threshold" style="left:{threshold_pct:.1f}%" title="Decision threshold"></div>
      </div>
      <div class="result-meta">
        <span>🏅 {risk_label}</span>
        <span>⚖️ Model: {html.escape(str(MODEL_META.get('model_name', '—')))}</span>
        <span>🎯 Test ROC-AUC: {MODEL_META.get('metrics', {}).get('roc_auc', 0):.3f}</span>
        <span>⏱️ Inference: {latency_ms:.1f} ms</span>
      </div>
      <div class="result-grid">
        <div class="result-box">
          <h4>Input profile</h4>
          <div class="mini-grid">
            <div><span>Gender</span><b>{html.escape(str(gender))}</b></div>
            <div><span>Sport</span><b>{html.escape(str(sport))}</b></div>
            <div><span>Country</span><b>{html.escape(str(noc))}</b></div>
            <div><span>Age</span><b>{float(age):.1f} yrs</b></div>
            <div><span>Height</span><b>{height_note}</b></div>
            <div><span>Weight</span><b>{weight_note}</b></div>
            <div><span>BMI</span><b>{bmi_note}</b></div>
          </div>
        </div>
        <div class="result-box">
          <h4>Why this prediction?</h4>
          <div class="muted small">Local sensitivity: change each input to the dataset baseline and measure the probability shift.</div>
          {local_html}
        </div>
      </div>
      <div class="result-box context-box">
        <h4>Context from Paris 2024</h4>
        <ul class="explain-list">{context_html}</ul>
      </div>
    </div>
    """

    # Monitoring / W&B logging
    timestamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
    with _monitor_lock:
        MONITOR["n"] += 1
        MONITOR["latencies"].append(latency_ms)
        MONITOR["probas"].append(proba)
        MONITOR["preds"].append(pred)
        MONITOR["ages"].append(float(age))
        MONITOR["recent"].appendleft(
            {
                "timestamp": timestamp,
                "gender": str(gender),
                "sport": str(sport),
                "noc": str(noc),
                "age": round(float(age), 1),
                "probability": round(proba, 4),
                "prediction": "Medal" if pred else "No medal",
                "confidence": round(confidence, 4),
                "latency_ms": round(latency_ms, 2),
            }
        )

    log_inference_wandb(
        {
            "inference/latency_ms": latency_ms,
            "inference/medal_probability": proba,
            "inference/predicted_medal": pred,
            "inference/confidence": confidence,
            "inference/age": float(age),
            "inference/height_missing": int(bool(unknown_height)),
            "inference/weight_missing": int(bool(unknown_weight)),
            "inference/sport": str(sport),
            "inference/noc": str(noc),
            "inference/gender": str(gender),
        }
    )

    return result_html, make_importance_plot(), render_monitor_html(), _recent_df()


def render_monitor_html() -> str:
    with _monitor_lock:
        n = MONITOR["n"]
        lats = list(MONITOR["latencies"])
        probs = list(MONITOR["probas"])
        preds = list(MONITOR["preds"])
        ages = list(MONITOR["ages"])
    avg_lat = float(np.mean(lats)) if lats else 0.0
    mean_prob = float(np.mean(probs)) if probs else 0.0
    pos_rate = float(np.mean(preds)) if preds else 0.0
    baseline = (MODEL_META or {}).get("baseline", {})
    mean_age = float(np.mean(ages)) if ages else 0.0
    age_drift = mean_age - baseline.get("age_mean", mean_age) if ages else 0.0

    if WANDB_ENABLED:
        badge_cls = "wb-on"
        badge_txt = f"W&B · {WANDB_MODE_USED}"
        link = (
            f"<a href='{html.escape(WANDB_URL)}' target='_blank'>Open W&B run ↗</a>"
            if WANDB_URL else ""
        )
    else:
        badge_cls = "wb-off"
        badge_txt = "W&B disabled"
        link = ""

    return f"""
    <div class="monitor-card">
      <div class="monitor-head">
        <span class="wb-badge {badge_cls}">● {html.escape(badge_txt)}</span>
        <span class="muted small">{html.escape(WANDB_MESSAGE)} {link}</span>
      </div>
      <div class="monitor-grid">
        <div><span>Queries</span><b>{n:,}</b></div>
        <div><span>Avg latency</span><b>{avg_lat:.1f} ms</b></div>
        <div><span>Mean P(medal)</span><b>{_format_pct(mean_prob)}</b></div>
        <div><span>Positive rate</span><b>{_format_pct(pos_rate)}</b></div>
        <div><span>Mean age</span><b>{mean_age:.1f}</b></div>
        <div><span>Age drift</span><b>{age_drift:+.2f} yrs</b></div>
      </div>
      <div class="muted small">Live metrics streamed to W&B (when configured): latency, probability distribution, prediction rate, feature drift and user feedback.</div>
    </div>
    """


def _recent_df() -> pd.DataFrame:
    with _monitor_lock:
        rows = list(MONITOR["recent"])
    if not rows:
        return pd.DataFrame(
            columns=["Time (UTC)", "Gender", "Sport", "NOC", "Age", "P(medal)", "Prediction", "Confidence", "Latency (ms)"]
        )
    df = pd.DataFrame(rows)
    df = df.rename(
        columns={
            "timestamp": "Time (UTC)", "gender": "Gender", "sport": "Sport", "noc": "NOC",
            "age": "Age", "probability": "P(medal)", "prediction": "Prediction",
            "confidence": "Confidence", "latency_ms": "Latency (ms)",
        }
    )
    return df


def submit_feedback(feedback: str) -> str:
    score = 1 if str(feedback).lower().startswith("👍") or "yes" in str(feedback).lower() else 0
    if WANDB_ENABLED and WANDB_RUN is not None:
        try:
            WANDB_RUN.log({"feedback/helpful": score, "feedback/helpful_text": str(feedback)})
        except Exception:
            pass
    icon = "🙏" if score else "📝"
    text = "Thanks! Your positive feedback was logged." if score else "Thanks! Your feedback was logged — it helps us improve the model."
    return f"<div class='feedback-ack'>{icon} {text}</div>"


# Initialise W&B inference run at import (offline if no key)
init_inference_wandb()


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
:root { --paris-blue:#0055A4; --paris-red:#EF4135; --gold:#D4A017; --ink:#0F172A; --muted:#64748B; }
.gradio-container { max-width: 1500px !important; font-family: Inter, system-ui, -apple-system, sans-serif; }
.hero { background: linear-gradient(120deg, #0055A4 0%, #1D4ED8 45%, #EF4135 100%); color:#fff;
        padding:22px 28px; border-radius:18px; margin-bottom:14px; box-shadow: 0 10px 30px rgba(0,85,164,.18); }
.hero h1 { margin:0 0 6px 0; font-size:27px; font-weight:800; letter-spacing:-.3px; color:#fff; }
.hero p { margin:0; opacity:.92; font-size:14px; color:#fff; }
.hero .hero-badges { margin-top:10px; display:flex; gap:8px; flex-wrap:wrap; }
.hero .hero-badge { background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.28);
                    padding:3px 10px; border-radius:999px; font-size:12px; }
.sidebar-card { background:#F8FAFC; border:1px solid #E2E8F0; border-radius:14px; padding:12px; }
.kpi-grid { display:grid; grid-template-columns: repeat(5, minmax(0,1fr)); gap:12px; margin:4px 0 6px 0; }
.kpi-card { background:#fff; border:1px solid #E2E8F0; border-radius:14px; padding:14px 16px;
            box-shadow:0 2px 10px rgba(15,23,42,.05); position:relative; overflow:hidden; }
.kpi-card:before { content:''; position:absolute; left:0; top:0; bottom:0; width:4px; background:linear-gradient(#0055A4,#EF4135); }
.kpi-icon { font-size:20px; }
.kpi-value { font-size:26px; font-weight:800; color:#0F172A; line-height:1.15; margin-top:4px; }
.kpi-label { font-size:12px; color:#64748B; text-transform:uppercase; letter-spacing:.5px; font-weight:600; }
.profile-card { background:#fff; border:1px solid #E2E8F0; border-radius:16px; padding:18px;
                box-shadow:0 3px 14px rgba(15,23,42,.06); }
.profile-empty { text-align:center; color:#64748B; padding:36px; }
.profile-head { display:flex; gap:16px; align-items:center; margin-bottom:14px; }
.avatar { width:92px; height:92px; border-radius:50%; border:3px solid #E2E8F0; object-fit:cover; }
.profile-title h2 { margin:0 0 2px 0; font-size:21px; color:#0F172A; }
.profile-sub { color:#475569; font-size:14px; margin-bottom:7px; }
.profile-pills { display:flex; gap:6px; flex-wrap:wrap; }
.pill { padding:3px 9px; border-radius:999px; font-size:11px; font-weight:700; }
.pill-gold { background:#FEF3C7; color:#92400E; }
.pill-blue { background:#DBEAFE; color:#1E40AF; }
.pill-muted { background:#F1F5F9; color:#64748B; }
.profile-grid { display:grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap:8px 16px; }
.profile-row { display:flex; flex-direction:column; padding:7px 10px; background:#F8FAFC; border-radius:10px; }
.profile-key { font-size:11px; text-transform:uppercase; letter-spacing:.4px; color:#64748B; font-weight:700; }
.profile-val { font-size:13px; color:#0F172A; margin-top:2px; }
.result-card { background:#fff; border:1px solid #E2E8F0; border-radius:16px; padding:18px;
               box-shadow:0 3px 14px rgba(15,23,42,.06); }
.result-card.error { background:#FEF2F2; border-color:#FECACA; color:#991B1B; }
.result-top { display:flex; justify-content:space-between; align-items:flex-start; gap:12px; flex-wrap:wrap; }
.result-eyebrow { font-size:12px; color:#64748B; font-weight:700; letter-spacing:.5px; text-transform:uppercase; }
.result-prob { font-size:44px; font-weight:850; color:#0F172A; line-height:1.05; }
.result-sub { font-size:12px; color:#64748B; margin-top:4px; }
.verdict { padding:7px 14px; border-radius:999px; font-weight:800; font-size:13px; white-space:nowrap; }
.verdict-yes { background:#DCFCE7; color:#166534; }
.verdict-no { background:#F1F5F9; color:#475569; }
.prob-track { position:relative; height:14px; background:#E2E8F0; border-radius:999px; margin:14px 0 10px 0; overflow:visible; }
.prob-fill { height:100%; border-radius:999px; background:linear-gradient(90deg,#0055A4,#EF4135); transition:width .35s ease; }
.prob-threshold { position:absolute; top:-4px; width:2px; height:22px; background:#0F172A; }
.result-meta { display:flex; flex-wrap:wrap; gap:8px 16px; font-size:12px; color:#475569; margin-bottom:12px; }
.result-grid { display:grid; grid-template-columns: minmax(0,1fr) minmax(0,1.3fr); gap:12px; }
.result-box { background:#F8FAFC; border-radius:12px; padding:12px 14px; }
.result-box h4 { margin:0 0 8px 0; font-size:13px; color:#0055A4; text-transform:uppercase; letter-spacing:.4px; }
.mini-grid { display:grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap:7px; }
.mini-grid div { display:flex; flex-direction:column; background:#fff; border:1px solid #E2E8F0; border-radius:8px; padding:6px 8px; }
.mini-grid span { font-size:10px; color:#64748B; text-transform:uppercase; letter-spacing:.3px; }
.mini-grid b { font-size:13px; color:#0F172A; }
.explain-list { margin:4px 0 0 0; padding-left:18px; font-size:13px; color:#334155; }
.explain-list li { margin-bottom:5px; }
.delta { font-weight:800; }
.delta.up { color:#15803D; }
.delta.down { color:#B91C1C; }
.context-box { margin-top:12px; }
.muted { color:#64748B; }
.small { font-size:12px; }
.monitor-card { background:#fff; border:1px solid #E2E8F0; border-radius:14px; padding:14px; }
.monitor-head { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-bottom:10px; }
.wb-badge { font-size:12px; font-weight:800; padding:3px 10px; border-radius:999px; }
.wb-on { background:#FEF3C7; color:#92400E; }
.wb-off { background:#F1F5F9; color:#64748B; }
.monitor-grid { display:grid; grid-template-columns: repeat(6, minmax(0,1fr)); gap:8px; margin-bottom:8px; }
.monitor-grid div { background:#F8FAFC; border-radius:10px; padding:8px 10px; display:flex; flex-direction:column; }
.monitor-grid span { font-size:10px; color:#64748B; text-transform:uppercase; letter-spacing:.3px; font-weight:700; }
.monitor-grid b { font-size:16px; color:#0F172A; }
.feedback-ack { background:#F0FDF4; border:1px solid #BBF7D0; color:#166534; padding:9px 12px; border-radius:10px; font-size:13px; }
footer { display:none !important; }
@media (max-width: 1100px) {
  .kpi-grid { grid-template-columns: repeat(2, minmax(0,1fr)); }
  .result-grid { grid-template-columns: 1fr; }
  .monitor-grid { grid-template-columns: repeat(3, minmax(0,1fr)); }
}
"""

HEADER_HTML = """
<div class="hero">
  <h1>🏅 Paris 2024 Olympic Games — Analytics & ML Command Center</h1>
  <p>End-to-end descriptive analytics + an explainable machine-learning medal predictor, tracked and monitored with Weights & Biases.</p>
  <div class="hero-badges">
    <span class="hero-badge">11,113 athletes</span>
    <span class="hero-badge">206 NOCs</span>
    <span class="hero-badge">45 sports</span>
    <span class="hero-badge">329 medal events</span>
    <span class="hero-badge">Random Forest · ROC-AUC ≈ 0.86</span>
  </div>
</div>
"""

DEFAULT_MEDALS = MEDAL_TYPES
INITIAL_TIMELINE_SPORT = "Athletics"
TIMELINE_SPORT_CHOICES = ["All"] + ALL_DISCIPLINES

ALL_CHOICES = [
    (row.search_label, row.code)
    for row in ATHLETES.sort_values("name")[["search_label", "code"]]
    .head(MAX_ATHLETE_OPTIONS).itertuples(index=False)
]
INITIAL_ATHLETE = ALL_CHOICES[0][1] if ALL_CHOICES else None

# Pre-compute initial dashboard values so the first paint is already populated
(
    INIT_KPI, INIT_DONUT, INIT_TOP10, INIT_MAP, INIT_SUNBURST, INIT_GROUPED,
    _INIT_DD, INIT_PROFILE, INIT_AGE, INIT_GENDER, INIT_VENUE_MAP,
    INIT_VENUE_TABLE, INIT_TIMELINE,
) = update_dashboard([], [], DEFAULT_MEDALS, INITIAL_TIMELINE_SPORT, 0, 18, True)

DEFAULT_ML_SPORT = "Athletics" if "Athletics" in ALL_SPORTS else ALL_SPORTS[0]
DEFAULT_ML_NOC = "FRA" if "FRA" in ALL_NOCS else ALL_NOCS[0]
INIT_IMPORTANCE = make_importance_plot()
INIT_MONITOR = render_monitor_html()
INIT_RECENT = _recent_df()


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Paris 2024 Olympics — Analytics & ML", fill_width=True) as demo:
        gr.HTML(HEADER_HTML)

        with gr.Row():
            # ---------------- Global filters sidebar ----------------
            with gr.Column(scale=1, min_width=280):
                with gr.Group(elem_classes=["sidebar-card"]):
                    gr.Markdown("### 🎛️ Global filters")
                    noc_filter = gr.Dropdown(
                        choices=[(NOC_LABELS.get(n, n), n) for n in ALL_NOCS],
                        value=[],
                        multiselect=True,
                        filterable=True,
                        label="🌍 Country (NOC)",
                        info="Leave empty = all countries",
                    )
                    sport_filter = gr.Dropdown(
                        choices=ALL_SPORTS,
                        value=[],
                        multiselect=True,
                        filterable=True,
                        label="🏆 Sport / discipline",
                        info="Leave empty = all sports",
                    )
                    medal_filter = gr.CheckboxGroup(
                        choices=MEDAL_TYPES,
                        value=DEFAULT_MEDALS,
                        label="🥇 Medal types",
                    )
                    reset_btn = gr.Button("↺ Reset filters", variant="secondary", size="sm")
                    gr.Markdown(
                        "<div class='small muted'>Filters update every analytics tab live. "
                        "The AI tab uses the trained model independently.</div>"
                    )

            # ---------------- Tabs ----------------
            with gr.Column(scale=4):
                with gr.Tabs():
                    # ===== Tab 1 =====
                    with gr.Tab("📊 Overview & KPIs"):
                        kpi_html = gr.HTML(INIT_KPI)
                        with gr.Row():
                            donut = gr.Plot(INIT_DONUT, label="Medal distribution")
                            top10 = gr.Plot(INIT_TOP10, label="Top 10 medal standings")
                        gr.Markdown(
                            "<div class='small muted'>💡 Tip: hover any chart for details. "
                            "Use the sidebar to drill into a country, sport or medal type.</div>"
                        )

                    # ===== Tab 2 =====
                    with gr.Tab("🌍 Global & Continental Analysis"):
                        with gr.Row():
                            map_plot = gr.Plot(INIT_MAP, label="World medal map")
                            sunburst = gr.Plot(INIT_SUNBURST, label="Medal hierarchy")
                        grouped_plot = gr.Plot(INIT_GROUPED, label="Comparison charts")
                        gr.Markdown(
                            "<div class='small muted'>Hierarchy drill-down: click a continent, "
                            "country or sport slice in the sunburst to zoom in.</div>"
                        )

                    # ===== Tab 3 =====
                    with gr.Tab("🏃 Athlete Performance & Profiles"):
                        with gr.Row():
                            with gr.Column(scale=1):
                                athlete_search = gr.Textbox(
                                    label="🔎 Search athletes",
                                    placeholder="Type a name, country code or sport — e.g. Marchand, USA, Swimming",
                                    value="",
                                )
                                athlete_dd = gr.Dropdown(
                                    choices=ALL_CHOICES,
                                    value=INITIAL_ATHLETE,
                                    filterable=True,
                                    label="Select an athlete",
                                    info="Top 300 matches shown — refine with the search box above",
                                )
                                profile_html = gr.HTML(INIT_PROFILE)
                            with gr.Column(scale=1):
                                age_plot = gr.Plot(INIT_AGE, label="Age distribution")
                                gender_plot = gr.Plot(INIT_GENDER, label="Gender distribution")

                    # ===== Tab 4 =====
                    with gr.Tab("🏟️ Competition Arena & Schedule"):
                        with gr.Row():
                            timeline_sport = gr.Dropdown(
                                choices=TIMELINE_SPORT_CHOICES,
                                value=INITIAL_TIMELINE_SPORT,
                                filterable=True,
                                label="🏆 Timeline discipline",
                                scale=1,
                            )
                            day_start = gr.Slider(
                                minimum=0, maximum=18, step=1, value=0,
                                label="📅 From (days after 24 July)",
                                scale=1,
                            )
                            day_end = gr.Slider(
                                minimum=0, maximum=18, step=1, value=18,
                                label="📅 To (0 = 24 Jul · 18 = 11 Aug)",
                                scale=1,
                            )
                            medal_only = gr.Checkbox(
                                value=True,
                                label="🥇 Medal events only",
                                scale=1,
                            )
                        timeline_plot = gr.Plot(INIT_TIMELINE, label="Event schedule Gantt")
                        with gr.Row():
                            venue_map = gr.Plot(INIT_VENUE_MAP, label="Venue map")
                        venue_table = gr.Dataframe(
                            value=INIT_VENUE_TABLE,
                            label="Venue details",
                            interactive=False,
                            max_height=300,
                            show_search="search",
                        )

                    # ===== Tab 5: AI =====
                    with gr.Tab("🤖 AI Medal Predictor"):
                        gr.Markdown(
                            "### Predict whether an athlete would win an Olympic medal\n"
                            "Enter an athlete profile and click **Predict**. The Random Forest model "
                            "was trained on physical attributes, sport, gender and NOC (test ROC-AUC ≈ 0.859). "
                            "You get a calibrated probability, a confidence score, a local explanation of the "
                            "main drivers and context from the historical Paris 2024 data."
                        )
                        with gr.Row():
                            with gr.Column(scale=1):
                                with gr.Group():
                                    gender_in = gr.Radio(
                                        choices=["Female", "Male"],
                                        value="Female",
                                        label="👤 Gender",
                                    )
                                    sport_in = gr.Dropdown(
                                        choices=ALL_SPORTS,
                                        value=DEFAULT_ML_SPORT,
                                        filterable=True,
                                        label="🏆 Sport",
                                    )
                                    noc_in = gr.Dropdown(
                                        choices=[(NOC_LABELS.get(n, n), n) for n in ALL_NOCS],
                                        value=DEFAULT_ML_NOC,
                                        filterable=True,
                                        label="🌍 Country / NOC",
                                    )
                                    age_in = gr.Slider(
                                        minimum=14, maximum=55, step=1, value=26,
                                        label="🎂 Age (years)",
                                    )
                                    with gr.Row():
                                        height_in = gr.Slider(
                                            minimum=130, maximum=230, step=1, value=175,
                                            label="📏 Height (cm)",
                                        )
                                        unknown_height = gr.Checkbox(
                                            value=False, label="Height unknown",
                                        )
                                    with gr.Row():
                                        weight_in = gr.Slider(
                                            minimum=35, maximum=160, step=1, value=72,
                                            label="⚖️ Weight (kg)",
                                        )
                                        unknown_weight = gr.Checkbox(
                                            value=False, label="Weight unknown",
                                        )
                                    predict_btn = gr.Button(
                                        "🔮 Predict medal probability",
                                        variant="primary",
                                        size="lg",
                                    )
                                    gr.Examples(
                                        examples=[
                                            ["Female", "Swimming", "USA", 21, 178, 68, False, False],
                                            ["Male", "Athletics", "KEN", 24, 170, 58, False, False],
                                            ["Female", "Judo", "FRA", 27, 165, 63, False, False],
                                            ["Male", "Basketball", "SRB", 29, 208, 105, False, False],
                                        ],
                                        inputs=[
                                            gender_in, sport_in, noc_in, age_in,
                                            height_in, weight_in, unknown_height, unknown_weight,
                                        ],
                                        label="Try an example profile",
                                    )
                            with gr.Column(scale=1.25):
                                result_html = gr.HTML(
                                    "<div class='result-card'><div class='muted'>Run a prediction to see "
                                    "the probability, confidence score and explanation.</div></div>"
                                )
                                importance_plot = gr.Plot(INIT_IMPORTANCE, label="Feature importance")
                        with gr.Row():
                            with gr.Column(scale=1):
                                feedback_radio = gr.Radio(
                                    choices=["👍 Helpful", "👎 Not helpful"],
                                    value="👍 Helpful",
                                    label="Was this prediction helpful?",
                                )
                                feedback_btn = gr.Button("Send feedback", size="sm")
                                feedback_html = gr.HTML("")
                            with gr.Column(scale=1.4):
                                monitor_html = gr.HTML(INIT_MONITOR)
                        recent_df = gr.Dataframe(
                            value=INIT_RECENT,
                            label="Recent predictions in this session",
                            interactive=False,
                            max_height=300,
                        )

        # ---------------- Event wiring ----------------
        filter_inputs = [noc_filter, sport_filter, medal_filter, timeline_sport, day_start, day_end, medal_only]
        filter_outputs = [
            kpi_html, donut, top10, map_plot, sunburst, grouped_plot,
            athlete_dd, profile_html, age_plot, gender_plot,
            venue_map, venue_table, timeline_plot,
        ]

        for comp in [noc_filter, sport_filter, medal_filter, timeline_sport, day_start, day_end, medal_only]:
            comp.change(
                fn=update_dashboard,
                inputs=filter_inputs,
                outputs=filter_outputs,
            )

        reset_btn.click(
            fn=lambda: ([], [], DEFAULT_MEDALS, INITIAL_TIMELINE_SPORT, 0, 18, True),
            outputs=filter_inputs,
        ).then(
            fn=update_dashboard,
            inputs=filter_inputs,
            outputs=filter_outputs,
        )

        athlete_search.change(
            fn=search_athletes,
            inputs=[noc_filter, sport_filter, athlete_search],
            outputs=[athlete_dd, profile_html],
        )

        athlete_dd.change(
            fn=on_athlete_change,
            inputs=[athlete_dd],
            outputs=[profile_html],
        )

        predict_btn.click(
            fn=predict_medal,
            inputs=[
                gender_in, sport_in, noc_in, age_in,
                height_in, weight_in, unknown_height, unknown_weight,
            ],
            outputs=[result_html, importance_plot, monitor_html, recent_df],
        )

        feedback_btn.click(
            fn=submit_feedback,
            inputs=[feedback_radio],
            outputs=[feedback_html],
        )

        demo.load(
            fn=update_dashboard,
            inputs=filter_inputs,
            outputs=filter_outputs,
        )

    return demo


demo = build_app()


if __name__ == "__main__":
    port = int(os.getenv("PORT", "7860"))
    share = os.getenv("GRADIO_SHARE", "0").lower() in {"1", "true", "yes"}
    demo.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=port,
        share=share,
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="red",
            neutral_hue="slate",
            font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
        ),
        css=CUSTOM_CSS,
        show_error=True,
    )
