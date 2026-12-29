# 🏅 Paris 2024 Olympic Games — Advanced ML Deployment & Rich Analytics

**SEDS 2026 Post-Winter Break Team Project**  
End-to-end machine learning and analytics application built with **Gradio**, **scikit-learn**, **Plotly** and **Weights & Biases (W&B)** on the [Paris 2024 Olympic Summer Games dataset](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games).

| Deliverable | Where |
|---|---|
| Clean project code | `train.py`, `app.py`, `requirements.txt`, `data/`, `models/` |
| W&B project (runs, artifacts, monitoring) | `https://wandb.ai/<your-entity>/seds-paris2024-medal-predictor` *(run `python train.py` online to populate)* |
| Live Gradio app | Deploy on Hugging Face Spaces or run locally (`python app.py`) — see deployment section below |
| Video demo script | [`DEMO_SCRIPT.md`](DEMO_SCRIPT.md) |

---

## ✨ What the application does

### 1. Analytical & exploration dashboard (Gradio)

- **Global filters sidebar** — multiselect Country (NOC), multiselect Sport/discipline, medal-type checkboxes. Every analytical tab updates live; a reset button restores all filters.
- **Tab 1 — Overview & KPIs**
  - Interactive KPI cards: Total Athletes, Countries, Sports, Medals, Events.
  - Medal distribution donut chart (Gold / Silver / Bronze).
  - Interactive Top 10 medal standings stacked bar chart.
- **Tab 2 — Global & Continental Analysis**
  - Plotly **choropleth world map** of medals by country.
  - Interactive **sunburst hierarchy**: Continent → Country → Sport → Medal count.
  - Side-by-side grouped bar charts comparing continents and top countries by medal type.
- **Tab 3 — Athlete Performance & Profiles**
  - Dynamic athlete search (all 11,113 athletes; filter by name, NOC or sport).
  - Rich **Athlete Profile Card**: generated avatar image, full name, flag/NOC, height, weight, BMI, coach, disciplines, events, birth details, Paris 2024 medals.
  - Age distribution **violin + box plots** by gender and interactive gender distribution donut.
- **Tab 4 — Competition Arena & Schedule**
  - Interactive **Gantt timeline** of sessions (discipline selector, day-range sliders, medal-events-only toggle).
  - Interactive Paris **venue map** (`Scattermap` + OpenStreetMap, no API key required) with session/event counts.
  - Searchable venue details table.

### 2. Machine Learning tab — AI Medal Predictor

**Problem:** predict whether an athlete wins at least one medal at Paris 2024 (binary classification, 18.5 % positive class).

**Features:** age at Games, height, weight, BMI (with missing-value indicators), gender, sport and NOC.
**Models compared (all tracked in W&B):**

| Model | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7643 | 0.3821 | 0.6883 | 0.3401 | 0.7299 | 0.4640 |
| **Random Forest (selected)** | **0.8593** | **0.6705** | **0.8187** | **0.5067** | **0.7372** | **0.6006** |
| Hist. Gradient Boosting | 0.8127 | 0.5577 | 0.7629 | 0.4169 | 0.7080 | 0.5248 |

With the tuned decision threshold (≈ 0.57), the selected Random Forest reaches **accuracy 0.861, precision 0.624, recall 0.618, F1 0.621** on the held-out 20 % test split.

**Inference UI:**
- Inputs: gender, sport, NOC, age, height, weight (+ “unknown” checkboxes for missing measurements).
- Outputs:
  - Medal probability bar + decision threshold marker.
  - Verdict (“Predicted medalist” / “Unlikely to medal”) and **confidence score**.
  - **Local explanation**: each factor’s probability shift versus the dataset baseline (local sensitivity).
  - Contextual insights from Paris 2024 (sport medal rate, NOC medal haul, medallist averages).
  - Global feature-importance chart.
  - Example profiles to try instantly.

### 3. MLOps, monitoring & tracking (W&B)

- **Experiment tracking** — `train.py` creates one W&B run per candidate model with hyperparameters, metrics, ROC curve and feature-importance plots.
- **Model registry & artifacts** — logs the versioned dataset artifact (`paris2024-olympic-dataset`) and model artifact (`paris2024-medal-predictor`, containing `best_model.joblib`, metadata and metrics), and links the best model to the W&B Model Registry when running online.
- **Live inference monitoring** — the Gradio app opens a W&B inference run and streams per-query metrics: latency, predicted probability, predicted class, confidence, input features, rolling drift metrics (age drift, positive rate, mean probability), recent-predictions table and user feedback.
- **Graceful fallback** — if no `WANDB_API_KEY` is configured, W&B runs in **offline** mode from the app (or can be disabled with `WANDB_MODE=disabled`), so the app never crashes without credentials.

---

## 📁 Repository structure

```
sedsproject/
├── app.py                      # Gradio analytics dashboard + ML inference UI + W&B monitoring
├── train.py                    # Data prep, model comparison, W&B tracking, artifact + registry logging
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── DEMO_SCRIPT.md              # Timed voiceover script for the project video
├── SEDS_2026_Team_Project.ipynb # Original project brief
├── data/                       # Kaggle Paris 2024 dataset + enriched noc_meta.csv
│   ├── athletes.csv, medallists.csv, medals.csv, medals_total.csv, nocs.csv
│   ├── schedules.csv, venues.csv, teams.csv, events.csv, coaches.csv, ...
│   └── noc_meta.csv            # NOC → ISO-3 code + continent mapping (generated to enrich charts)
└── models/                     # Produced by `python train.py` (already included)
    ├── best_model.joblib       # Trained sklearn Pipeline (preprocessor + classifier)
    ├── model_metadata.json     # Metrics, features, options, feature importance, baseline stats
    ├── metrics.json            # Compact metrics summary
    ├── roc_curves.png, feature_importance.png, confusion_matrix.png
```

---

## 🚀 Quickstart

### 1. Install dependencies

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Dataset

The dataset is already in `data/`. To re-download or refresh it from Kaggle:

```bash
# Requires ~/.kaggle/kaggle.json (Kaggle API token)
kaggle datasets download -d piterfm/paris-2024-olympic-summer-games -p data --unzip
```

### 3. Configure `.env` (secrets & settings)

Copy `.env.example` to `.env` and fill in your values. `.env` is already git-ignored and both `train.py` and `app.py` load it automatically.

```bash
cp .env.example .env
# then edit .env:
# WANDB_API_KEY=...
# WANDB_ENTITY=your-entity
# WANDB_PROJECT=seds-paris2024-medal-predictor
# WANDB_MODE=auto        # auto -> online when key is set, else offline
# HF_TOKEN=...           # optional, for HF Spaces deployment
# GITHUB_TOKEN=...       # optional, for pushing the repo
```

### 4. Train & track models

```bash
# Uses .env automatically (online W&B if WANDB_API_KEY is set, else offline)
python train.py

# Force offline / disable W&B if needed:
python train.py --wandb-mode offline
python train.py --wandb-mode disabled
```

Training takes about 10 seconds on a laptop CPU and rewrites everything in `models/`.

Optional **hyperparameter sweep** in the W&B UI: create a sweep in project `seds-paris2024-medal-predictor` using the `random_forest` parameters logged in `config` (`n_estimators`, `min_samples_leaf`, `max_features`) and run `wandb agent <sweep-id>` after wiring the sweep into `train.py` if required by your report.

### 5. Launch the Gradio app

```bash
python app.py
# open http://127.0.0.1:7860
```

Environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `7860` | Server port |
| `GRADIO_SHARE` | `0` | Set to `1` for a temporary public `gradio.live` link |
| `WANDB_API_KEY` | — | Enables online inference logging when set (read from `.env` or shell) |
| `WANDB_ENTITY` | — | W&B entity/team |
| `WANDB_PROJECT` | `seds-paris2024-medal-predictor` | W&B project name |
| `WANDB_MODE` | `auto` | `online` if key set, else `offline` for the app; use `disabled` to turn logging off |

---

## ☁️ Deploy on Hugging Face Spaces

1. Create a new **Gradio** Space (Python 3.10+).
2. Upload the project files: `app.py`, `train.py`, `requirements.txt`, `data/`, `models/`.
3. In the Space **Settings → Variables and secrets**, add `WANDB_API_KEY` (secret) and `WANDB_ENTITY` / `WANDB_PROJECT` (variables) to enable online monitoring.
4. Add this YAML header to the top of the Space’s `README.md` if Spaces does not auto-detect the config:

```yaml
---
title: Paris 2024 Olympics Analytics & ML
emoji: 🏅
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
---
```

5. The app starts automatically on port 7860. Copy the public Space URL into the table at the top of this README.

---

## 🧪 Reproducibility notes

- Fixed random seed `42` for train/test split and all models.
- Stratified 80/20 train/test split.
- Missing height/weight values encoded as `0` in the raw data are converted to `NaN` and imputed inside the sklearn pipeline (median + missing-indicator features).
- `noc_meta.csv` is derived from the dataset NOC names and enriches charts with ISO-3 codes and continents (`AIN` and `EOR` handled manually).
- Venue coordinates are approximate city/venue locations for mapping; they are not used by the ML model.

## ⚠️ Limitations & responsible use

- The model predicts **association, not causation** — country and sport are strong predictors partly because of historical investment and participation patterns.
- Height and weight are missing for many athletes in the source dataset; predictions with “unknown” checked rely on imputation and other features.
- Performance is evaluated on Paris 2024 data only; it should not be used to make real selection or funding decisions.
- Athlete avatars are generated initials-based illustrations because the Kaggle dataset does not include athlete photos.

---

## 👥 Team contributions template

| Member | ML / MLOps contribution | Deployment / analytics contribution |
|---|---|---|
| _Member 1_ | Data prep, feature engineering, model experiments | Gradio layout, filters, KPI/donut/top-10 tabs |
| _Member 2_ | Random Forest / boosting tuning, threshold analysis | World map, sunburst hierarchy, grouped comparisons |
| _Member 3_ | W&B tracking, artifacts, model registry, sweeps | Athlete search/profile cards, age/gender charts |
| _Member 4_ | Inference logging, drift monitoring, user feedback | Gantt schedule, venue map, final deployment & demo video |

---

## 📚 Dataset citation

piterfm (2024). *Paris 2024 Olympic Summer Games* [Dataset]. Kaggle.  
License: CC-BY-NC-SA-4.0 — https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games
