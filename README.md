# 🏅 Paris 2024 Olympic Games — Advanced ML Deployment & Rich Analytics

**SEDS 2026 Post-Winter Break Team Project**  
End-to-end machine learning and analytics application built with **Gradio**, **scikit-learn**, **Plotly** and **Weights & Biases (W&B)** on the [Paris 2024 Olympic Summer Games dataset](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games).

| Deliverable | Where |
|---|---|
| Clean project code | `train.py`, `app.py`, `requirements.txt`, `data/`, `models/` |
| W&B project (runs, artifacts, monitoring) | https://forge.coreweave.com/wandb/bouroumanamoundher-esi/OSG |
| Live Gradio app | https://moundher-osg.hf.space — Space repo: https://huggingface.co/spaces/moundher/OSG |
| Video demo script | `DEMO_SCRIPT.md` *(recoverable from git history `git show decc40e:DEMO_SCRIPT.md`)* |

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
**Hyperparameter tuning (3 W&B sweeps, 18 grid-search trials + 1 final run = 19 runs):**

| Sweep | Family | Configurations | Link |
|---|---|---:|---|
| `logreg-hpo-sweep` | Logistic Regression (`C ∈ {0.05, 0.5, 2, 10}`) | 4 runs | https://forge.coreweave.com/wandb/bouroumanamoundher-esi/OSG/sweeps/6x7lw58i |
| `random-forest-hpo-sweep` | Random Forest (`n_estimators ∈ {150, 300}` × `min_samples_leaf ∈ {1, 3, 5}`) | 6 runs | https://forge.coreweave.com/wandb/bouroumanamoundher-esi/OSG/sweeps/bhoak4fi |
| `hist-gbdt-hpo-sweep` | Hist. Gradient Boosting (`learning_rate`, `max_iter`, `max_leaf_nodes`) | 8 runs | https://forge.coreweave.com/wandb/bouroumanamoundher-esi/OSG/sweeps/c3bz3rvq |

**Best configuration per family (all tracked in W&B, selected on held-out ROC-AUC):**

| Model | Best params | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | `C=0.5` | 0.7644 | 0.3837 | 0.6955 | 0.3468 | 0.7324 | 0.4707 |
| **Random Forest (selected)** | **`n_estimators=150, min_samples_leaf=1`** | **0.8657** | **0.7065** | **0.8916** | **0.7796** | **0.5766** | **0.6629** |
| Hist. Gradient Boosting | `lr=0.10, max_iter=250, leaves=31` | 0.8171 | 0.5837 | 0.7625 | 0.4146 | 0.6910 | 0.5182 |

With the tuned F1-maximising decision threshold (≈ 0.38), the selected Random Forest reaches **accuracy 0.883, precision 0.704, recall 0.630, F1 0.665** on the held-out 20 % test split.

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

- **Experiment tracking & hyperparameter sweeps** — `train.py` creates 3 real W&B Sweeps (grid search: 4 Logistic Regression + 6 Random Forest + 8 HistGradientBoosting trials = 18 sweep runs) plus 1 final consolidated run. Each run logs hyperparameters, metrics, ROC curve, feature-importance plot and, for boosting trials, **validation loss curves** (validation log loss and ROC-AUC vs. boosting iteration).
- **Model registry & artifacts** — logs the versioned dataset artifact (`paris2024-olympic-dataset`) and model artifact (`paris2024-medal-predictor`, containing `best_model.joblib`, metadata, metrics and loss curve), and links the best model to the W&B Model Registry when running online.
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
    ├── roc_curves.png, feature_importance.png, confusion_matrix.png, loss_curve.png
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
