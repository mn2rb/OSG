# 🎥 Project Video Demo — Timed Voiceover Script (~6–7 minutes)

> Record your screen with a microphone while running `python app.py` locally and showing the W&B project dashboard in a second browser tab.

---

## 0:00 — 0:30 · Opening

**Say:**  
“Hi everyone, this is our SEDS 2026 team project on the Paris 2024 Olympic Games. We built an end-to-end machine learning solution with two parts: a Gradio analytics dashboard with four descriptive tabs, and an explainable AI Medal Predictor. Every experiment, model artifact and live inference query is tracked with Weights & Biases.”

**Show:** The app home page, hero header and the global filter sidebar.

---

## 0:30 — 1:45 · Tab 1: Overview & KPIs

**Do:** Show the five KPI cards, the medal donut and the Top 10 standings.

**Say:**  
“The global sidebar filters by NOC, sport and medal type. Right now we see all 11,113 athletes, 206 countries, 45 sports and 1,044 medals across 329 events. Let me select France and Swimming to show the live updating.”

**Do:** Select `FRA` and `Swimming`, wait for charts to update, then reset filters.

**Say:**  
“All KPI cards, the medal distribution donut and the Top 10 bar chart recompute instantly from the filtered medal table.”

---

## 1:45 — 3:00 · Tab 2: Global & Continental Analysis

**Do:** Open Tab 2, hover over the world choropleth, then click a slice in the sunburst (e.g. Europe → France → Swimming).

**Say:**  
“Here is the interactive choropleth map of medals by country. Next to it, the sunburst gives the full medal hierarchy: continent, then country, then sport. Clicking a slice drills down and shows exact medal counts. Below, the side-by-side grouped bar charts compare continents and the top ten countries by medal type.”

---

## 3:00 — 4:00 · Tab 3: Athlete Profiles & Distributions

**Do:** Open Tab 3, type `Marchand` in the search box, select Léon Marchand, point at the profile card and the violin/gender charts.

**Say:**  
“The athlete tab lets users search across all 11,113 athletes by name, country or sport. Each athlete gets a profile card with country, height, weight, BMI, coach, disciplines, events and their Paris 2024 medals. On the right, violin and box plots show the age distribution by gender, alongside an interactive gender split.”

---

## 4:00 — 4:55 · Tab 4: Arena & Schedule

**Do:** Open Tab 4, pick a discipline (e.g. Athletics), adjust the day-range slider, toggle ‘Medal events only’, hover the Gantt bars and venue map markers, scroll the venue table.

**Say:**  
“The competition arena tab turns the schedule into an interactive Gantt timeline: you can filter by discipline, narrow the date window between 24 July and 11 August, and keep only medal events. The venue map plots every competition venue with session and event counts, and the table underneath gives searchable details.”

---

## 4:55 — 5:55 · Tab 5: AI Medal Predictor

**Do:** Open the AI tab, click an example profile or set: Female, Swimming, USA, age 21, 178 cm, 68 kg. Click **Predict**.

**Say:**  
“Now the machine learning part. We trained three classifiers to predict whether an athlete wins at least one medal. The Random Forest was selected with a test ROC-AUC of 0.859 and 86 percent accuracy at the tuned threshold. For this profile, the model predicts a 72.5 percent probability of winning a medal. It also gives a confidence score, a local explanation showing which input factors push the probability up or down compared to the dataset baseline, plus contextual statistics from Paris 2024 and global feature importance. Notice that country and sport are the strongest global drivers.”

**Do:** Tick “Height unknown” and predict again, then click examples, submit feedback, show the monitoring panel and recent predictions table.

**Say:**  
“The monitoring panel tracks live query count, average latency, mean predicted probability, positive rate and feature drift; the recent predictions table updates in real time. Feedback buttons are logged too.”

---

## 5:55 — 6:40 · Weights & Biases dashboard

**Do:** Switch to the W&B browser tab. Show runs table, metrics/ROC curves, artifacts, registry and the live inference run charts.

**Say:**  
“In Weights & Biases, every candidate model appears as a separate run with its hyperparameters, metrics and plots. The final run logs the comparison table, the versioned dataset artifact and the model artifact, and links the best model to the Model Registry. The Gradio app streams live inference metrics — latency, prediction distribution, age drift and feedback — to a separate inference run, so we can monitor the deployed application in real time.”

---

## 6:40 — 7:00 · Closing

**Say:**  
“The project is fully reproducible: `pip install -r requirements.txt`, `python train.py` to retrain and log to W&B, and `python app.py` to launch the Gradio app, which can be deployed directly to Hugging Face Spaces. Thank you!”

**Show:** Repository structure in the editor / GitHub.
