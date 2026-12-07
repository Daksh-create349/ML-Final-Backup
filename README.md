# Retain — Mobile App Uninstall Predictor

**Case Study No. 86 · Module V: Supervised Learning (Classification | CO3)**  
**Student:** Daksh Ranjan Srivastava · **Roll No:** `150096725087` · **School of Future Tech, ITM Skills University**

Retain is an end-to-end machine learning classification system and interactive **Streamlit** web application designed for mobile product teams. It predicts the probability that an app user belongs to the uninstalled cohort from behavioural telemetry using a **Scikit-Learn Logistic Regression** pipeline, and enables dynamic alert sensitivity tuning without retraining or altering underlying model probabilities.

---

## Table of Contents

- [1. Problem Statement & Case Study Alignment](#1-problem-statement--case-study-alignment)
- [2. Architecture & Solution Mind Map](#2-architecture--solution-mind-map)
- [3. Live Streamlit Application (`Retain`)](#3-live-streamlit-application-retain)
- [4. Dataset & Exploratory Data Analysis](#4-dataset--exploratory-data-analysis)
- [5. Model Pipeline & Feature Weights](#5-model-pipeline--feature-weights)
- [6. Threshold Sensitivity & Justification (`0.30` / `0.50` / `0.70`)](#6-threshold-sensitivity--justification-030--050--070)
- [7. Independent Test Evaluation](#7-independent-test-evaluation)
- [8. Deliverables & Project Structure](#8-deliverables--project-structure)
- [9. Local Setup & Deployment](#9-local-setup--deployment)
- [10. Scope & Dataset Limitations](#10-scope--dataset-limitations)

---

## 1. Problem Statement & Case Study Alignment

> *"A product team wants to find users who are likely to uninstall the app within 30 days so that it can offer them help. Build a logistic regression model ... and deploy a Streamlit app where the team can also change the alert sensitivity. (With Proper Justification)"* — **Case Study No. 86**

| Case Study Requirement | Implementation in Retain | Status |
| :--- | :--- | :---: |
| **Scikit-Learn Logistic Regression + `predict_proba()`** | Tuned `Pipeline` (`SimpleImputer` → `PolynomialFeatures(degree=1)` → `StandardScaler` → `LogisticRegression(C=0.01, solver="liblinear")`) saved in `models/kaggle_uninstall_model.pkl` | Complete |
| **Threshold Classification Rule** | `label = "At Risk" if probability >= threshold else "Safe"` | Complete |
| **Sensitivity Slider in `st.sidebar`** | `st.sidebar.slider()` (`0.00` to `1.00`, step `0.01`, default `0.50`) + `Reset to Recommended` button | Complete |
| **`st.metric()` & Coloured Alert Status** | `st.metric()` probability readout + custom semicircular SVG gauge + `st.error()` (`At Risk`) / `st.success()` (`Safe`) | Complete |
| **Three-Threshold Comparison Table** | Evaluated `0.30`, `0.50`, and `0.70` on validation set (`n = 200`); `0.50` recommended with F2 & precision/recall justification | Complete |
| **Complete Deliverables** | Notebook (`Data/uninstalled.ipynb`), Streamlit App (`app.py`), Model (`kaggle_uninstall_model.pkl`), Dataset (`userbehaviour.csv`), Report (`DOCX` + `PDF`), Deck (`PPTX`) | Complete |

---

## 2. Architecture & Solution Mind Map

### End-to-End Machine Learning & Deployment Pipeline

![End-to-End ML and Streamlit Deployment Architecture](docs/assets/diagram_pipeline.png)

### Case Study 86 Solution Mind Map

![Case Study 86 Solution Mind Map](docs/assets/diagram_mindmap.png)

---

## 3. Live Streamlit Application (`Retain`)

Retain is structured around three intuitive product-team questions:
1. **What is the user's behaviour?** — Six validated feature inputs plus three dataset-verified presets (`Engaged User` ID `#1054`, `Average User` ID `#1095`, `Disengaged User` ID `#1328`) and a `Reset` button.
2. **How likely is the user to uninstall?** — Exact `predict_proba()` output rendered via `st.metric()` and a semicircular SVG risk gauge with an active threshold marker.
3. **Should the product team intervene?** — Colour-coded `At Risk` or `Safe` verdict plus a 3-panel **Alert Sensitivity** comparison (`30%`, `50%`, `70%`) demonstrating how threshold changes reclassify users without altering their underlying model probability.

### Desktop Dashboard — Safe State (Dataset Median: `23.3%`)

![Retain Desktop Safe View](docs/assets/app_desktop_safe.png)

### Desktop Dashboard — At Risk State (Disengaged User `#1328`: `94.8%`)

![Retain Desktop At Risk View](docs/assets/app_desktop_at_risk.png)

### Mobile Responsive Layout (`390px` Viewport, Zero Horizontal Overflow)

<p align="center">
  <img src="docs/assets/app_mobile.png" alt="Retain Mobile Responsive View" width="320"/>
</p>

---

## 4. Dataset & Exploratory Data Analysis

The model is trained on the non-synthetic **Kaggle App User Segmentation and Uninstall Behavior** dataset (`Data/userbehaviour.csv`), containing **999 unique user records** with zero missing values and zero duplicates.

- **Target Distribution:** `916` Installed (`91.69%`, encoded `0`) vs `83` Uninstalled (`8.31%`, encoded `1`).
- **Stratified Split (`random_state=42`):** `599` Training (`60%`) / `200` Validation (`20%`) / `200` Independent Test (`20%`).

| Model Feature | Original CSV Column | Type | Observed Range | Installed Mean (`0`) | Uninstalled Mean (`1`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `average_screen_time` | `Average Screen Time` | `float64` | `0.0 – 50.0` | `26.39` | `2.28` |
| `average_spent` | `Average Spent on App (INR)` | `float64` | `0.0 – 998.0` | `458.16` | `52.02` |
| `left_review` | `Left Review` | `int64` | `0` or `1` | `0.50` | `0.47` |
| `ratings` | `Ratings` | `int64` | `0 – 10` | `6.87` | `2.54` |
| `password_requests` | `New Password Request` | `int64` | `1 – 15` | `4.51` | `9.66` |
| `last_visited` | `Last Visited Minutes` | `int64` | `201 – 49,715` | `2,741.11` | `31,264.28` |

---

## 5. Model Pipeline & Feature Weights

Hyperparameter optimization was executed strictly on the `599` training records using **5-fold `GridSearchCV`** across polynomial degrees (`1, 2`), regularization strengths (`0.01, 0.1, 1, 10, 100`), solvers (`lbfgs, liblinear`), and class weights (`None, balanced`).

- **Selected Best Parameters:** `poly__degree=1`, `model__C=0.01`, `model__solver="liblinear"`, `model__class_weight=None`
- **Best 5-Fold Cross-Validation Accuracy:** `99.83%`
- **Validation Recall Gain:** Improved from `94.12%` (untuned baseline) to `100.00%` (tuned pipeline)

![Standardized Logistic Regression Feature Weights](docs/assets/chart_feature_weights.png)

**Key Behavioural Drivers (Standardized Log-Odds Coefficients):**
- **Risk-Increasing:** `last_visited` (`+0.5546`) and `password_requests` (`+0.2239`) — prolonged inactivity and repeated password resets strongly signal uninstall likelihood.
- **Retention-Protective:** `average_screen_time` (`-0.1368`), `ratings` (`-0.1192`), `average_spent` (`-0.0810`), and `left_review` (`-0.0366`).

---

## 6. Threshold Sensitivity & Justification (`0.30` / `0.50` / `0.70`)

To convert `predict_proba()` scores into actionable alerts, three thresholds were benchmarked on the held-out **validation split (`n = 200`)**:

| Threshold | Flagged Users | Safe Users | Validation Accuracy | Validation Recall | Validation Precision | F2 Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.30` (High Sensitivity) | `32` | `168` | `92.50%` | `100.00%` | `53.12%` | `0.8500` |
| **`0.50` (Recommended)** | **`18`** | **`182`** | **`99.50%`** | **`100.00%`** | **`94.44%`** | **`0.9884`** |
| `0.70` (Conservative) | `14` | `186` | `98.50%` | `82.35%` | `100.00%` | `0.8537` |

![Validation Threshold Trade-off Chart](docs/assets/chart_threshold_tradeoff.png)

### Why `0.50` Is Recommended
- **Highest Accuracy & F2 Score:** Achieves `99.50%` accuracy and `0.9884` F2 score on validation.
- **Zero Missed Churners:** Preserves `100.00%` recall (catching all 17 uninstalled users in validation) without creating the 14 extra false alerts produced at `0.30` (`53.12%` precision).
- **Avoids Recall Drop:** Unlike `0.70` (which drops recall to `82.35%` and misses 3 churners), `0.50` balances high precision (`94.44%`) with complete churn capture.

---

## 7. Independent Test Evaluation

Evaluated **once** on the untouched **independent test split (`n = 200`: 184 Installed, 16 Uninstalled)** at the `0.50` threshold:

| Metric | Test Result | Benchmark / Detail |
| :--- | :---: | :--- |
| **Test Accuracy** | **`99.50%`** | `+7.50 pp` above `92.00%` majority-class baseline |
| **Test Recall** | **`100.00%`** | `16 / 16` uninstalled users detected (`0` False Negatives) |
| **Test Precision** | **`94.12%`** | `16 / 17` flagged users uninstalled (`1` False Positive) |
| **Test F1 Score** | **`0.9697`** | High harmonic balance of precision & recall |
| **Test ROC-AUC** | **`1.0000`** | Complete rank separation across test probabilities |
| **Confusion Matrix** | **`[[183, 1], [0, 16]]`** | `TN = 183`, `FP = 1`, `FN = 0`, `TP = 16` |

### Notebook ROC Curve & Confusion Matrix Outputs

<p align="center">
  <img src="docs/assets/nb_cells/cell_63.png" alt="Notebook Confusion Matrix Cell" width="48%"/>
  <img src="docs/assets/nb_cells/cell_65.png" alt="Notebook ROC Curve Cell" width="48%"/>
</p>

---

## 8. Deliverables & Project Structure

```text
.
├── .streamlit/
│   └── config.toml                                 # Light-mode Streamlit theme & server config
├── assets/
│   ├── logo.svg                                    # Minimal custom Retain mark
│   └── style.css                                   # Custom SaaS styling & mobile media queries
├── Data/
│   ├── uninstalled.ipynb                           # Training, tuning & threshold notebook (72 code cells)
│   └── userbehaviour.csv                           # Kaggle dataset (999 user records)
├── docs/
│   ├── assets/                                     # Screenshots, diagrams, charts & 72 cell screenshots
│   │   └── nb_cells/                               # Cell-by-cell notebook execution screenshots
│   ├── report/
│   │   ├── Retain_Case_Study_86_Report.docx        # Black-and-white Case Study Report (with color visuals)
│   │   └── Retain_Case_Study_86_Report.pdf         # Print-ready PDF Case Study Report
│   └── presentation/
│       ├── Retain_Case_Study_86_Presentation.pptx  # Visual-first 11-slide presentation deck
│       └── Retain_Case_Study_86_Presentation.pdf   # Print-ready 16:9 PDF presentation deck
├── models/
│   └── kaggle_uninstall_model.pkl                  # Saved Pipeline + recommended threshold (0.50) + features
├── app.py                                          # Retain Streamlit dashboard
├── requirements.txt                                # Streamlit Community Cloud dependencies
├── README.md                                       # Project documentation
└── .gitignore
```

---

## 9. Local Setup & Deployment

### Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

*(If `streamlit` is not directly on `PATH`, run `python3 -m streamlit run app.py`.)*

### Streamlit Community Cloud Compatibility
- All file references use `pathlib.Path(__file__).resolve().parent` (zero machine-specific paths).
- `requirements.txt` pins `scikit-learn==1.6.1` to match the serialized `kaggle_uninstall_model.pkl` pipeline cleanly.
- Model artifact loading uses `@st.cache_resource` for fast multi-user inference.

---

## 10. Scope & Dataset Limitations

- **Schema Difference:** The Kaggle dataset (`userbehaviour.csv`) contains six behavioural variables (`average_screen_time`, `average_spent`, `left_review`, `ratings`, `password_requests`, `last_visited`) rather than the five synthetic variables described in the original Case Study 86 prompt (`sessions_per_week`, `avg_session_length`, `notification_open_rate`, `days_since_install`, `crashes`).
- **Temporal Window:** The Kaggle dataset records point-in-time `Installed` vs `Uninstalled` status without establishing a future 30-day prediction window or when behavioural telemetry was recorded relative to uninstallation. Consequently, model metrics reflect cross-sectional classification rather than prospective 30-day churn prediction.
- **Alert Interpretation:** A `"Safe"` prediction indicates that predicted uninstall probability falls below the chosen alert threshold; it does not guarantee that a user will remain installed.
