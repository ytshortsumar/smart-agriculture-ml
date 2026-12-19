# Smart Agriculture — Crop Recommendation & Yield Prediction System

**Course:** AIC354 Machine Learning  
**Student:** Umar Farooq  
**University:** COMSATS University Islamabad, Sahiwal Campus  

---

## 1. Project Overview
Smart Agriculture is a Flask-based Machine Learning web application designed as an educational decision-support tool for students, researchers, and agriculture enthusiasts. It brings together three independent ML modules in a clean MVC architecture:

1. **Crop Recommendation (Multi-Class Classification):** Recommends the top-3 suitable crops (with probabilities) and shows predictions from 7 classifiers based on soil nutrients (`N`, `P`, `K`), temperature, humidity, pH, and rainfall.
2. **Crop Yield Prediction (Regression):** Predicts national-level crop yield in **kg/hectare** across 6 regressors using `crop`, `crop_group`, `year`, and `area_harvested_ha`.
3. **Crop Clustering (Unsupervised Hierarchical Clustering):** Groups 79 Pakistan crops into 3 clusters using Agglomerative Clustering (Ward linkage, Euclidean distance) and visualises the hierarchy with an interactive SVG dendrogram.

> **Disclaimer:** This is an educational decision-support project, not a certified agricultural advisory service.

---

## 2. The 9 ML Model Families
| # | Model Family | Module 1 (Classification) | Module 2 (Regression) | Module 3 (Clustering) |
|---|---|---|---|---|
| 1 | K-Nearest Neighbors | `KNeighborsClassifier` | `KNeighborsRegressor` | &mdash; |
| 2 | Decision Tree | `DecisionTreeClassifier` | `DecisionTreeRegressor` | &mdash; |
| 3 | Naive Bayes | `GaussianNB` | &mdash; | &mdash; |
| 4 | Logistic Regression | `LogisticRegression` | &mdash; | &mdash; |
| 5 | Multiple Linear Regression | &mdash; | `LinearRegression` | &mdash; |
| 6 | Random Forest | `RandomForestClassifier` | `RandomForestRegressor` | &mdash; |
| 7 | Bagging | `BaggingClassifier` | `BaggingRegressor` | &mdash; |
| 8 | AdaBoost | `AdaBoostClassifier` (tuned depth 3) | `AdaBoostRegressor` (tuned depth 5) | &mdash; |
| 9 | Hierarchical Clustering | &mdash; | &mdash; | `AgglomerativeClustering` (Ward) |

---

## 3. Datasets & Limitations
1. **`data/crop_recommendation.csv`**
   - **Size:** 2,200 rows &times; 8 columns (0 missing, 0 duplicates), 22 crops (100 rows each).
   - **Features:** `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`.
   - **Target:** `label`.
   - **Limitations:** Does not include wheat or sugarcane. Not collected from Sahiwal farmers. Recommendations reflect learned dataset patterns only.

2. **`data/pak_crops.csv`**
   - **Size:** 4,202 rows &times; 10 columns (0 missing, 0 duplicates), 79 crops, 11 crop groups, years `1961–2024` (FAOSTAT Pakistan national data).
   - **Allowed Features (4):** `crop`, `crop_group`, `year`, `area_harvested_ha`.
   - **Target:** `yield_kg_per_ha`.
   - **Data Leakage Prevention:** `production_tonnes` is strictly excluded because yield is calculated directly from production divided by area (`yield = production / area`). `fao_item_code`, `area_harvested_flag`, `production_flag`, and `yield_flag` are also excluded.
   - **Limitations:** National-level data only (no province or district breakdown such as Sahiwal). Predictions beyond 2024 are extrapolations, and tree-based models cannot extend trends beyond training years. Weather, soil, and irrigation factors are not in this dataset.

---

## 4. Architecture & MVC Folder Structure
```text
smart-agriculture/
├── app.py                  # Flask app factory, SQLite init, blueprint registration
├── config.py               # Centralised paths and settings
├── requirements.txt        # Python dependencies
├── PROJECT_SPEC.md         # Master project specification
├── README.md               # Project documentation
├── VIVA_NOTES.md           # Viva preparation notes and Q&A
├── data/                   # Raw CSV datasets (unchanged)
├── database/               # MVC Model (DB): db.py, schema.sql, smart_agriculture.db
├── ml/                     # MVC Model (ML): data_loader, preprocessing, classification,
│                           #   regression, clustering, evaluation, train_all
├── services/               # Business logic, model caching, input validation, history
├── controllers/            # MVC Controller: page, crop, yield, clustering, history routes
├── models/                 # Saved Joblib pipelines (.pkl) for all 3 modules
├── reports/                # Real evaluation metrics JSON files
├── templates/              # MVC View: 7 HTML templates + base.html
├── static/                 # MVC View: css/style.css, js/*.js, js/vendor/chart.umd.min.js
└── tests/                  # Automated pytest suite (test_phase1..6.py)
```

---

## 5. Installation & Usage (Windows)

### Setup
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### Train All Models
```powershell
python -m ml.train_all
```
This trains all 7 classifiers, 6 regressors, and Hierarchical Clustering, saves `.pkl` pipelines in `models/`, saves metrics JSON in `reports/`, and logs runs in SQLite.

### Run the Web App
```powershell
python app.py
```
Open `http://127.0.0.1:5000` in your browser.

### Run Tests
```powershell
python -m pytest -v
```

---

## 6. API Endpoints
| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/`, `/crop-recommendation`, `/yield-prediction`, `/crop-clustering`, `/model-comparison`, `/history`, `/dataset-info` | Render HTML pages |
| `POST` | `/api/crop/recommend` | Validate 7 inputs, return top-3 crops + 7 predictions + range warnings, save history |
| `GET` | `/api/crop/metrics` | Return classification metrics JSON |
| `GET` | `/api/yield/options` | Return sorted crops and crop groups from `pak_crops.csv` |
| `POST` | `/api/yield/predict` | Validate crop/group/year/area, return 6 predictions + warnings, save history |
| `GET` | `/api/yield/metrics` | Return regression metrics JSON |
| `GET` | `/api/clustering/results` | Return 79 crop assignments, 3 cluster summaries, Silhouette, Davies-Bouldin |
| `GET` | `/api/clustering/dendrogram` | Return SciPy dendrogram linkage data (`icoord`, `dcoord`, `ivl`) |
| `GET` | `/api/models/classification`, `/regression`, `/clustering` | Return evaluation reports for Model Comparison charts |
| `GET` | `/api/history`, `/api/history/<id>` | Retrieve prediction history (latest first) or single record |
| `DELETE` | `/api/history/<id>`, `/api/history/clear` | Delete a single record or clear all history |
| `GET` | `/api/dataset-info` | Return computed dataset metadata and limitations |

---

## 7. Real Evaluation Results Summary

### Module 1 — Classification (80/20 Stratified Split, 1,760 Train / 440 Test)
- **Best Model (by 5-fold CV Macro F1):** **Random Forest Classifier** (`CV Macro F1 = 0.965226`, `Test Accuracy = 97.27%`, `Macro F1 = 0.9725`)
- Other models: Gaussian Naive Bayes (`CV F1 = 0.965198`, `Acc = 96.14%`), Bagging (`95.23%`), KNN (`94.55%`), Decision Tree (`94.09%`), AdaBoost tuned depth-3 (`94.09%`), Logistic Regression (`93.18%`).

### Module 2 — Regression (Chronological Split: 1961–2011 Train [3,229 rows] / 2012–2024 Test [973 rows])
- **Best Model (by 5-fold Year-Grouped CV RMSE):** **Random Forest Regressor** (`CV RMSE = 1098.306027`, `Test RMSE = 4312.9409 kg/ha`, `Test MAE = 1794.2294 kg/ha`, `R² = 0.8233`)
- Other models: Decision Tree (`RMSE = 4302.76`, `R² = 0.8241`), Bagging (`RMSE = 4330.79`, `R² = 0.8218`), KNN (`RMSE = 4448.70`, `R² = 0.8120`), AdaBoost tuned depth-5 (`RMSE = 4975.17`, `R² = 0.7649`), Multiple Linear Regression (`RMSE = 5029.14`, `R² = 0.7597`).

### Module 3 — Clustering (Agglomerative Ward, Euclidean, `log1p` + `StandardScaler`, 3 Clusters)
- **Silhouette Score:** `0.5003`
- **Davies-Bouldin Index:** `0.7036`
- **Cluster Sizes:** Cluster 0 = `49` crops (`mean area 39,127.83 ha`, `mean yield 10,390.35 kg/ha`), Cluster 1 = `19` crops (`mean area 886,236.55 ha`, `mean yield 1,107.39 kg/ha`), Cluster 2 = `11` crops (`mean area 3,037.85 ha`, `mean yield 778.94 kg/ha`).

---

## 8. Screenshots
### Dashboard
![Dashboard](screenshots/dashboard.png)

### Crop Recommendation
![Crop Recommendation](screenshots/crop-recommendation.png)

### Yield Prediction
![Yield Prediction](screenshots/yield-prediction.png)

### Crop Clustering
![Crop Clustering](screenshots/crop-clustering.png)

### Model Comparison
![Model Comparison](screenshots/model-comparison.png)

### Prediction History
![Prediction History](screenshots/prediction-history.png)

### Dataset Information
![Dataset Information](screenshots/dataset-information.png)

---

## 9. Future Improvements
- Incorporate regional/district-level soil and weather time-series data for Pakistan.
- Add multi-year weather and irrigation features to improve yield forecasting beyond historical area/year trends.
- Support CSV batch upload for evaluating multiple soil samples at once.
