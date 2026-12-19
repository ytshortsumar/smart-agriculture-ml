# Smart Agriculture — Crop Recommendation & Yield Prediction System
## Full Documentation, System Design & Google Antigravity Prompts
Prepared for Umar Farooq, COMSATS University Islamabad (Sahiwal Campus), AIC354 Machine Learning.
Source chat: https://chatgpt.com/c/6b262336-f324-83ec-b947-ab767285391a

---

# PART A — DOCUMENTATION AND SYSTEM DESIGN

## 1. Project overview
A web-based ML application with three independent modules:
1. **Crop Recommendation (classification):** top 3 suitable crops from soil/weather inputs.
2. **Crop Yield Prediction (regression):** predicted yield in kg/hectare from historical Pakistan data.
3. **Crop Clustering (unsupervised):** Hierarchical Clustering groups crops by yield/area patterns, shown with a dendrogram.

Problem: farmers/students cannot easily analyse soil nutrients, temperature, humidity, pH and rainfall together to explore crop suitability, and historical production data is hard to understand without analysis and visualisation. This is an educational decision-support tool, not a certified agricultural advisory service.

Target users: farmers, agriculture students, researchers, general users.
Objectives: user-friendly app; implement 9 studied model families; top-3 crop recommendation; yield prediction; crop grouping; model comparison with proper metrics; interactive charts; SQLite prediction history; simple MVC architecture.

## 2. Requirements
Functional: dashboard; soil/weather input with validation; top-3 crops; predictions from all 7 classifiers; classification metrics; crop/year/group/area input; yield prediction from 6 regressors; regression comparison; clustering results + dendrogram; save/display prediction history; dataset information; model evaluation results.
Non-functional: usability, performance, maintainability (small functions, separate files), reliability (validation, error handling), genuine accuracy results, security (parameterised SQL), browser compatibility, readability.

## 3. System design
Three parts: Frontend (View: HTML/CSS/JS/Chart.js) -> Flask Backend (Controller: routes, validation, API responses) -> ML Model Layer + SQLite Database -> JSON response to frontend.

Data flow: User opens website -> selects module -> enters information -> JavaScript validation -> Flask API -> backend validation -> ML prediction service -> load trained model -> generate prediction -> save in SQLite -> return JSON -> display results and charts.

MVC mapping:
- **Model:** `ml/`, `models/`, `database/` — ML algorithms, data processing, database operations.
- **View:** `templates/`, `static/` — HTML pages, CSS, JavaScript.
- **Controller:** `controllers/`, `app.py` — routes, input validation, request handling.
Note: "ML model" (trained algorithm) and "MVC Model" (data/business-logic layer) are different concepts; keep them separate.

## 4. Folder structure
```text
smart-agriculture/
├── app.py  config.py  requirements.txt  README.md  .gitignore
├── data/            crop_recommendation.csv, pak_crops.csv
├── database/        __init__.py, db.py, schema.sql
├── controllers/     page, crop, yield, clustering, history controllers
├── ml/              data_loader, preprocessing, classification, regression,
│                    clustering, evaluation, train_all
├── services/        crop, yield, clustering, history services
├── models/          classification/, regression/, clustering/  (saved .pkl)
├── reports/         classification/regression/clustering metrics JSON
├── templates/       base, dashboard, crop_recommendation, yield_prediction,
│                    crop_clustering, model_comparison, history, dataset_info
├── static/          css/style.css, js/ (main, crop, yield, clustering,
│                    comparison, history), images/
└── tests/           test_data, test_models, test_api, test_database
```
Rules: do not put all code in app.py; each file one responsibility; small functions, clear names, simple comments; no over-engineering.

## 5. Database design (SQLite, prediction history only — CSVs stay in data/)
- `prediction_history`: id, module, input_data (JSON text), prediction_result (JSON text), selected_model, created_at.
- `training_runs`: id, module, model_name, metric_name, metric_value, dataset_name, trained_at.
- `dataset_info`: id, dataset_name, total_rows, total_columns, description.
Use parameterised SQL queries. No foreign keys needed for this student project.

## 6. API design (all JSON: {success, message, data} / {success:false, message, errors})
Pages: GET /, /crop-recommendation, /yield-prediction, /crop-clustering, /model-comparison, /history, /dataset-info.
Crop: POST /api/crop/recommend {N,P,K,temperature,humidity,ph,rainfall} -> top_3 with probabilities + all 7 model_predictions. GET /api/crop/metrics.
Yield: POST /api/yield/predict {crop, crop_group, year, area_harvested_ha} -> predicted_yield_kg_per_ha + all 6 model_predictions. GET /api/yield/metrics, GET /api/yield/options.
Clustering: GET /api/clustering/results, GET /api/clustering/dendrogram.
Comparison: GET /api/models/classification, /api/models/regression, /api/models/clustering.
History: GET /api/history, GET /api/history/<id>, DELETE /api/history/<id>, DELETE /api/history/clear.
Dataset: GET /api/dataset-info.

## 7. ML design — 9 model families, 3 modules
Module 1 Classification (7): KNeighborsClassifier, DecisionTreeClassifier, GaussianNB, LogisticRegression, RandomForestClassifier, BaggingClassifier, AdaBoostClassifier.
Module 2 Regression (6): LinearRegression (multiple features), KNeighborsRegressor, DecisionTreeRegressor, RandomForestRegressor, BaggingRegressor, AdaBoostRegressor.
Module 3 Clustering (1): AgglomerativeClustering (Ward linkage).
PROHIBITED (not studied): Perceptron, SVM, Voting Ensemble, MLP, K-Means, Simple Linear Regression, XGBoost, Gradient Boosting, DBSCAN, CNN, LSTM, deep learning.

### Module 1 details
Dataset crop_recommendation.csv: 2,200 rows, features N,P,K,temperature,humidity,ph,rainfall, target label, 22 crops x 100 rows. 80/20 stratified split (1,760/440), random_state=42. StandardScaler pipelines for KNN, Logistic Regression, GaussianNB; tree models no scaling; scaler fitted only on training data. Top-3 from best classifier predict_proba(); all 7 classifiers show individual predictions. Metrics: Accuracy, Precision, Recall, macro/weighted F1, Confusion Matrix. Best model by cross-validated macro F1 on training data; test set only for final reporting.

### Module 2 details
Dataset pak_crops.csv: 4,202 rows, 79 crops, 1961-2024, target yield_kg_per_ha. Allowed inputs ONLY: crop, crop_group, year, area_harvested_ha.
LEAKAGE RULE: never use production_tonnes (yield = production/area). Also exclude yield_flag, production_flag, area_harvested_flag, fao_item_code.
OneHotEncoder (handle_unknown="ignore") + StandardScaler + ColumnTransformer + Pipeline. Chronological split: earliest ~80% of years train, latest ~20% test, all records of a year in one split. Metrics: MAE, MSE, RMSE, R2. Best model by cross-validated RMSE. Reject unknown crops. National-level data: no Sahiwal/district claims; future years are extrapolation.

### Module 3 details
Group pak_crops by crop: mean harvested area, mean yield, yield std. Standardise, AgglomerativeClustering Ward + Euclidean, start with 3 clusters, dendrogram. Metrics: Silhouette Score, Davies-Bouldin Index. Never use accuracy for clustering. Interpret clusters only after seeing actual results.

### Model storage
Joblib .pkl per model with full preprocessing pipeline, e.g. models/classification/random_forest.pkl. Save metrics JSON in reports/. Never retrain on website requests.

## 8. Frontend design
References: Acreage agriculture dashboard (plain HTML/CSS/JS, MIT) https://mmrahmanbappi.github.io/100-free-admin-dashboards/templates/acreage/ and AdminLTE (MIT) https://github.com/ColorlibHQ/AdminLTE — adapt layout/sidebar/cards/tables style, do not copy code wholesale.
Palette: Deep Green #244A32, Leaf Green #557A50, Earth Brown #B58A58, Warm Beige #E9E2D5, White #FFFFFF. Deep green sidebar, white cards, clean tables, loading/empty/error states.
Avoid AI look: purple/blue gradients, glassmorphism, glowing effects, emoji icons, generic hero text, excessive animation/rounded cards.
Pages: Dashboard (real stats, recent history), Crop Recommendation (7 fields, top-3, probabilities, 7 predictions, metrics), Yield Prediction (dropdowns, year, area, 6 predictions, best model), Crop Clustering (summaries, dendrogram, metrics), Model Comparison (Chart.js, separate sections), Prediction History (table, view/delete), Dataset Information (dimensions, limitations).

## 9. Complete workflow
Before use: place CSVs in data/, install dependencies, train all models (python -m ml.train_all), save models/reports, init SQLite, start Flask. Models are NOT retrained on each request.
Crop flow: form -> JS validation -> POST API -> Flask validation -> 7 classifiers predict -> best model probabilities -> top 3 -> save history -> JSON -> display.
Yield flow: select crop/group, year, area -> validate -> 6 regressors predict -> best model -> save history -> display.
Clustering flow: open page -> backend returns groups + dendrogram -> display.

## 10. Testing plan
Dataset: row counts 2,200/4,202, 0 missing/duplicates, 22/79 crops, year range, leakage excluded.
ML: all models train/predict, top-3 distinct, finite regression outputs, cluster for every crop, dendrogram, metrics saved, no leakage.
API: valid/invalid requests, missing fields, negative values, invalid pH, unknown crop, invalid JSON, missing models.
Frontend: navigation, validation messages, loading states, charts, empty history, delete, responsiveness.
Integration: full end-to-end workflow for all modules + history.

## 11. How to run (Windows)
```bash
mkdir smart-agriculture
cd smart-agriculture
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m ml.train_all
python app.py
```
Open http://127.0.0.1:5000

## 12. Limitations and academic honesty
crop_recommendation.csv: no wheat/sugarcane; do not claim collected from Sahiwal farmers; recommendations are learned patterns, not guaranteed suitability.
pak_crops.csv: national level only, no province/district; future-year prediction is extrapolation; many yield factors not in dataset.
Never describe output as confirmed Sahiwal yield or guaranteed recommendation.

## 13. Viva Q&A (short)
Classification = predict category. Regression = predict number. Clustering = group similar data without labels. KNN = similarity-based. Decision Tree = explainable rules. Naive Bayes = probability-based. Logistic Regression = class probabilities. Multiple Linear Regression = multiple input variables. Random Forest = ensemble of trees. Bagging = bootstrap samples combined. AdaBoost = sequential focus on errors. Hierarchical Clustering = nested groups; dendrogram shows merges. StandardScaler = comparable feature scales. Overfitting = good on train, poor on unseen. Accuracy/F1/RMSE definitions. Data leakage = using unavailable-at-prediction information; production excluded because it calculates yield. SQLite = lightweight history storage. Flask = Python web framework. MVC = Model/View/Controller separation. Chart.js = browser charts. Joblib = save/load models. Three modules because datasets have different purposes/targets.

---

# PART B — MASTER PROMPT FOR GOOGLE ANTIGRAVITY (copy-paste)

```text
You are a senior Python Flask developer and Machine Learning engineer helping a BS Computer Science student build a university ML project. The student must explain every file in the viva.

PROJECT: Smart Agriculture — Crop Recommendation and Yield Prediction System Using Machine Learning.
Build a complete working web app in the opened folder. Inspect existing files first; do not overwrite useful work without checking.

STACK: Frontend HTML5, CSS3, vanilla JavaScript, Chart.js. Backend Python Flask. ML scikit-learn, Pandas, NumPy, Joblib (SciPy only if needed for dendrogram). Database SQLite. Tests pytest + Flask test client.
DO NOT USE: React, Next.js, Vue, Angular, Tailwind build setup, Node backend, MongoDB, unnecessary frameworks.

MODELS — exactly these 9 families: KNN, Decision Tree, Naive Bayes, Logistic Regression, Multiple Linear Regression, Random Forest, Bagging, AdaBoost, Hierarchical Clustering.
PROHIBITED: Perceptron, SVM, Voting Ensemble, MLP, K-Means, Simple Linear Regression, XGBoost, Gradient Boosting, DBSCAN, CNN, LSTM, deep learning. Not even for comparison or fallback.
Module 1 classification (7): KNeighborsClassifier, DecisionTreeClassifier, GaussianNB, LogisticRegression, RandomForestClassifier, BaggingClassifier, AdaBoostClassifier.
Module 2 regression (6): LinearRegression (multiple features), KNeighborsRegressor, DecisionTreeRegressor, RandomForestRegressor, BaggingRegressor, AdaBoostRegressor.
Module 3 clustering (1): AgglomerativeClustering, Ward linkage, dendrogram, Silhouette + Davies-Bouldin.

DATASETS in data/:
1) crop_recommendation.csv — 2200 rows, 8 cols, 0 missing/duplicates, 22 crops x100. Columns N,P,K,temperature,humidity,ph,rainfall,label. Target label. No wheat/sugarcane. Do not claim collected from Sahiwal farmers.
2) pak_crops.csv — 4202 rows, 10 cols, 0 missing/duplicates, 79 crops, 1961-2024, Pakistan national FAOSTAT, no province/district. Columns crop,crop_group,fao_item_code,year,area_harvested_ha,area_harvested_flag,production_tonnes,production_flag,yield_kg_per_ha,yield_flag. Target yield_kg_per_ha. Allowed inputs ONLY crop,crop_group,year,area_harvested_ha.
CRITICAL: NEVER use production_tonnes as input (yield = production/area, leakage). Also exclude yield_flag, production_flag, area_harvested_flag, fao_item_code. Do not merge datasets row by row.

MODULES:
1) Crop Recommendation: 7 soil/weather inputs, 80/20 stratified split random_state=42, scaler pipelines for KNN/Logistic/GaussianNB, metrics Accuracy/Precision/Recall/macro+weighted F1/Confusion Matrix, best model by CV macro F1, top-3 from predict_proba, show all 7 predictions + probabilities. No invented results.
2) Yield Prediction: OneHotEncoder(handle_unknown=ignore)+StandardScaler+ColumnTransformer+Pipeline, chronological split by year (~80% earliest years train, ~20% latest test, same year never split), metrics MAE/MSE/RMSE/R2, best by CV RMSE, reject unknown crops, no Sahiwal-specific claims.
3) Clustering: group by crop (mean area, mean yield, yield std), standardise, Ward+Euclidean, 3 clusters, dendrogram, Silhouette + Davies-Bouldin, no accuracy.

ARCHITECTURE: simple MVC. Folders: data/, database/(db.py,schema.sql), controllers/(page,crop,yield,clustering,history), ml/(data_loader,preprocessing,classification,regression,clustering,evaluation,train_all), services/(crop,yield,clustering,history), models/(classification,regression,clustering), reports/, templates/(base,dashboard,crop_recommendation,yield_prediction,crop_clustering,model_comparison,history,dataset_info), static/(css/style.css, js per page, images), tests/. Plus app.py, config.py, requirements.txt, README.md, .gitignore.
Code rules: small functions, clear names, simple comments, one responsibility per file, no giant files, no over-engineering, proper error handling. Student must understand everything.

DATABASE SQLite tables: prediction_history(id,module,input_data JSON,prediction_result JSON,selected_model,created_at), training_runs(id,module,model_name,metric_name,metric_value,dataset_name,trained_at), dataset_info(id,dataset_name,total_rows,total_columns,description). Parameterised SQL, auto-init, save history for all modules.

APIS (consistent JSON {success,message,data} / {success:false,message,errors}, proper status codes, backend validation):
Pages GET /, /crop-recommendation, /yield-prediction, /crop-clustering, /model-comparison, /history, /dataset-info.
POST /api/crop/recommend, GET /api/crop/metrics. POST /api/yield/predict, GET /api/yield/metrics, GET /api/yield/options. GET /api/clustering/results, GET /api/clustering/dendrogram. GET /api/models/classification|regression|clustering. GET /api/history, GET/DELETE /api/history/<id>, DELETE /api/history/clear. GET /api/dataset-info.

FRONTEND DESIGN: Study Acreage https://mmrahmanbappi.github.io/100-free-admin-dashboards/templates/acreage/ and AdminLTE https://github.com/ColorlibHQ/AdminLTE layout/sidebar/cards/tables/spacing; adapt style in plain HTML/CSS/JS, own colours/content, do not copy code wholesale.
Style: deep green sidebar, leaf green accents, earth brown/beige, white cards, clean tables, professional typography, responsive, loading/empty/error states, Chart.js.
AVOID AI look: purple/blue gradients, glassmorphism, glow, emoji icons, generic hero text, excessive animation/rounded cards.
Pages: Dashboard, Crop Recommendation, Yield Prediction, Crop Clustering, Model Comparison, Prediction History, Dataset Information. fetch() APIs, no page reload for predictions, charts from real backend results only, never hardcode metrics/predictions.

STORAGE: Joblib .pkl per model with full pipeline in models/classification|regression|clustering, metrics JSON in reports/. Do not retrain on requests.

TESTING: pytest for dataset dimensions/columns, leakage, training, prediction, top-3, regression, clustering, endpoints, invalid inputs, SQLite history. Fix real errors, never hide failing tests.

README: overview, problem, objectives, stack, datasets+limitations, model allocation, structure, install, venv, training, run, URL, APIs, testing, evaluation, leakage prevention.

RULES: inspect directory and datasets before coding; never invent data/results/recommendations; no unsupported Sahiwal claims; adapt to installed scikit-learn version without changing model families; clear errors; do not mark complete until tests pass. At end: train all, save artifacts, init SQLite, run tests, start Flask, verify pages/APIs, fix errors, README, summary with limitations.
Start by inspecting the project directory and datasets, then build in an organised manner.
```

Advice: do not run the master prompt in one uncontrolled session. Give it as context, then use the 6 phase prompts below, reviewing after each phase.

---

# PART C — PHASE-WISE PROMPTS FOR ANTIGRAVITY

Before starting, your folder must be:
```text
smart-agriculture/
└── data/
    ├── crop_recommendation.csv
    └── pak_crops.csv
```
Copy both CSVs from the dataset pack into `smart-agriculture/data/` directly (no nested folders).

## Phase 1 — Setup and MVC skeleton
```text
Phase 1 of Smart Agriculture. Follow the master specification.
TASK: project setup and MVC skeleton. Inspect directory; verify data/crop_recommendation.csv and data/pak_crops.csv exist; inspect dimensions/columns. Create full MVC folder structure, app.py, config.py, requirements.txt, .gitignore, README.md, database/db.py + schema.sql (tables prediction_history, training_runs, dataset_info, auto-init SQLite), controller files, service placeholders, all HTML templates, static CSS/JS, initial dashboard layout (deep green/leaf green/brown/beige/white, responsive sidebar, plain HTML/CSS/JS, Acreage/AdminLTE layout inspiration, no React/Tailwind).
Code: short functions, clear names, nothing all in app.py, no complex patterns.
Do NOT train ML models or invent metrics in this phase.
Test: Flask starts, all page routes work, SQLite initialises with tables, templates render, static files load, datasets unchanged.
STOP AND REVIEW: show folder tree, explain each file, run commands, test results, issues. Do not start Phase 2. Wait for my approval.
```
Review: structure, datasets in data/, Flask runs, dashboard opens, navigation, SQLite created, code understandable.

## Phase 2 — Dataset loading and ML training
```text
Phase 1 approved. Phase 2: dataset loading, preprocessing, ML training. Do not change frontend design unnecessarily.
Dataset 1 crop_recommendation.csv 2200x8, features N,P,K,temperature,humidity,ph,rainfall, target label, 22 crops.
Dataset 2 pak_crops.csv 4202x10, 79 crops 1961-2024, target yield_kg_per_ha, allowed inputs crop,crop_group,year,area_harvested_ha. NEVER production_tonnes. Never merge datasets.
Implement ml/data_loader.py, preprocessing.py, classification.py, regression.py, clustering.py, evaluation.py, train_all.py.
Classification exactly: KNN, DecisionTree, GaussianNB, LogisticRegression, RandomForest, Bagging, AdaBoost classifiers. 80/20 stratified random_state=42, scaler pipelines where needed, CV macro F1 best model, test metrics Accuracy/Precision/Recall/macro+weighted F1/Confusion Matrix, all support predict + predict_proba, top-3 unique crops.
Regression exactly: Multiple Linear, KNN, DecisionTree, RandomForest, Bagging, AdaBoost regressors. OneHot+Scaler+ColumnTransformer+Pipeline, chronological year split, CV RMSE best model, MAE/MSE/RMSE/R2.
Clustering: Agglomerative Ward, group by crop mean area/mean yield/yield std, standardise, 3 clusters, dendrogram, Silhouette + Davies-Bouldin.
Save Joblib pipelines in models/classification|regression|clustering, reports JSON in reports/. No hardcoded metrics, no prohibited models, no invented predictions, do not alter original CSVs. Adapt to installed sklearn version without changing model families.
Test every model trains/predicts/reloads, leakage absent, top-3 unique, dendrogram generated.
STOP AND REVIEW: dataset inspection, exact features per module, models, split method, classification table, regression table, clustering metrics, best models, saved files, tests, limitations. Do not start Phase 3. Wait for approval.
```
Review especially the exact regression feature list — leakage risk point.

## Phase 3 — Flask backend APIs
```text
Phase 2 approved. Phase 3: Flask APIs and business logic. Use saved models, never retrain per request.
Implement controllers+services: POST /api/crop/recommend (validate 7 inputs, 7 predictions, top-3 probabilities, save history), GET /api/crop/metrics; POST /api/yield/predict (validate crop/group/year/area, reject unsupported, 6 predictions, best model, kg/ha, save history), GET /api/yield/metrics, GET /api/yield/options; GET /api/clustering/results, GET /api/clustering/dendrogram; GET /api/models/classification|regression|clustering; GET /api/history, GET/DELETE /api/history/<id>, DELETE /api/history/clear; GET /api/dataset-info; all 7 page routes.
Consistent JSON, status codes, backend validation, clear errors, parameterised SQL, exception handling, no hardcoded results.
Test with Flask test client: valid/invalid, history save/retrieve, missing models, invalid JSON, unknown crop, negative inputs.
STOP AND REVIEW: endpoint list, example request+actual response per module, validation rules, history examples, test results, issues. Do not start Phase 4.
```

## Phase 4 — Frontend pages and design
```text
Phase 3 approved. Phase 4: complete frontend. Only HTML/CSS/vanilla JS/Chart.js, no React/Tailwind.
References Acreage and AdminLTE: adapt layout/sidebar/cards/tables/spacing, own style, no wholesale copying.
Deep green sidebar, leaf green, brown/beige, white cards, clean tables, responsive, loading/empty/error states. No gradients/glassmorphism/glow/emoji icons/generic hero/excessive animation.
Build 7 pages: Dashboard (real stats+recent history), Crop Recommendation (7-field form, top-3, probabilities, 7 predictions, metrics), Yield Prediction (dropdowns, year, area, 6 predictions, best model), Clustering (summaries, dendrogram, metrics), Model Comparison (Chart.js separate sections), History (table view/delete), Dataset Info (descriptions+limitations).
fetch() APIs, separate JS per page, validation, loading, errors, empty states, responsive sidebar. No hardcoded metrics/predictions.
STOP AND REVIEW: previews of all 7 pages, CSS structure, navigation + responsiveness testing, completed list, issues. Do not start Phase 5.
```

## Phase 5 — Integration, charts, history
```text
Phase 4 approved. Phase 5: frontend-backend integration for all 7 pages.
Crop form -> POST /api/crop/recommend, top-3, probabilities, 7 predictions, metrics, loading/validation/errors.
Yield: load options from backend, submit, 6 predictions, best model, real metrics.
Clustering: assignments, groups, avg yield/area, dendrogram, metrics.
Comparison: real classification/regression/clustering metrics, separate Chart.js charts with labels/units, destroy/update chart instances properly.
History: load, date/module, view, delete, clear, refresh, empty state. Dashboard real statistics + recent predictions.
No manually entered accuracy/predictions; API data only; sensible precision/units.
Test full workflow: crop recommendation, top-3, yield, clustering, dendrogram, comparison, history, delete.
STOP AND REVIEW: integration tests, API calls per page, charts, history examples, remaining bugs. Do not start Phase 6.
```

## Phase 6 — Final testing, README, documentation
```text
Phase 5 approved. Phase 6: final testing, bug fixing, README, documentation.
Review every Python/HTML/CSS/JS file, structure, requirements, artifacts, SQLite init, routes, endpoints.
ML validation: 7 classifiers, 6 regressors, Hierarchical Clustering exist; prohibited models absent; production_tonnes never a feature; datasets not merged; split separation; preprocessing fitted on train only; genuine metrics; valid top-3.
Backend: all endpoints, invalid/missing input, invalid crops, missing artifacts, SQLite, HTTP responses.
Frontend: 7 pages, sidebar, validation, charts, loading/empty/error states, responsiveness, console errors.
Run all automated tests, fix real errors, never hide/disable failing tests.
README complete: overview, problem, objectives, features, stack, datasets+limitations, 9 models+allocation, architecture, MVC, structure, database, APIs, training, metrics, leakage prevention, installation, venv, dependencies, training, Flask run, URL, testing.
Also create docs/SYSTEM_DESIGN.md, docs/ML_METHODOLOGY.md, docs/API_DOCUMENTATION.md, docs/TESTING_REPORT.md, docs/VIVA_QUESTIONS.md — simple student-friendly.
Final run (Windows): python -m venv venv; venv\Scripts\activate; pip install -r requirements.txt; python -m ml.train_all; python app.py
Show final structure, actual test results, evaluation results, artifact names, limitations. Never invent success.
STOP AND REVIEW: final completion report, remaining issues, how to start, wait for final approval.
```

## Final checklist (0/28)
Phase 1: MVC folders, Flask starts, SQLite, dashboard. Phase 2: 7 classifiers, 6 regressors, clustering, reports, leakage checked. Phase 3: crop/yield/clustering/history APIs, validation. Phase 4: dashboard, crop, yield, clustering, comparison/history pages. Phase 5: forms, charts, history, end-to-end test. Phase 6: tests pass, bugs fixed, README, system docs, viva questions.

## Decisions to preserve
1. Datasets independent, never merged row-by-row.
2. Production never a yield input — main leakage rule.
3. All 9 model families across 3 modules.
4. Chronological split for yield.
5. Simple code you can explain in viva.
6. Never fabricate results.
