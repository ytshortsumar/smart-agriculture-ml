# Smart Agriculture — Viva Preparation Notes (AIC354 Machine Learning)

## 1. The 9 Model Families (Simple 2–3 Line Explanations)
1. **K-Nearest Neighbors (KNN):** Predicts by finding the *k* (5) closest training examples using distance. Requires `StandardScaler` so large-scale features (like rainfall) do not dominate smaller ones (like pH).
2. **Decision Tree:** Splits data step-by-step using if/else rules on features to create pure groups. Easy to interpret and does not require feature scaling.
3. **Gaussian Naive Bayes:** Uses Bayes' theorem assuming features follow a normal (Gaussian) distribution and are conditionally independent given the class. Fast and works well on continuous soil/weather measurements.
4. **Logistic Regression:** A linear classification model that estimates class probabilities using a sigmoid/softmax function. Requires `StandardScaler` for stable convergence.
5. **Multiple Linear Regression:** Fits a linear equation using multiple input features (`crop`, `crop_group`, `year`, `area_harvested_ha`) to predict continuous yield (`kg/ha`).
6. **Random Forest:** An ensemble of many Decision Trees trained on random subsets of rows and features, averaging their predictions (regression) or taking a majority vote (classification) to reduce overfitting.
7. **Bagging (Bootstrap Aggregating):** Trains multiple base estimators on bootstrap samples (sampling with replacement) and combines their outputs to lower variance.
8. **AdaBoost (Adaptive Boosting):** Trains weak learners sequentially, increasing weights on misclassified or high-error samples so later trees focus on harder cases.
9. **Hierarchical Clustering (Agglomerative, Ward Linkage):** Bottom-up clustering that starts with each crop as its own cluster and repeatedly merges the two closest clusters that minimise total within-cluster variance (Ward).

---

## 2. Key Design & ML Decisions
- **Why Random Forest won Classification & Regression:** On `crop_recommendation.csv`, Random Forest achieved the highest 5-fold CV Macro F1 (`0.965226` vs `0.965198` for Gaussian Naive Bayes) and `97.27%` test accuracy because non-linear feature interactions between N, P, K, temperature, humidity, pH, and rainfall are well-captured by an ensemble of trees. On `pak_crops.csv`, Random Forest achieved the lowest year-grouped CV RMSE (`1098.306027`) because it captures crop-specific yield levels and area interactions without overfitting as much as a single Decision Tree.
- **Why Chronological Split for Yield Prediction:** Yield data spans `1961–2024`. A random split would leak future years into training, making test accuracy artificially high. Splitting `1961–2011` (train, 3,229 rows) and `2012–2024` (test, 973 rows) simulates real forecasting into unseen future years, and `GroupKFold` by `year` ensures the same year never appears in both train and validation folds.
- **Why `production_tonnes` is Excluded:** By definition, `yield_kg_per_ha = (production_tonnes * 1000) / area_harvested_ha`. Using `production_tonnes` as an input would be severe **data leakage**, since production is not known before harvest and directly computes the target.
- **Why `np.log1p` on All 3 Clustering Features:** Across Pakistan's 79 crops, `mean_area_ha`, `mean_yield_kg_per_ha`, and `yield_std_kg_per_ha` are heavily right-skewed (e.g., Wheat covers millions of hectares while minor nuts/spices cover a few hundred). Applying `np.log1p` compresses extreme scale differences before `StandardScaler`, improving cluster separation (Silhouette `0.5003`, cluster sizes `49 / 19 / 11`).
- **What Silhouette Score & Davies-Bouldin Index Mean:**
  - **Silhouette Score (`0.5003`):** Ranges from `-1` to `+1`; higher values mean crops are well-matched to their own cluster and well-separated from neighbouring clusters.
  - **Davies-Bouldin Index (`0.7036`):** Measures average similarity between each cluster and its most similar cluster; lower values (closer to `0`) indicate tighter, more distinct clusters.
- **Why AdaBoost Needed Tuned Deeper Base Trees:** Default `AdaBoostClassifier` uses depth-1 stumps (`max_depth=1`), which only achieved `0.1341` accuracy across 22 crop classes. Tuning base `DecisionTreeClassifier` depth (`1, 2, 3`) via 5-fold CV on training data selected `max_depth=3, n_estimators=100, learning_rate=1.0` (`CV Macro F1 = 0.926697`, `Test Accuracy = 94.09%`). Similarly, tuning `AdaBoostRegressor` over depths `3, 4, 5` selected `max_depth=5, n_estimators=50, learning_rate=0.5` (`CV RMSE = 2273.269883`, `Test R² = 0.7649`).
- **Limitations:** `crop_recommendation.csv` has no wheat or sugarcane; `pak_crops.csv` is national-level FAOSTAT data (no Sahiwal/district breakdown); tree-based regressors cannot extrapolate trends beyond 2024; predictions are educational estimates only.

---

## 3. 15 Likely Viva Questions & Short Answers
1. **Why did you build 3 separate modules instead of merging the two CSVs?**  
   They have different purposes, schemas, and targets (`label` for soil/weather vs `yield_kg_per_ha` for historical national crop statistics), so merging them row-by-row would be invalid.
2. **What is the difference between MVC "Model" and an "ML model"?**  
   An ML model is a trained algorithm (`.pkl` in `models/`), whereas the MVC Model layer (`ml/`, `database/`, `services/`) handles data, business logic, and persistence.
3. **Why didn't you use SVM, XGBoost, or K-Means?**  
   The project is scoped strictly to the 9 studied model families in AIC354; prohibited models were excluded even for comparison.
4. **How do you prevent data leakage in preprocessing?**  
   `StandardScaler` and `OneHotEncoder` are inside scikit-learn `Pipeline`s and fitted only on training data, never on test data.
5. **Why is `OneHotEncoder(handle_unknown="ignore")` used in regression?**  
   So the pipeline handles categorical encoding cleanly without crashing if an unseen category appears during CV, while the Flask API explicitly rejects unknown crops with HTTP 400.
6. **Why do you save models with Joblib instead of retraining on every request?**  
   Retraining on every HTTP request is slow and inconsistent. Training once via `python -m ml.train_all` and caching loaded `.pkl` pipelines in memory makes predictions instant.
7. **Why is test RMSE (`4312.94`) higher than CV RMSE (`1098.31`) in regression?**  
   CV evaluates within `1961–2011`, whereas the test set (`2012–2024`) requires extrapolating into later years where agricultural yields shifted upward.
8. **Why can't Random Forest extrapolate yield trends after 2024?**  
   Tree-based models predict averages of training leaf values, so for `year > 2024` they cap at historical leaf values rather than projecting a linear slope.
9. **How do you get Top-3 crops in Crop Recommendation?**  
   Using `predict_proba()` from the best classifier (`Random Forest Classifier`), sorting class probabilities descending with a deterministic tie-break, and taking the top 3.
10. **Why did you use `StandardScaler` for KNN, Logistic Regression, and Naive Bayes, but not Decision Trees?**  
    Distance- and gradient-based models are sensitive to feature scales; tree splits are invariant to monotonic scaling.
11. **Why is Accuracy not used for Clustering?**  
    Clustering is unsupervised (no ground-truth labels), so internal metrics like Silhouette Score and Davies-Bouldin Index are used instead.
12. **How is the dendrogram drawn in the browser?**  
    SciPy computes the Ward linkage and `dendrogram(..., no_plot=True)` coordinates (`icoord`, `dcoord`, `ivl`), which are saved in JSON and rendered as an inline SVG in `clustering.js`.
13. **How is SQLite protected against SQL injection?**  
    All database queries in `database/db.py` and `services/history_service.py` use parameterised `?` placeholders.
14. **How do you handle invalid inputs in the Flask API?**  
    Both frontend JS and backend services validate types, ranges, and crop/crop-group pairs, returning HTTP `400` with field-level JSON errors.
15. **Why is Chart.js vendored locally?**  
    Storing `chart.umd.min.js` in `static/js/vendor/` ensures all charts work offline during the viva without internet access.
