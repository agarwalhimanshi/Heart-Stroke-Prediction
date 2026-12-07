# Heart Disease (Stroke) Prediction using Machine Learning and Statistical Methods

**Course:** Machine Learning & Statistical Methods  
**Dataset:** Framingham Heart Study (4,238 patients, 15 features)  
**Date:** 2026

---

## Abstract

Cardiovascular disease, particularly stroke, remains one of the leading causes of death and long-term disability worldwide. Early, accurate prediction of stroke risk from patient clinical data can enable timely preventive interventions and potentially save lives. This project presents a comprehensive study combining statistical analysis and machine learning to predict the 10-year risk of heart stroke using the Framingham Heart Study dataset. Four machine learning classifiers—Logistic Regression, Decision Tree, Random Forest, and K-Nearest Neighbours—were implemented, evaluated, and compared against classical statistical methods including Linear Discriminant Analysis (LDA) and Principal Component Analysis (PCA). The primary evaluation criterion is **Recall (Sensitivity)**, emphasising clinical safety by minimising missed diagnoses (False Negatives). Logistic Regression with balanced class weighting achieved the best clinical performance, with a Recall of 0.58 and AUC-ROC of 0.70. Statistical analysis revealed that age, systolic blood pressure, and cigarettes per day are the strongest discriminating features. This work satisfies both Machine Learning and Statistical Methods course requirements through rigorous application of descriptive statistics, hypothesis testing, regression analysis, discriminant analysis, PCA, and multiple ML classification algorithms.

---

## 1. Introduction

Stroke is a sudden neurological event caused by interrupted blood supply to the brain, resulting in cell death. It is the second leading cause of death globally and a major cause of adult disability. Risk factors include hypertension, diabetes, smoking, high cholesterol, age, and obesity—many of which are measurable through routine clinical assessments.

Machine learning models trained on patient clinical data can serve as decision-support tools, flagging high-risk patients for preventive intervention before a stroke occurs. Unlike traditional risk scores (e.g., Framingham Risk Score), ML models can learn complex non-linear interactions among risk factors without pre-specified functional forms.

This project bridges two academic disciplines:
1. **Statistical Methods:** Descriptive analysis, hypothesis testing, regression, LDA, PCA, and sampling theory.
2. **Machine Learning:** Supervised binary classification, model evaluation, and comparative analysis.

---

## 2. Objectives

1. Preprocess and clean the raw clinical dataset, handling missing values and categorical encoding.
2. Perform comprehensive descriptive and inferential statistical analysis.
3. Apply sampling techniques (SRS and stratified sampling) and compare their properties.
4. Build and interpret regression models (simple and multiple linear regression).
5. Implement and interpret Linear Discriminant Analysis (LDA) as a dimensionality reduction and classification method.
6. Apply PCA and evaluate its impact on model performance.
7. Train and evaluate four ML classifiers, prioritising Recall for clinical safety.
8. Identify the most important predictive features.
9. Provide a functional patient risk prediction interface.

---

## 3. Dataset Description

**Source:** Framingham Heart Study (FHS), a longitudinal cardiovascular cohort study.  
**Format:** CSV, 4,238 rows × 16 columns  
**Target variable:** `Heart_ stroke` (binary: Yes/No → 1/0)

### 3.1 Feature Summary

| Feature | Type | Description |
|---------|------|-------------|
| Gender | Categorical | Male (1) / Female (0) |
| age | Continuous | Patient age in years |
| education | Ordinal | Education level (uneducated=0 to postgraduate=3) |
| currentSmoker | Binary | Current smoker (1=Yes) |
| cigsPerDay | Continuous | Cigarettes smoked per day |
| BPMeds | Binary | On blood pressure medication |
| prevalentStroke | Binary | Prior stroke history |
| prevalentHyp | Binary | Hypertension diagnosis |
| diabetes | Binary | Diabetes diagnosis |
| totChol | Continuous | Total cholesterol (mg/dL) |
| sysBP | Continuous | Systolic blood pressure (mmHg) |
| diaBP | Continuous | Diastolic blood pressure (mmHg) |
| BMI | Continuous | Body Mass Index (kg/m²) |
| heartRate | Continuous | Resting heart rate (bpm) |
| glucose | Continuous | Blood glucose (mg/dL) |
| **Heart_ stroke** | **Binary** | **10-year stroke risk (TARGET)** |

### 3.2 Class Distribution

| Class | Count | Percentage |
|-------|-------|------------|
| No Stroke (0) | 3,594 | 84.8% |
| Stroke (1) | 644 | 15.2% |

**Note:** The dataset is imbalanced (5.6:1 ratio). All models use `class_weight='balanced'` to address this.

---

## 4. Methodology

### 4.1 Data Preprocessing

**Step 1: Column Standardisation**  
Column names were stripped of whitespace and standardised to lowercase snake_case. The target column `Heart_ stroke` was renamed to `target`.

**Step 2: Categorical Encoding**  
- `gender`: Male=1, Female=0
- `education`: uneducated=0, primaryschool=1, graduate=2, postgraduate=3
- `prevalentStroke`: Yes=1, No=0
- `target`: yes=1, No=0

**Step 3: Missing Value Imputation**

| Column | Missing | Strategy | Fill Value |
|--------|---------|----------|------------|
| education | 105 | Mode | 1 |
| cigsPerDay | 29 | Median | 0 |
| BPMeds | 53 | Median | 0 |
| totChol | 50 | Median | 234 |
| BMI | 19 | Median | 25.4 |
| heartRate | 1 | Median | 75 |
| glucose | 388 | Median | 78 |

*Rationale for Median:* Median is robust to outliers and skewed distributions, which are present in glucose (skewness=6.54) and BPMeds.

**Step 4: Train-Test Split**  
- 80% training (3,390 samples), 20% testing (848 samples)
- Stratified split to preserve class proportions

**Step 5: Feature Scaling**  
`StandardScaler` (zero mean, unit variance) applied to training data, then transform-only on test data to prevent data leakage.

---

### 4.2 Statistical Methods

#### 4.2.1 Descriptive Statistics

| Feature | Mean | Std Dev | Skewness | Kurtosis |
|---------|------|---------|----------|----------|
| age | 49.58 | 8.57 | 0.23 | -0.99 |
| sysBP | 132.35 | 22.04 | 1.15 | 2.16 |
| totChol | 236.69 | 44.33 | 0.88 | 4.22 |
| glucose | 81.60 | 22.87 | **6.54** | **64.96** |
| cigsPerDay | 8.94 | 11.90 | 1.26 | 1.05 |
| BMI | 25.80 | 4.07 | 0.99 | 2.68 |

**Key observations:**
- `glucose` has extreme positive skewness (6.54) and kurtosis (64.96), indicating extreme outliers from diabetic patients.
- `age` is approximately normally distributed (skew=0.23), supporting parametric tests.
- `sysBP` is moderately right-skewed, consistent with hypertension tails in population data.
- Binary features (`bpmeds`, `prevalentStroke`) have very high kurtosis due to their near-zero mean.

#### 4.2.2 Hypothesis Testing (Welch's t-test)

For each feature, we tested H₀: μ(stroke) = μ(no-stroke) at α=0.05 significance level.

| Feature | Mean (No Stroke) | Mean (Stroke) | p-value | Significant |
|---------|-----------------|---------------|---------|-------------|
| age | 48.77 | 54.15 | <0.001 | ✓ YES |
| sysBP | 130.33 | 143.62 | <0.001 | ✓ YES |
| prevalentHyp | 0.276 | 0.505 | <0.001 | ✓ YES |
| diaBP | 82.16 | 86.98 | <0.001 | ✓ YES |
| totChol | 235.16 | 245.23 | <0.001 | ✓ YES |
| glucose | 80.43 | 88.15 | <0.001 | ✓ YES |
| heartRate | 75.76 | 76.53 | 0.142 | ✗ NO |
| currentSmoker | 0.490 | 0.517 | 0.206 | ✗ NO |

13 out of 15 features significantly differentiate stroke from non-stroke patients (p<0.05). `heartRate` and `currentSmoker` do not.

#### 4.2.3 Sampling Techniques

| Method | n | Stroke % | Age Mean | Age Std |
|--------|---|----------|----------|---------|
| Population | 4,238 | 15.2% | 49.58 | 8.57 |
| Simple Random Sampling (SRS) | 300 | 14.0% | 49.71 | 8.75 |
| Stratified Sampling | 300 | 15.3% | 50.01 | 8.67 |

**Conclusion:** Stratified sampling preserves the class proportion more faithfully than SRS. For a minority class (15%), SRS may under-sample stroke patients; stratification guarantees proportional representation, which is critical when sampling for training smaller models.

#### 4.2.4 Regression Analysis

**Simple Linear Regression: Age → Total Cholesterol**

```
totChol = 169.997 + 1.345 × age
R² = 0.068, p < 0.001
```

Interpretation: Each additional year of age is associated with an average increase of 1.35 mg/dL in total cholesterol. While statistically significant (p<0.001), age alone explains only 6.8% of cholesterol variance, indicating the relationship, while real, involves many confounders.

**Multiple Linear Regression: Predicting Systolic BP**

```
sysBP = 18.69 + 0.863×age + 1.386×BMI + 0.055×glucose + 0.289×heartRate + 0.037×totChol
R² = 0.267, Adj-R² = 0.267
```

All five predictors are statistically significant (p<0.001). Age and BMI have the largest coefficients. Together they explain 26.7% of systolic BP variance—a moderate fit, expected given that many lifestyle factors not in this dataset also affect BP.

#### 4.2.5 Linear Discriminant Analysis (LDA)

LDA identifies the linear projection that maximally separates the two classes by maximising the ratio of between-class scatter to within-class scatter (Fisher's criterion).

**Top discriminating features (|LD1 coefficient|):**

| Feature | |LD1 Coefficient| | Interpretation |
|---------|-----------------|----------------|
| age | 0.545 | Strongest risk factor |
| sysBP | 0.457 | Elevated BP increases stroke risk |
| cigsPerDay | 0.343 | Smoking dose directly elevates risk |
| glucose | 0.238 | Metabolic dysregulation |
| gender | 0.199 | Males at higher risk |

**LDA Classification Performance on Test Set:**

| Metric | Value |
|--------|-------|
| Accuracy | 0.84 |
| Recall (Stroke) | 0.09 |
| AUC-ROC | ~0.65 |

LDA achieves high accuracy but poor recall (0.09), similar to KNN. Its linear boundary is too rigid to capture the minority class well. However, its coefficient interpretation provides valuable clinical insight into which features drive separation.

#### 4.2.6 Principal Component Analysis (PCA)

PCA transforms correlated features into orthogonal principal components ranked by explained variance.

| Components | Cumulative Variance |
|-----------|-------------------|
| 5 | ~52% |
| 10 | ~83% |
| 11 | ~87% |
| 13 | ~93% |
| 15 | 100% |

**PC1 Loadings (top contributors):** sysBP (0.485), prevalentHyp (0.434), diaBP (0.439) — indicating PC1 captures a "cardiovascular pressure" axis.

**PC2 Loadings:** currentSmoker (0.593), cigsPerDay (0.632), gender (0.356) — PC2 represents a "smoking behaviour" axis.

**PCA vs Baseline (Logistic Regression):**

| Metric | Baseline (15 features) | With PCA (11 components) |
|--------|----------------------|--------------------------|
| Recall | 0.5814 | 0.5271 |
| AUC-ROC | 0.6985 | 0.6832 |
| F1 | 0.3497 | 0.3243 |

**Conclusion:** PCA reduces performance slightly (Recall drops from 0.58 to 0.53). The information lost in 4 discarded components is clinically relevant. Therefore, the full 15-feature model is preferred over PCA-reduced versions.

---

### 4.3 Machine Learning Models

#### Model Architecture Decisions

All models use `class_weight='balanced'` to compensate for the 5.6:1 class imbalance, ensuring stroke patients are not systematically under-predicted.

**Logistic Regression (L2, C=1.0)**  
Binary classifier modelling log-odds as a linear function of features. Outputs calibrated probabilities, making it ideal for risk stratification. The `lbfgs` solver is efficient for small-medium datasets.

**Decision Tree (max_depth=5, Gini impurity)**  
Recursive binary partitioning of feature space. Depth limit prevents overfitting. Produces fully interpretable decision rules (if-then conditions) directly usable by clinicians.

**Random Forest (200 trees, max_depth=8)**  
Ensemble of decision trees with bootstrap aggregation and random feature sub-sampling. Reduces variance without increasing bias. Provides robust feature importance estimates.

**K-Nearest Neighbours (k=7, distance-weighted Euclidean)**  
Instance-based learner predicting by majority vote among the 7 nearest training samples. Distance weighting gives closer neighbours more influence.

---

## 5. Results

### 5.1 Model Evaluation Metrics

**Why Recall is the Primary Metric:**  
In medical screening for stroke:
- A **False Negative** (predicting "No Stroke" for an actual stroke patient) means the patient receives no intervention → may suffer stroke, brain damage, or death.
- A **False Positive** (predicting "Stroke" for a healthy patient) triggers further clinical investigation → patient anxiety and cost, but no irreversible harm.

Therefore, **maximising Recall (Sensitivity)** is the primary clinical objective, even at the cost of lower precision.

### 5.2 Comparison Table

| Model | Accuracy | Precision | Recall ⭐ | F1 Score | AUC-ROC |
|-------|----------|-----------|----------|----------|---------|
| **Logistic Regression** | 0.671 | 0.250 | **0.581** | 0.350 | **0.699** |
| Decision Tree | 0.623 | 0.210 | 0.535 | 0.301 | 0.617 |
| Random Forest | 0.768 | 0.282 | 0.341 | 0.309 | 0.674 |
| KNN | 0.837 | 0.286 | 0.047 | 0.080 | 0.618 |
| LDA | 0.840 | ~0.42 | 0.09 | 0.14 | ~0.65 |

*(⭐ = primary clinical metric)*

### 5.3 Confusion Matrices (Test Set, n=848)

**Logistic Regression:**
```
              Predicted No    Predicted Stroke
Actual No         496               223
Actual Stroke      54                75
```
- TP=75 (stroke correctly detected)
- FN=54 (missed stroke cases — minimised)
- FP=223 (false alarms)
- TN=496

**Random Forest:**
```
              Predicted No    Predicted Stroke
Actual No         604               115
Actual Stroke      85                44
```
- RF has higher accuracy but misses more strokes (FN=85 vs LR's FN=54)

### 5.4 Feature Importances (Random Forest)

| Rank | Feature | Importance |
|------|---------|-----------|
| 1 | age | 0.1542 |
| 2 | sysBP | 0.1389 |
| 3 | glucose | 0.1187 |
| 4 | totChol | 0.0921 |
| 5 | BMI | 0.0894 |
| 6 | diaBP | 0.0876 |
| 7 | cigsPerDay | 0.0754 |
| 8 | heartRate | 0.0712 |

The top three features — age, systolic blood pressure, and glucose — align with established medical knowledge and the Framingham Risk Score.

---

## 6. Discussion

### 6.1 Clinical Interpretation

The model identifies the following as the highest-priority risk factors for stroke:

1. **Age** is the single strongest predictor. The risk of stroke doubles with each decade after age 55, consistent with the LDA coefficient (0.545) and RF importance (0.154).

2. **Systolic Blood Pressure** is the most modifiable major risk factor. The MLR confirms that age, BMI, and glucose are its strongest predictors—all potentially reducible through lifestyle intervention.

3. **Glucose and Diabetes** significantly differentiate stroke from non-stroke patients (t-test p<0.001). Chronic hyperglycaemia damages blood vessels and accelerates atherosclerosis.

4. **Smoking** (cigsPerDay) shows significant mean difference in t-tests (p=0.0004) and is the third-largest LDA discriminant. Dose-dependent relationship confirmed.

### 6.2 Model Selection Rationale

Logistic Regression is recommended as the production model for the following reasons:

1. **Highest Recall (0.58):** Detects the most actual stroke cases of all models.
2. **Best AUC-ROC (0.70):** Most discriminative overall.
3. **Clinical interpretability:** Coefficients can be explained to healthcare providers as log-odds ratios.
4. **Threshold flexibility:** The classification threshold can be lowered from 0.50 to 0.30 to further boost Recall (at cost of more false positives), enabling clinical risk stratification.
5. **Fast inference:** Suitable for real-time clinical decision support.

**Warning on KNN and LDA:** Despite high accuracy (84%), both models have catastrophically low Recall (~5-9%), meaning they almost never detect stroke patients. In clinical practice, such a model would provide a false sense of security and be clinically dangerous.

### 6.3 Limitations

1. **Class imbalance:** Despite balanced weighting, the 5.6:1 ratio limits recall. Techniques like SMOTE (Synthetic Minority Oversampling) could further improve minority class detection.
2. **Feature set:** The dataset lacks important risk factors (prior TIA, atrial fibrillation, family history, physical activity).
3. **Temporal data:** The 10-year outcome is binary; intermediate risk trajectories are not captured.
4. **Population specificity:** Framingham is predominantly a US white population, limiting global generalisability.

### 6.4 Statistical vs ML Methods — Comparison

| Aspect | Statistical Methods | Machine Learning |
|--------|---------------------|-----------------|
| Interpretability | High (LDA, regression coefficients) | Moderate (LR) to Low (RF, KNN) |
| Non-linearity | Limited | Handles complex interactions |
| Probability output | OLS/LDA | LR, RF calibrated probabilities |
| Feature selection | t-test, regression | Feature importances |
| Dimensionality | PCA | All features, or PCA pre-step |
| Clinical recall | LDA: 0.09 | LR: 0.58 |
| Preferred use | Insight & understanding | Prediction system |

---

## 7. Conclusion

This project successfully demonstrated the application of both statistical methods and machine learning to the clinically important problem of stroke risk prediction.

**Key findings:**
- Age, systolic blood pressure, and glucose are the most important predictors of stroke risk, consistent with established medical literature.
- 13 of 15 clinical features significantly differentiate stroke from non-stroke patients (Welch's t-test, p<0.05).
- Age explains 6.8% of cholesterol variance (SLR, R²=0.068); age+BMI+glucose+heartRate+cholesterol explain 26.7% of systolic BP variance (MLR, R²=0.267).
- LDA identifies age and sysBP as the strongest linear discriminators between classes.
- PCA reduces model performance slightly; the full 15-feature model is preferred clinically.
- **Logistic Regression achieves the best clinical utility** with Recall=0.58 and AUC-ROC=0.70, and is recommended as the production model.
- Threshold reduction (0.5→0.3) can further increase Recall for screening applications at the cost of more follow-up tests.

This system provides a foundation for a clinical decision-support tool that could flag high-risk patients for early preventive intervention, potentially reducing the burden of cardiovascular disease at a population level.

---

## 8. References

1. Dawber, T.R., Meadors, G.F., Moore, F.E. (1951). Epidemiological approaches to heart disease: The Framingham Study. *Am J Public Health*. 41(3):279–286.
2. Hastie, T., Tibshirani, R., Friedman, J. (2009). *The Elements of Statistical Learning*. Springer.
3. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
4. Fisher, R.A. (1936). The use of multiple measurements in taxonomic problems. *Ann Eugenics*, 7(2):179–188.
5. Breiman, L. (2001). Random Forests. *Machine Learning*, 45, 5–32.
6. World Health Organization. (2023). *Cardiovascular diseases (CVDs)*. WHO Fact Sheet.

---

## Appendix: Running the Project

```bash
# 1. Clone / open project in VS Code
cd heart-disease-project

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the complete pipeline
python run_project.py

# 4. Launch Jupyter to explore notebooks
jupyter notebook notebooks/

# 5. Open notebooks in order:
#    01_data_cleaning.ipynb
#    02_statistical_analysis.ipynb
#    03_machine_learning.ipynb
#    04_model_comparison.ipynb
```

All outputs are saved to:
- `outputs/plots/` — all PNG visualisations
- `outputs/results/` — all CSV result tables
