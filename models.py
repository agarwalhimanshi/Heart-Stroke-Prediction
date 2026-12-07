"""
models.py
---------
Machine Learning models for Heart Disease (Stroke) Prediction.

Models:
  1. Logistic Regression
  2. Decision Tree
  3. Random Forest
  4. K-Nearest Neighbours (KNN)

Each model is wrapped in a consistent interface:
  - train(X_train, y_train)   → fitted model
  - predict(model, X_test)    → y_pred
  - predict_proba(model, X)   → probability scores (where supported)
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# 1. Logistic Regression
# ---------------------------------------------------------------------------

def train_logistic_regression(X_train, y_train,
                               C: float = 1.0,
                               max_iter: int = 1000,
                               random_state: int = 42):
    """
    Logistic Regression with L2 regularisation.

    Parameters
    ----------
    C           : Inverse of regularisation strength (smaller → stronger regularisation).
    max_iter    : Maximum iterations for solver convergence.
    random_state: Reproducibility seed.

    Why use it?
    -----------
    Logistic Regression is the statistical baseline for binary classification.
    It produces interpretable probability estimates and coefficients that
    directly quantify each feature's contribution to stroke risk.
    """
    model = LogisticRegression(
        C=C,
        max_iter=max_iter,
        random_state=random_state,
        class_weight="balanced",   # handles class imbalance
        solver="lbfgs",
    )
    model.fit(X_train, y_train)
    print(f"[LR] Trained – C={C}, iterations={model.n_iter_[0]}")
    return model


# ---------------------------------------------------------------------------
# 2. Decision Tree
# ---------------------------------------------------------------------------

def train_decision_tree(X_train, y_train,
                        max_depth: int = 5,
                        random_state: int = 42):
    """
    Decision Tree Classifier.

    Parameters
    ----------
    max_depth   : Limits tree depth to prevent over-fitting.
    random_state: Reproducibility seed.

    Why use it?
    -----------
    Decision Trees are fully interpretable – each split corresponds to a
    clinically meaningful rule (e.g., 'age > 60 AND sysBP > 160 → high risk').
    The tree structure can be communicated to clinicians directly.
    """
    model = DecisionTreeClassifier(
        max_depth=max_depth,
        random_state=random_state,
        class_weight="balanced",
        criterion="gini",
    )
    model.fit(X_train, y_train)
    print(f"[DT] Trained – max_depth={max_depth}, nodes={model.tree_.node_count}")
    return model


# ---------------------------------------------------------------------------
# 3. Random Forest
# ---------------------------------------------------------------------------

def train_random_forest(X_train, y_train,
                        n_estimators: int = 200,
                        max_depth: int = 8,
                        random_state: int = 42):
    """
    Random Forest Classifier (ensemble of decision trees).

    Parameters
    ----------
    n_estimators: Number of trees in the forest.
    max_depth   : Maximum depth per tree.
    random_state: Reproducibility seed.

    Why use it?
    -----------
    Random Forest reduces variance through bagging (bootstrap aggregation) and
    random feature sub-sampling.  It handles non-linearity, interactions, and
    mixed feature types well.  Feature importances from RF provide robust
    variable selection.
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    print(f"[RF] Trained – {n_estimators} trees, max_depth={max_depth}")
    return model


# ---------------------------------------------------------------------------
# 4. K-Nearest Neighbours
# ---------------------------------------------------------------------------

def train_knn(X_train, y_train, n_neighbors: int = 7):
    """
    K-Nearest Neighbours Classifier.

    Parameters
    ----------
    n_neighbors : Number of neighbours used for majority voting.

    Why use it?
    -----------
    KNN is a non-parametric, instance-based learner that requires no explicit
    training phase.  It serves as an intuitive reference point: predictions
    are based on similarity to previously seen patients.
    Note: KNN is sensitive to feature scaling – ensure features are standardised
    before calling this function.
    """
    model = KNeighborsClassifier(
        n_neighbors=n_neighbors,
        metric="euclidean",
        weights="distance",        # nearer neighbours contribute more
    )
    model.fit(X_train, y_train)
    print(f"[KNN] Trained – k={n_neighbors}")
    return model


# ---------------------------------------------------------------------------
# 5. Prediction helpers
# ---------------------------------------------------------------------------

def predict(model, X):
    """Return hard class predictions."""
    return model.predict(X)


def predict_proba(model, X):
    """
    Return probability of positive class (stroke = 1).
    Falls back to hard predictions if model doesn't support probabilities.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    # For models without probability support, return 0/1 as floats
    return model.predict(X).astype(float)


# ---------------------------------------------------------------------------
# 6. Risk prediction function (end-user interface)
# ---------------------------------------------------------------------------

def predict_risk(model, scaler, feature_names: list, patient: dict) -> dict:
    """
    Predict stroke risk for a single patient.

    Parameters
    ----------
    model        : Trained sklearn classifier.
    scaler       : Fitted StandardScaler from preprocessing.
    feature_names: Ordered list of feature column names.
    patient      : Dict mapping feature name → value.

    Returns
    -------
    dict with keys:
      'risk_label'  : 'HIGH' or 'LOW'
      'probability' : float  (probability of stroke)
      'class'       : int    (0 or 1)

    Example
    -------
    >>> patient = {
    ...     'gender': 1, 'age': 65, 'education': 2,
    ...     'currentsmoker': 1, 'cigsperday': 15,
    ...     'bpmeds': 1, 'prevalentstroke': 0,
    ...     'prevalenthyp': 1, 'diabetes': 0,
    ...     'totchol': 280, 'sysbp': 170, 'diabp': 95,
    ...     'bmi': 31.2, 'heartrate': 88, 'glucose': 110
    ... }
    >>> result = predict_risk(model, scaler, feature_names, patient)
    >>> print(result)
    {'risk_label': 'HIGH', 'probability': 0.78, 'class': 1}
    """
    import numpy as np

    # Build feature vector in correct order
    row = np.array([[patient.get(f, 0) for f in feature_names]], dtype=float)

    # Scale
    row_scaled = scaler.transform(row)

    # Predict
    cls  = int(model.predict(row_scaled)[0])
    prob = float(predict_proba(model, row_scaled)[0])

    return {
        "risk_label":  "HIGH" if cls == 1 else "LOW",
        "probability": round(prob, 4),
        "class":       cls,
    }


# ---------------------------------------------------------------------------
# 7. Hyperparameter tuning (optional / used in comparison notebook)
# ---------------------------------------------------------------------------

def tune_random_forest(X_train, y_train, cv: int = 3):
    """
    Quick grid search over key RF hyperparameters.
    Returns best model and parameter dictionary.
    """
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth":    [5, 8, None],
        "min_samples_split": [2, 5],
    }
    base = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1)
    gs = GridSearchCV(base, param_grid, cv=cv, scoring="recall", n_jobs=-1)
    gs.fit(X_train, y_train)

    print(f"[RF-tune] Best params : {gs.best_params_}")
    print(f"[RF-tune] Best recall : {gs.best_score_:.4f}")
    return gs.best_estimator_, gs.best_params_
