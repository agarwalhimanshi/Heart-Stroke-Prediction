"""
statistical_analysis.py
-----------------------
Complete statistical methods module covering:
  1. Descriptive statistics
  2. Visualisations (histograms, boxplots, scatter, heatmap)
  3. Sampling techniques
  4. Regression analysis (simple + multiple linear regression)
  5. Linear Discriminant Analysis (LDA)
  6. Principal Component Analysis (PCA)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for file saving
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report
import statsmodels.api as sm
import os

PLOT_DIR   = "../outputs/plots"
RESULT_DIR = "../outputs/results"

os.makedirs(PLOT_DIR,   exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# Palette
PALETTE = {"0": "#4C72B0", "1": "#DD8452"}
sns.set_theme(style="whitegrid", palette="muted")


# ===========================================================================
# 1. DESCRIPTIVE STATISTICS
# ===========================================================================

def descriptive_statistics(df: pd.DataFrame, target_col: str = "target") -> pd.DataFrame:
    """
    Compute mean, median, mode, variance, std, skewness, kurtosis for all
    numeric features.  Returns a summary DataFrame and saves it to CSV.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)

    rows = []
    for col in numeric_cols:
        s = df[col].dropna()
        rows.append({
            "Feature":   col,
            "Mean":      round(s.mean(), 4),
            "Median":    round(s.median(), 4),
            "Mode":      round(s.mode()[0], 4),
            "Variance":  round(s.var(), 4),
            "Std Dev":   round(s.std(), 4),
            "Skewness":  round(s.skew(), 4),
            "Kurtosis":  round(s.kurt(), 4),
            "Min":       round(s.min(), 4),
            "Max":       round(s.max(), 4),
        })

    summary = pd.DataFrame(rows).set_index("Feature")
    summary.to_csv(f"{RESULT_DIR}/descriptive_statistics.csv")
    print("[stats] Descriptive statistics computed & saved.")
    print(summary.to_string())
    return summary


# ===========================================================================
# 2. VISUALISATIONS
# ===========================================================================

def plot_histograms(df: pd.DataFrame, target_col: str = "target"):
    """Plot histograms for all numeric features, coloured by target class."""
    numeric_cols = [c for c in df.select_dtypes(include=np.number).columns if c != target_col]
    n = len(numeric_cols)
    ncols = 4
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3))
    axes = axes.flatten()

    for i, col in enumerate(numeric_cols):
        for label, grp in df.groupby(target_col)[col]:
            axes[i].hist(grp.dropna(), bins=25, alpha=0.6, label=f"Class {label}")
        axes[i].set_title(col, fontsize=10)
        axes[i].legend(fontsize=7)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Feature Distributions by Heart Stroke Class", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/histograms.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[viz] Histograms saved.")


def plot_boxplots(df: pd.DataFrame, target_col: str = "target"):
    """Box plots to reveal outliers and spread per class."""
    numeric_cols = [c for c in df.select_dtypes(include=np.number).columns if c != target_col]
    n = len(numeric_cols)
    ncols = 4
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3))
    axes = axes.flatten()

    for i, col in enumerate(numeric_cols):
        df.boxplot(column=col, by=target_col, ax=axes[i], patch_artist=True)
        axes[i].set_title(col, fontsize=9)
        axes[i].set_xlabel("Class")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Box Plots by Heart Stroke Class", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/boxplots.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[viz] Boxplots saved.")


def plot_scatter(df: pd.DataFrame, target_col: str = "target"):
    """Key scatter plots: Age vs Cholesterol, SysBP vs Glucose."""
    pairs = [
        ("age", "totchol",  "Age vs Total Cholesterol"),
        ("sysbp", "glucose", "Systolic BP vs Glucose"),
        ("bmi",  "sysbp",    "BMI vs Systolic BP"),
    ]
    fig, axes = plt.subplots(1, len(pairs), figsize=(5 * len(pairs), 4))

    for ax, (x, y, title) in zip(axes, pairs):
        for label, grp in df.groupby(target_col):
            ax.scatter(grp[x], grp[y], alpha=0.35, s=12, label=f"Class {label}")
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)

    plt.suptitle("Scatter Plots – Key Feature Relationships", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/scatter_plots.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[viz] Scatter plots saved.")


def plot_correlation_heatmap(df: pd.DataFrame):
    """Correlation heatmap of all numeric features."""
    corr = df.select_dtypes(include=np.number).corr()

    fig, ax = plt.subplots(figsize=(12, 9))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", linewidths=0.5,
        cmap="RdYlGn", center=0, ax=ax, annot_kws={"size": 8}
    )
    ax.set_title("Pearson Correlation Heatmap", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[viz] Correlation heatmap saved.")


def plot_target_distribution(df: pd.DataFrame, target_col: str = "target"):
    """Bar chart of class distribution (class imbalance overview)."""
    counts = df[target_col].value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    axes[0].bar(["No Stroke (0)", "Stroke (1)"], counts.values,
                color=["#4C72B0", "#DD8452"], edgecolor="black")
    axes[0].set_title("Class Distribution")
    axes[0].set_ylabel("Count")

    axes[1].pie(counts.values, labels=["No Stroke", "Stroke"],
                autopct="%1.1f%%", colors=["#4C72B0", "#DD8452"],
                startangle=90, wedgeprops=dict(edgecolor="white"))
    axes[1].set_title("Class Proportion")

    plt.suptitle("Heart Stroke Target Distribution", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/target_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[viz] Target distribution plot saved.")


# ===========================================================================
# 3. SAMPLING TECHNIQUES
# ===========================================================================

def demonstrate_sampling(df: pd.DataFrame, target_col: str = "target", n: int = 300):
    """
    Demonstrate and compare:
      - Simple Random Sampling (SRS)
      - Stratified Sampling
    Saves summary statistics to CSV.
    """
    results = {}

    # -- Simple Random Sampling --
    srs = df.sample(n=n, random_state=42)
    results["SRS"] = {
        "n":            len(srs),
        "class_balance": srs[target_col].value_counts().to_dict(),
        "age_mean":     round(srs["age"].mean(), 2),
        "age_std":      round(srs["age"].std(), 2),
    }

    # -- Stratified Sampling --
    # Ensure proportional representation of each class
    strat_parts = []
    for label, grp in df.groupby(target_col):
        k = int(round(n * len(grp) / len(df)))
        strat_parts.append(grp.sample(n=k, random_state=42))
    strat = pd.concat(strat_parts)

    results["Stratified"] = {
        "n":            len(strat),
        "class_balance": strat[target_col].value_counts().to_dict(),
        "age_mean":     round(strat["age"].mean(), 2),
        "age_std":      round(strat["age"].std(), 2),
    }

    # Population baseline
    results["Population"] = {
        "n":            len(df),
        "class_balance": df[target_col].value_counts().to_dict(),
        "age_mean":     round(df["age"].mean(), 2),
        "age_std":      round(df["age"].std(), 2),
    }

    summary_df = pd.DataFrame(results).T
    summary_df.to_csv(f"{RESULT_DIR}/sampling_comparison.csv")
    print("[sampling] Sampling comparison:")
    print(summary_df)
    return results


# ===========================================================================
# 4. REGRESSION ANALYSIS
# ===========================================================================

def simple_linear_regression(df: pd.DataFrame,
                              x_col: str = "age",
                              y_col: str = "totchol"):
    """
    Simple linear regression using OLS (statsmodels).
    Prints summary and saves scatter + fitted line plot.
    """
    data = df[[x_col, y_col]].dropna()
    X = sm.add_constant(data[x_col])
    model = sm.OLS(data[y_col], X).fit()

    print(f"\n[SLR] {x_col} → {y_col}")
    print(model.summary())
    pd.read_csv(pd.io.common.StringIO(model.summary().tables[1].as_csv())).to_csv(
        f"{RESULT_DIR}/slr_{x_col}_{y_col}.csv", index=False
    )

    # Plot
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(data[x_col], data[y_col], alpha=0.3, s=10, label="Observed")
    x_line = np.linspace(data[x_col].min(), data[x_col].max(), 200)
    y_line = model.params.iloc[0] + model.params.iloc[1] * x_line
    ax.plot(x_line, y_line, color="red", linewidth=2, label="Fitted Line")
    ax.set_xlabel(x_col.capitalize())
    ax.set_ylabel(y_col.capitalize())
    ax.set_title(f"Simple Linear Regression: {x_col} → {y_col}\n"
                 f"R² = {model.rsquared:.4f}, p = {model.pvalues.iloc[1]:.4g}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/slr_{x_col}_{y_col}.png", dpi=150, bbox_inches="tight")
    plt.close()
    return model


def multiple_linear_regression(df: pd.DataFrame,
                                y_col: str = "sysbp",
                                x_cols: list = None):
    """
    Multiple linear regression: predict systolic BP from age, BMI, glucose, etc.
    """
    if x_cols is None:
        x_cols = ["age", "bmi", "glucose", "heartrate", "totchol"]
    x_cols = [c for c in x_cols if c in df.columns]

    data = df[x_cols + [y_col]].dropna()
    X = sm.add_constant(data[x_cols])
    model = sm.OLS(data[y_col], X).fit()

    print(f"\n[MLR] Predicting {y_col}")
    print(model.summary())

    # Coefficient plot
    params = model.params[1:]          # drop intercept
    ci     = model.conf_int().iloc[1:]

    fig, ax = plt.subplots(figsize=(8, 4))
    y_pos = range(len(params))
    ax.barh(y_pos, params.values, xerr=[
        params.values - ci.iloc[:, 0].values,
        ci.iloc[:, 1].values - params.values,
    ], align="center", color="#4C72B0", edgecolor="black", alpha=0.8)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(params.index)
    ax.axvline(0, color="red", linestyle="--")
    ax.set_xlabel("Coefficient")
    ax.set_title(f"Multiple Regression Coefficients (Target: {y_col})\nR² = {model.rsquared:.4f}")
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/mlr_coefficients.png", dpi=150, bbox_inches="tight")
    plt.close()
    return model


# ===========================================================================
# 5. LINEAR DISCRIMINANT ANALYSIS (LDA)
# ===========================================================================

def run_lda(X_train, y_train, X_test, y_test,
            feature_names: list, n_components: int = 1):
    """
    Fit LDA, evaluate, and plot the LD1 projection.
    Returns fitted LDA model.
    """
    lda = LinearDiscriminantAnalysis(n_components=n_components)
    lda.fit(X_train, y_train)

    y_pred = lda.predict(X_test)
    print("\n[LDA] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Stroke", "Stroke"]))

    # Class means in LD space
    X_lda = lda.transform(X_train)

    fig, ax = plt.subplots(figsize=(8, 4))
    for label in np.unique(y_train):
        mask = y_train == label
        ax.hist(X_lda[mask, 0], bins=30, alpha=0.6,
                label=f"{'Stroke' if label == 1 else 'No Stroke'}")
    ax.set_xlabel("LD1 Score")
    ax.set_ylabel("Frequency")
    ax.set_title("Linear Discriminant Analysis – LD1 Projection")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/lda_projection.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Discriminant coefficients
    coef_df = pd.Series(lda.coef_[0], index=feature_names).sort_values(key=abs, ascending=False)
    coef_df.to_csv(f"{RESULT_DIR}/lda_coefficients.csv")
    print("[LDA] Top discriminating features:")
    print(coef_df.head(10))
    return lda


# ===========================================================================
# 6. PRINCIPAL COMPONENT ANALYSIS (PCA)
# ===========================================================================

def run_pca(X_train, X_test, feature_names: list, n_components: int = None):
    """
    Perform PCA, plot scree plot and biplot (first 2 PCs).
    Returns X_train_pca, X_test_pca, fitted PCA object.
    """
    if n_components is None:
        n_components = X_train.shape[1]

    pca = PCA(n_components=n_components, random_state=42)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca  = pca.transform(X_test)

    explained = pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)

    # -- Scree plot --
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].bar(range(1, len(explained) + 1), explained * 100,
                color="#4C72B0", edgecolor="black", alpha=0.8)
    axes[0].plot(range(1, len(explained) + 1), explained * 100,
                 "o-", color="red", linewidth=1.5)
    axes[0].set_xlabel("Principal Component")
    axes[0].set_ylabel("Explained Variance (%)")
    axes[0].set_title("Scree Plot")

    axes[1].plot(range(1, len(cumulative) + 1), cumulative * 100,
                 "s-", color="#DD8452", linewidth=2)
    axes[1].axhline(90, color="grey", linestyle="--", label="90% threshold")
    axes[1].axhline(95, color="red",  linestyle="--", label="95% threshold")
    axes[1].set_xlabel("Number of Components")
    axes[1].set_ylabel("Cumulative Explained Variance (%)")
    axes[1].set_title("Cumulative Variance")
    axes[1].legend()

    plt.suptitle("PCA – Variance Explained", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/pca_scree.png", dpi=150, bbox_inches="tight")
    plt.close()

    # -- Loadings table (top 5 PCs) --
    n_show = min(5, n_components)
    loadings = pd.DataFrame(
        pca.components_[:n_show].T,
        index=feature_names,
        columns=[f"PC{i+1}" for i in range(n_show)],
    )
    loadings.to_csv(f"{RESULT_DIR}/pca_loadings.csv")

    print(f"\n[PCA] Components needed for 90% variance: "
          f"{(cumulative >= 0.90).argmax() + 1}")
    print(f"[PCA] Components needed for 95% variance: "
          f"{(cumulative >= 0.95).argmax() + 1}")
    print("[PCA] PC loadings (top 5 PCs):\n", loadings.round(3))

    return X_train_pca, X_test_pca, pca


# ===========================================================================
# 7. HYPOTHESIS TESTS (bonus – academically valuable)
# ===========================================================================

def hypothesis_tests(df: pd.DataFrame, target_col: str = "target"):
    """
    Independent-samples t-test for each numeric feature vs. the target class.
    Identifies which features significantly differ between stroke / no-stroke.
    """
    numeric_cols = [c for c in df.select_dtypes(include=np.number).columns
                    if c != target_col]
    rows = []
    grp0 = df[df[target_col] == 0]
    grp1 = df[df[target_col] == 1]

    for col in numeric_cols:
        t_stat, p_val = stats.ttest_ind(
            grp0[col].dropna(), grp1[col].dropna(), equal_var=False
        )
        rows.append({
            "Feature": col,
            "Mean (No Stroke)": round(grp0[col].mean(), 3),
            "Mean (Stroke)":    round(grp1[col].mean(), 3),
            "t-statistic":      round(t_stat, 4),
            "p-value":          round(p_val, 6),
            "Significant":      "YES" if p_val < 0.05 else "NO",
        })

    result = pd.DataFrame(rows).set_index("Feature").sort_values("p-value")
    result.to_csv(f"{RESULT_DIR}/hypothesis_tests.csv")
    print("\n[HypTest] Independent t-tests:")
    print(result.to_string())
    return result
