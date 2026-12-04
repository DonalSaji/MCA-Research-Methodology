"""Livestock Growth Dataset: Data Analysis, Preprocessing, and Visualization."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).resolve().parent / "livestock_growth_dataset (1).csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

CATEGORICAL_COLS = ["breed", "sex", "ration_type"]
DISCRETE_ENCODED_COLS = ["early_health_score", "disease_history_first_3m"]
CONTINUOUS_COLS = [
    "birth_weight_kg",
    "withers_height_cm",
    "chest_girth_cm",
    "body_length_cm",
    "colostrum_liters_first_week",
    "daily_dry_matter_intake_kg",
    "weight_3m_kg",
    "weight_6m_kg",
    "weight_12m_kg",
]
TARGET_COL = "weight_12m_kg"


def load_dataset(path: Path) -> pd.DataFrame:
    """Load the raw CSV dataset and standardize string whitespace."""
    df = pd.read_csv(path)
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip()
    return df


def analyze_nulls(df: pd.DataFrame) -> pd.DataFrame:
    """Compute null counts, percentages, and blank/sentinel string counts."""
    sentinel_tokens = {"", "na", "n/a", "nan", "null", "none"}
    records = []
    for col in df.columns:
        null_cnt = int(df[col].isna().sum())
        blank_cnt = 0
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            blank_cnt = int(df[col].dropna().str.lower().isin(sentinel_tokens).sum())
        records.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "null_count": null_cnt,
                "blank_or_sentinel_count": blank_cnt,
                "missing_pct": round((null_cnt + blank_cnt) / len(df) * 100, 2),
            }
        )
    return pd.DataFrame(records)


def analyze_duplicates(df: pd.DataFrame) -> dict[str, int]:
    """Check exact duplicates, duplicate IDs, and feature-only duplicates."""
    return {
        "total_rows": int(len(df)),
        "exact_row_duplicates": int(df.duplicated().sum()),
        "duplicate_animal_id": int(df["animal_id"].duplicated().sum()),
        "duplicates_excluding_id": int(df.drop(columns=["animal_id"]).duplicated().sum()),
    }


def analyze_domain_consistency_and_outliers(df: pd.DataFrame) -> tuple[dict[str, int], pd.DataFrame]:
    """Validate physical growth progression and detect IQR outliers on continuous features."""
    consistency = {
        "non_positive_measurements": int((df[CONTINUOUS_COLS] <= 0).any(axis=1).sum()),
        "weight_3m_not_gt_birth": int((df["weight_3m_kg"] <= df["birth_weight_kg"]).sum()),
        "weight_6m_not_gt_3m": int((df["weight_6m_kg"] <= df["weight_3m_kg"]).sum()),
        "weight_12m_not_gt_6m": int((df["weight_12m_kg"] <= df["weight_6m_kg"]).sum()),
    }

    outlier_rows = []
    for col in CONTINUOUS_COLS:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (df[col] < lower) | (df[col] > upper)
        outlier_rows.append(
            {
                "column": col,
                "q1": round(float(q1), 3),
                "median": round(float(df[col].median()), 3),
                "q3": round(float(q3), 3),
                "lower_fence": round(float(lower), 3),
                "upper_fence": round(float(upper), 3),
                "outlier_count": int(mask.sum()),
                "outlier_pct": round(float(mask.mean() * 100), 2),
            }
        )
    return consistency, pd.DataFrame(outlier_rows)


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean duplicates/nulls (if any) and engineer longitudinal growth features."""
    clean_df = df.copy()

    # Standardize sentinel missing strings to NaN before imputation
    clean_df.replace({"": np.nan, "NA": np.nan, "N/A": np.nan, "null": np.nan, "None": np.nan}, inplace=True)

    # Remove exact duplicates or duplicate animal_id records if present
    clean_df = clean_df.drop_duplicates().drop_duplicates(subset=["animal_id"], keep="first")

    # Impute any missing values safely (median for numeric, mode for categorical)
    for col in CONTINUOUS_COLS + DISCRETE_ENCODED_COLS:
        if clean_df[col].isna().any():
            clean_df[col] = clean_df[col].fillna(clean_df[col].median())
    for col in CATEGORICAL_COLS:
        if clean_df[col].isna().any():
            clean_df[col] = clean_df[col].fillna(clean_df[col].mode().iloc[0])

    # Engineer growth stage gain metrics and average daily gain (ADG)
    clean_df["gain_0_to_3m_kg"] = (clean_df["weight_3m_kg"] - clean_df["birth_weight_kg"]).round(2)
    clean_df["gain_3_to_6m_kg"] = (clean_df["weight_6m_kg"] - clean_df["weight_3m_kg"]).round(2)
    clean_df["gain_6_to_12m_kg"] = (clean_df["weight_12m_kg"] - clean_df["weight_6m_kg"]).round(2)
    clean_df["total_gain_12m_kg"] = (clean_df["weight_12m_kg"] - clean_df["birth_weight_kg"]).round(2)
    clean_df["adg_12m_kg_day"] = (clean_df["total_gain_12m_kg"] / 365.0).round(4)
    return clean_df


def build_ml_preprocessed_splits(clean_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.Series, pd.Series, list[str]]:
    """Split train/test BEFORE fitting OneHotEncoder and StandardScaler to prevent leakage."""
    feature_cols = [
        "breed",
        "sex",
        "ration_type",
        "birth_weight_kg",
        "withers_height_cm",
        "chest_girth_cm",
        "body_length_cm",
        "colostrum_liters_first_week",
        "early_health_score",
        "daily_dry_matter_intake_kg",
        "disease_history_first_3m",
        "weight_3m_kg",
        "weight_6m_kg",
    ]
    X = clean_df[feature_cols]
    y = clean_df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=clean_df["breed"]
    )

    numeric_scale_cols = [
        "birth_weight_kg",
        "withers_height_cm",
        "chest_girth_cm",
        "body_length_cm",
        "colostrum_liters_first_week",
        "early_health_score",
        "daily_dry_matter_intake_kg",
        "weight_3m_kg",
        "weight_6m_kg",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_scale_cols),
            ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), CATEGORICAL_COLS),
            ("bin", "passthrough", ["disease_history_first_3m"]),
        ]
    )

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    feature_names = list(preprocessor.get_feature_names_out())
    return X_train_proc, X_test_proc, y_train, y_test, feature_names


def save_figure(fig: plt.Figure, filename: str) -> Path:
    """Save matplotlib figure cleanly to OUTPUT_DIR and close it."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / filename
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_data_quality(null_df: pd.DataFrame, dup_summary: dict[str, int]) -> Path:
    """Visualize null counts per column and duplicate audit metrics."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.4, 1.0]})

    # Left: Null & blank check across all columns
    y_pos = np.arange(len(null_df))
    total_missing = null_df["null_count"] + null_df["blank_or_sentinel_count"]
    axes[0].barh(y_pos, total_missing, color="#2a9d8f", edgecolor="#1d3557")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(null_df["column"], fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, max(5, int(total_missing.max()) + 2))
    axes[0].set_xlabel("Missing / Null Count")
    axes[0].set_title("Null & Sentinel Value Check (2,000 Rows)")
    for idx, val in enumerate(total_missing):
        axes[0].text(val + 0.1, idx, f"{val} (0.0%)", va="center", fontsize=8.5, color="#1d3557")

    # Right: Duplicate & consistency audit summary
    dup_labels = [
        "Total Records",
        "Exact Row\nDuplicates",
        "Duplicate\nanimal_id",
        "Duplicates\n(excl. ID)",
    ]
    dup_values = [
        dup_summary["total_rows"],
        dup_summary["exact_row_duplicates"],
        dup_summary["duplicate_animal_id"],
        dup_summary["duplicates_excluding_id"],
    ]
    bar_colors = ["#457b9d", "#e76f51", "#e76f51", "#e76f51"]
    bars = axes[1].bar(dup_labels, dup_values, color=bar_colors, width=0.55, edgecolor="#1d3557")
    axes[1].set_title("Duplicate & Record Uniqueness Audit")
    axes[1].set_ylabel("Row Count")
    axes[1].set_ylim(0, dup_summary["total_rows"] * 1.15)
    for bar, val in zip(bars, dup_values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val + dup_summary["total_rows"] * 0.02,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    fig.suptitle("Data Quality Audit: Null & Duplicate Analysis", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return save_figure(fig, "01_data_quality_nulls_duplicates.png")


def plot_numeric_distributions(df: pd.DataFrame) -> Path:
    """Plot histograms with KDE and mean/median markers for continuous features."""
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    palette = sns.color_palette("tab10", len(CONTINUOUS_COLS))

    for ax, col, color in zip(axes.flat, CONTINUOUS_COLS, palette):
        sns.histplot(df[col], kde=True, ax=ax, color=color, bins=25, alpha=0.65)
        mean_val = df[col].mean()
        med_val = df[col].median()
        ax.axvline(mean_val, color="#d62828", linestyle="--", linewidth=1.3, label=f"Mean: {mean_val:.1f}")
        ax.axvline(med_val, color="#003049", linestyle=":", linewidth=1.5, label=f"Median: {med_val:.1f}")
        ax.set_title(col.replace("_", " ").title(), fontsize=10.5, fontweight="bold")
        ax.set_xlabel("")
        ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("Distributions of Continuous Morphological, Intake & Weight Features", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    return save_figure(fig, "02_numeric_distributions.png")


def plot_outlier_boxplots(df: pd.DataFrame, outlier_df: pd.DataFrame) -> Path:
    """Plot boxplots for continuous features to inspect spread and IQR outliers."""
    fig, axes = plt.subplots(3, 3, figsize=(16, 11))
    palette = sns.color_palette("Set2", len(CONTINUOUS_COLS))

    for ax, (_, row), color in zip(axes.flat, outlier_df.iterrows(), palette):
        col = row["column"]
        sns.boxplot(x=df[col], ax=ax, color=color, fliersize=5, linewidth=1.2)
        ax.set_title(
            f"{col.replace('_', ' ').title()} (IQR outliers: {row['outlier_count']})",
            fontsize=10,
            fontweight="bold",
        )
        ax.set_xlabel("")

    fig.suptitle("Outlier Detection via IQR Boxplots (Continuous Features)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    return save_figure(fig, "03_outlier_boxplots.png")


def plot_categorical_and_group_weights(df: pd.DataFrame) -> Path:
    """Visualize categorical distributions and 12-month weight across key groups."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    # 1. Breed & Sex counts
    sns.countplot(data=df, x="breed", hue="sex", ax=axes[0, 0], palette={"Female": "#e76f51", "Male": "#264653"})
    axes[0, 0].set_title("Animal Count by Breed and Sex", fontsize=11.5, fontweight="bold")
    axes[0, 0].set_xlabel("Breed")
    axes[0, 0].set_ylabel("Count")
    axes[0, 0].tick_params(axis="x", rotation=20)
    for container in axes[0, 0].containers:
        axes[0, 0].bar_label(container, fontsize=8)

    # 2. 12m Weight by Breed & Sex
    breed_order = df.groupby("breed")["weight_12m_kg"].median().sort_values(ascending=False).index
    sns.boxplot(
        data=df,
        x="breed",
        y="weight_12m_kg",
        hue="sex",
        order=breed_order,
        ax=axes[0, 1],
        palette={"Female": "#f4a261", "Male": "#2a9d8f"},
    )
    axes[0, 1].set_title("12-Month Weight (kg) by Breed & Sex", fontsize=11.5, fontweight="bold")
    axes[0, 1].set_xlabel("Breed")
    axes[0, 1].set_ylabel("Weight at 12 Months (kg)")
    axes[0, 1].tick_params(axis="x", rotation=20)

    # 3. 12m Weight by Ration Type & Early Disease History
    df_plot = df.copy()
    df_plot["Disease (0–3m)"] = df_plot["disease_history_first_3m"].map({0: "No Disease (0)", 1: "Had Disease (1)"})
    sns.boxplot(
        data=df_plot,
        x="ration_type",
        y="weight_12m_kg",
        hue="Disease (0–3m)",
        order=["standard", "high_protein", "high_energy"],
        ax=axes[1, 0],
        palette={"No Disease (0)": "#457b9d", "Had Disease (1)": "#e63946"},
    )
    axes[1, 0].set_title("12-Month Weight by Ration Type & Early Disease History", fontsize=11.5, fontweight="bold")
    axes[1, 0].set_xlabel("Ration Type")
    axes[1, 0].set_ylabel("Weight at 12 Months (kg)")

    # 4. Early Health Score vs Mean 12m Weight & Disease Rate
    health_summary = (
        df.groupby("early_health_score")
        .agg(mean_weight_12m=("weight_12m_kg", "mean"), count=("animal_id", "count"))
        .reset_index()
    )
    bars = sns.barplot(
        data=health_summary,
        x="early_health_score",
        y="mean_weight_12m",
        hue="early_health_score",
        palette="viridis",
        legend=False,
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("Mean 12-Month Weight by Early Health Score (1–5)", fontsize=11.5, fontweight="bold")
    axes[1, 1].set_xlabel("Early Health Score")
    axes[1, 1].set_ylabel("Mean Weight at 12 Months (kg)")
    axes[1, 1].set_ylim(0, health_summary["mean_weight_12m"].max() * 1.15)
    for bar, (_, row) in zip(bars.patches, health_summary.iterrows()):
        axes[1, 1].text(
            bar.get_x() + bar.get_width() / 2,
            row["mean_weight_12m"] + 5,
            f"{row['mean_weight_12m']:.1f} kg\n(n={int(row['count'])})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    fig.suptitle("Group Comparisons: Breed, Sex, Ration, Health & Disease Impact", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    return save_figure(fig, "04_categorical_and_growth_by_group.png")


def plot_growth_trajectory_and_intake(df: pd.DataFrame) -> Path:
    """Plot longitudinal growth curves by breed and DMI vs 12-month weight."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6))

    stage_cols = {
        "birth_weight_kg": 0,
        "weight_3m_kg": 3,
        "weight_6m_kg": 6,
        "weight_12m_kg": 12,
    }
    long_df = df.melt(
        id_vars=["animal_id", "breed", "ration_type"],
        value_vars=list(stage_cols.keys()),
        var_name="stage",
        value_name="weight_kg",
    )
    long_df["age_months"] = long_df["stage"].map(stage_cols)

    sns.lineplot(
        data=long_df,
        x="age_months",
        y="weight_kg",
        hue="breed",
        marker="o",
        errorbar=("ci", 95),
        linewidth=2.2,
        ax=axes[0],
        palette="tab10",
    )
    axes[0].set_xticks([0, 3, 6, 12])
    axes[0].set_xticklabels(["Birth (0m)", "3 Months", "6 Months", "12 Months"])
    axes[0].set_title("Mean Growth Trajectory by Breed (95% CI)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Age Stage")
    axes[0].set_ylabel("Body Weight (kg)")
    axes[0].grid(alpha=0.25)

    sns.scatterplot(
        data=df,
        x="daily_dry_matter_intake_kg",
        y="weight_12m_kg",
        hue="ration_type",
        alpha=0.55,
        s=32,
        ax=axes[1],
        palette={"standard": "#457b9d", "high_protein": "#2a9d8f", "high_energy": "#e76f51"},
    )
    sns.regplot(
        data=df,
        x="daily_dry_matter_intake_kg",
        y="weight_12m_kg",
        scatter=False,
        color="#1d3557",
        line_kws={"linewidth": 2, "linestyle": "--"},
        ax=axes[1],
    )
    axes[1].set_title("Daily Dry Matter Intake vs 12-Month Weight", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Daily Dry Matter Intake (kg/day)")
    axes[1].set_ylabel("Weight at 12 Months (kg)")
    axes[1].grid(alpha=0.25)

    fig.suptitle("Longitudinal Growth Curves & Feed Intake Relationship", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    return save_figure(fig, "05_growth_trajectory_and_relationships.png")


def plot_correlation_heatmap(clean_df: pd.DataFrame) -> Path:
    """Plot Pearson correlation heatmap across numeric and engineered growth features."""
    corr_cols = CONTINUOUS_COLS + DISCRETE_ENCODED_COLS + ["total_gain_12m_kg", "adg_12m_kg_day"]
    corr_matrix = clean_df[corr_cols].corr()

    fig, ax = plt.subplots(figsize=(13, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation Matrix of Physical, Health & Growth Features", fontsize=13.5, fontweight="bold", pad=12)
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")
    fig.tight_layout()
    return save_figure(fig, "06_correlation_heatmap.png")


def main() -> None:
    sns.set_theme(style="whitegrid", context="notebook")

    print("=" * 72)
    print("LIVESTOCK GROWTH DATASET — ANALYSIS & PREPROCESSING REPORT")
    print("=" * 72)

    raw_df = load_dataset(DATA_PATH)
    print(f"Loaded dataset: {DATA_PATH.name} | Shape: {raw_df.shape[0]} rows x {raw_df.shape[1]} columns")

    print("\n--- 1. Null / Missing Value Analysis ---")
    null_df = analyze_nulls(raw_df)
    print(null_df.to_string(index=False))

    print("\n--- 2. Duplicate Analysis ---")
    dup_summary = analyze_duplicates(raw_df)
    for k, v in dup_summary.items():
        print(f"  {k}: {v}")

    print("\n--- 3. Domain Consistency & IQR Outlier Analysis ---")
    consistency, outlier_df = analyze_domain_consistency_and_outliers(raw_df)
    for k, v in consistency.items():
        print(f"  {k}: {v}")
    print("\nIQR Outlier Summary (Continuous Columns):")
    print(outlier_df.to_string(index=False))

    print("\n--- 4. Categorical Value Counts ---")
    for col in CATEGORICAL_COLS + DISCRETE_ENCODED_COLS:
        counts = raw_df[col].value_counts().to_dict()
        print(f"  {col}: {counts}")

    print("\n--- 5. Preprocessing & Feature Engineering ---")
    clean_df = preprocess_dataframe(raw_df)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cleaned_path = OUTPUT_DIR / "livestock_growth_cleaned.csv"
    clean_df.to_csv(cleaned_path, index=False)
    print(f"Saved cleaned & engineered dataset ({clean_df.shape[0]}x{clean_df.shape[1]}) -> {cleaned_path}")

    X_train_proc, X_test_proc, y_train, y_test, feature_names = build_ml_preprocessed_splits(clean_df)
    print(f"Train split preprocessed shape: {X_train_proc.shape} | Test split preprocessed shape: {X_test_proc.shape}")
    print(f"Encoded + scaled feature count: {len(feature_names)}")

    print("\n--- 6. Group Summary (Mean 12m Weight & ADG by Breed / Ration / Disease) ---")
    print("\nBy Breed:")
    print(clean_df.groupby("breed")[["birth_weight_kg", "weight_12m_kg", "adg_12m_kg_day"]].mean().round(3))
    print("\nBy Ration Type:")
    print(clean_df.groupby("ration_type")[["daily_dry_matter_intake_kg", "weight_12m_kg", "adg_12m_kg_day"]].mean().round(3))
    print("\nBy Early Disease History (0=No, 1=Yes):")
    print(clean_df.groupby("disease_history_first_3m")[["weight_3m_kg", "weight_6m_kg", "weight_12m_kg"]].mean().round(3))

    print("\n--- 7. Generating Visualizations ---")
    charts = [
        plot_data_quality(null_df, dup_summary),
        plot_numeric_distributions(clean_df),
        plot_outlier_boxplots(clean_df, outlier_df),
        plot_categorical_and_group_weights(clean_df),
        plot_growth_trajectory_and_intake(clean_df),
        plot_correlation_heatmap(clean_df),
    ]
    for path in charts:
        print(f"  Saved plot: {path}")

    print("\nCompleted successfully.")


if __name__ == "__main__":
    main()
