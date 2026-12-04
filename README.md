# Livestock Growth Dataset — Data Analysis, Preprocessing & Visualization

This project analyzes and preprocesses `livestock_growth_dataset (1).csv` (`2,000` records × `15` columns) using [Lab5.py](Lab5.py) and generates data quality audits, summary statistics, a cleaned/engineered dataset, a leakage-safe ML preprocessing split, and six visualizations in `outputs/`.

---

## Project Structure

```text
RM/
├── Lab5.py                                 # Analysis, preprocessing & plotting pipeline
├── livestock_growth_dataset (1).csv        # Raw dataset (2,000 rows x 15 columns)
├── requirements.txt                        # Python dependencies
├── README.md                               # Project documentation & outputs
└── outputs/
    ├── livestock_growth_cleaned.csv        # Cleaned & feature-engineered dataset (2,000 x 20)
    ├── 01_data_quality_nulls_duplicates.png
    ├── 02_numeric_distributions.png
    ├── 03_outlier_boxplots.png
    ├── 04_categorical_and_growth_by_group.png
    ├── 05_growth_trajectory_and_relationships.png
    └── 06_correlation_heatmap.png
```

---

## Setup & Execution

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python Lab5.py
```

---

## 1. Null & Missing Value Analysis

All 15 columns were checked for `NaN` values as well as blank or sentinel strings (`""`, `"na"`, `"n/a"`, `"nan"`, `"null"`, `"none"`):

| Column | Dtype | Null Count | Blank / Sentinel Count | Missing % |
| :--- | :--- | ---: | ---: | ---: |
| `animal_id` | `str` | 0 | 0 | 0.0% |
| `breed` | `str` | 0 | 0 | 0.0% |
| `sex` | `str` | 0 | 0 | 0.0% |
| `birth_weight_kg` | `float64` | 0 | 0 | 0.0% |
| `withers_height_cm` | `float64` | 0 | 0 | 0.0% |
| `chest_girth_cm` | `float64` | 0 | 0 | 0.0% |
| `body_length_cm` | `float64` | 0 | 0 | 0.0% |
| `colostrum_liters_first_week` | `float64` | 0 | 0 | 0.0% |
| `early_health_score` | `int64` | 0 | 0 | 0.0% |
| `ration_type` | `str` | 0 | 0 | 0.0% |
| `daily_dry_matter_intake_kg` | `float64` | 0 | 0 | 0.0% |
| `disease_history_first_3m` | `int64` | 0 | 0 | 0.0% |
| `weight_3m_kg` | `float64` | 0 | 0 | 0.0% |
| `weight_6m_kg` | `float64` | 0 | 0 | 0.0% |
| `weight_12m_kg` | `float64` | 0 | 0 | 0.0% |

---

## 2. Duplicate & Domain Consistency Audit

* **Total rows:** `2,000`
* **Exact row duplicates:** `0`
* **Duplicate `animal_id`:** `0`
* **Duplicates excluding `animal_id`:** `0`
* **Non-positive continuous measurements:** `0`
* **Weight progression violations** (`weight_3m_kg <= birth_weight_kg`, `weight_6m_kg <= weight_3m_kg`, `weight_12m_kg <= weight_6m_kg`): `0`

![Data Quality Audit: Null & Duplicate Analysis](outputs/01_data_quality_nulls_duplicates.png)

---

## 3. Outlier Analysis (1.5 × IQR)

| Column | Q1 | Median | Q3 | Lower Fence | Upper Fence | Outliers | Outlier % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `birth_weight_kg` | 33.300 | 36.400 | 39.40 | 24.150 | 48.550 | 0 | 0.00% |
| `withers_height_cm` | 70.700 | 75.200 | 79.40 | 57.650 | 92.450 | 0 | 0.00% |
| `chest_girth_cm` | 78.000 | 83.800 | 88.80 | 61.800 | 105.000 | 0 | 0.00% |
| `body_length_cm` | 68.000 | 72.800 | 77.80 | 53.300 | 92.500 | 0 | 0.00% |
| `colostrum_liters_first_week` | 13.075 | 16.550 | 20.90 | 1.338 | 32.637 | 0 | 0.00% |
| `daily_dry_matter_intake_kg` | 3.900 | 4.515 | 5.15 | 2.025 | 7.025 | 10 | 0.50% |
| `weight_3m_kg` | 88.000 | 103.800 | 116.10 | 45.850 | 158.250 | 0 | 0.00% |
| `weight_6m_kg` | 164.300 | 190.650 | 213.30 | 90.800 | 286.800 | 1 | 0.05% |
| `weight_12m_kg` | 273.800 | 319.700 | 358.30 | 147.050 | 485.050 | 0 | 0.00% |

---

## 4. Categorical Value Distributions

* **`breed`:** `Holstein` (452), `Simmental` (384), `Limuzin` (335), `Angus` (299), `Hereford` (283), `Jersey` (247)
* **`sex`:** `Male` (1,121), `Female` (879)
* **`ration_type`:** `standard` (1,024), `high_energy` (607), `high_protein` (369)
* **`early_health_score`:** `4` (704), `5` (507), `3` (484), `2` (196), `1` (109)
* **`disease_history_first_3m`:** `0` (1,507), `1` (493)

---

## 5. Preprocessing & Feature Engineering Output

* **Cleaned & engineered dataset:** `outputs/livestock_growth_cleaned.csv` (`2,000` rows × `20` columns)
  * Engineered columns: `gain_0_to_3m_kg`, `gain_3_to_6m_kg`, `gain_6_to_12m_kg`, `total_gain_12m_kg`, `adg_12m_kg_day`
* **ML-ready train/test split (leakage-safe):**
  * Stratified `80/20` split by `breed` prior to fitting `StandardScaler` and `OneHotEncoder`
  * Train split shape: `(1600, 21)` | Test split shape: `(400, 21)`

---

## 6. Group Summaries

### By Breed

| Breed | Mean Birth Weight (kg) | Mean 12m Weight (kg) | Mean ADG (kg/day) |
| :--- | ---: | ---: | ---: |
| `Limuzin` | 38.064 | 347.463 | 0.848 |
| `Simmental` | 38.126 | 341.601 | 0.831 |
| `Hereford` | 35.944 | 319.590 | 0.777 |
| `Holstein` | 37.056 | 310.919 | 0.750 |
| `Angus` | 35.013 | 310.681 | 0.755 |
| `Jersey` | 31.228 | 255.882 | 0.615 |

### By Ration Type

| Ration Type | Mean DMI (kg/day) | Mean 12m Weight (kg) | Mean ADG (kg/day) |
| :--- | ---: | ---: | ---: |
| `high_energy` | 5.071 | 346.516 | 0.850 |
| `high_protein` | 4.539 | 319.888 | 0.777 |
| `standard` | 4.228 | 299.099 | 0.720 |

### By Early Disease History (`disease_history_first_3m`)

| Disease History (0–3m) | Mean 3m Weight (kg) | Mean 6m Weight (kg) | Mean 12m Weight (kg) |
| :--- | ---: | ---: | ---: |
| `0` (No Disease) | 104.916 | 197.421 | 332.963 |
| `1` (Had Disease) | 91.761 | 163.320 | 269.526 |

---

## 7. Visualizations

### Numeric Feature Distributions
![Distributions of Continuous Features](outputs/02_numeric_distributions.png)

### Outlier Boxplots (IQR)
![Outlier Detection via IQR Boxplots](outputs/03_outlier_boxplots.png)

### Categorical & Group Comparisons
![Group Comparisons: Breed, Sex, Ration, Health & Disease Impact](outputs/04_categorical_and_growth_by_group.png)

### Longitudinal Growth Curves & Feed Intake Relationship
![Longitudinal Growth Curves & Feed Intake Relationship](outputs/05_growth_trajectory_and_relationships.png)

### Correlation Heatmap
![Correlation Matrix of Physical, Health & Growth Features](outputs/06_correlation_heatmap.png)
