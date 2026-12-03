# Healthcare Stroke Prediction — End-to-End Analytics & ML Pipeline in Microsoft Fabric

An end-to-end cloud analytics, business intelligence, and machine learning solution built on **Microsoft Fabric** using the Kaggle Healthcare Stroke Prediction dataset (`5,110` patient records, `12` attributes). This project unifies **Data Engineering (Lakehouse & OneLake)**, **Dimensional Modeling (T-SQL Views)**, **Business Intelligence (Direct Lake & Power BI)**, and **Data Science (PySpark & Scikit-Learn SVM)** within a single SaaS environment.

---

## Table of Contents
- [Architecture Overview](#architecture-overview)
- [Dataset & Key Findings](#dataset--key-findings)
- [Project Workflow](#project-workflow)
  - [1. Lakehouse Ingestion](#1-lakehouse-ingestion)
  - [2. SQL Star-Schema Modeling](#2-sql-star-schema-modeling)
  - [3. Direct Lake Semantic Model & DAX](#3-direct-lake-semantic-model--dax)
  - [4. Power BI Executive Dashboard](#4-power-bi-executive-dashboard)
  - [5. PySpark Notebook & SVM Classification](#5-pyspark-notebook--svm-classification)
- [Repository Structure](#repository-structure)
- [How to Reproduce](#how-to-reproduce)

---

## Architecture Overview

```text
[Raw CSV: healthcare-dataset-stroke-data.csv]
                     │
                     ▼
   [OneLake: Stroke Lakehouse (Delta Table)]
          │                         │
          ▼                         ▼
[SQL Analytics Endpoint]    [Fabric PySpark Notebook]
 (fact_stroke + 10 dim_*)    (Spark SQL -> Pandas -> SVM)
          │
          ▼
[Direct Lake Semantic Model]
  (Stroke_Prediction_Model)
          │
          ▼
[Power BI Executive Report]
 (Stroke_Prediction_Dashboard)
```

| Workload / Layer | Fabric Artifact | Description |
| :--- | :--- | :--- |
| **Workspace** | `MS-Fabric-End-to-End-Project` | Central Fabric workspace hosting all engineering, BI, and ML assets |
| **Storage Layer** | `Stroke` (Lakehouse) | OneLake Delta table (`healthcare-dataset-stroke-data`) serving as the single source of truth |
| **SQL Modeling** | `fact_stroke` + `10 dim_*` Views | Virtualized Star Schema in the SQL Analytics Endpoint (zero data duplication) |
| **Semantic Layer** | `Stroke_Prediction_Model` | Direct Lake on SQL semantic model with 10 active Many-to-One (`*:1`) relationships & DAX KPIs |
| **BI Reporting** | `Stroke_Prediction_Dashboard` | Interactive Power BI report tracking stroke rates across age, comorbidities, and lifestyle |
| **Machine Learning** | `stroke_notebook.ipynb` | PySpark SQL extraction, median BMI imputation, stratified split, and SVM classifier |

---

## Dataset & Key Findings

- **Source:** Kaggle Healthcare Stroke Prediction Dataset (`5,110` rows, `12` columns)
- **Target Variable:** `stroke` (`1` = Stroke, `0` = No Stroke)
- **Class Imbalance:** Only **4.87%** (`249` of `5,110` patients) experienced a stroke (`~19.5 : 1` negative-to-positive ratio)
- **Data Quality Handling:** `201` missing BMI values (`'N/A'`) were safely parsed using `TRY_CAST(bmi AS FLOAT)` in T-SQL (`bmi_key = 5` for Missing) and imputed via column median (`28.1`) in Python prior to SVM training
- **Clinical Highlights:**
  - Overall mean patient age is **43.23 years**, with stroke incidence accelerating sharply after **age 60**
  - Mean average glucose level is **106.15 mg/dL**, with diabetic cohorts (`> 125 mg/dL`) exhibiting substantially elevated stroke rates
  - Comorbidities (**hypertension** and **heart disease**) show multi-fold increases in stroke prevalence

---

## Project Workflow

### 1. Lakehouse Ingestion
1. Provisioned the `MS-Fabric-End-to-End-Project` workspace and created the **`Stroke`** Lakehouse.
2. Uploaded `healthcare-dataset-stroke-data.csv` to the Lakehouse `Files` directory.
3. Converted the raw CSV into a managed Delta table (`dbo.healthcare-dataset-stroke-data`) using **Load to Tables**.

### 2. SQL Star-Schema Modeling
Implemented a zero-copy star schema inside the **SQL Analytics Endpoint** using `CREATE OR ALTER VIEW` statements:

- **Fact View (`dbo.fact_stroke`):** Retains continuous clinical metrics (`age`, `avg_glucose_level`, `bmi`) alongside `id` and `10` surrogate foreign keys.
- **Dimension Views (`10` views):**
  - `dim_gender` (`1 = Male`, `2 = Female`, `3 = Other`)
  - `dim_hypertension` (`0 = No`, `1 = Yes`)
  - `dim_heart_disease` (`0 = No`, `1 = Yes`)
  - `dim_stroke` (`0 = No`, `1 = Yes`)
  - `dim_ever_married` (`0 = No`, `1 = Yes`)
  - `dim_work_type` (`1 = Self-employed`, `2 = Never_worked`, `3 = children`, `4 = Govt_job`, `5 = Private`)
  - `dim_residence_type` (`0 = Rural`, `1 = Urban`)
  - `dim_diabetes_status` (`1 = hypoglycemic <=80`, `2 = Normal 80–100`, `3 = Prediabetes 100–125`, `4 = Diabetic >125`)
  - `dim_bmi` (`1 = underweight <=18.5`, `2 = Normal Weight 18.5–24.9`, `3 = Overweight 24.9–29.9`, `4 = Obese >29.9`, `5 = Missing`)
  - `dim_smoking_status` (`1 = never smoked`, `2 = smokes`, `3 = formerly smoked`, `4 = Unknown`)

### 3. Direct Lake Semantic Model & DAX
Created **`Stroke_Prediction_Model`** in **Direct Lake on SQL** storage mode, linking all 10 dimension views to `fact_stroke` via active Many-to-One (`*:1`) single-direction relationships and defining core DAX KPIs on `fact_stroke`:

```dax
Total Patients = COUNTROWS('fact_stroke')
Stroke Cases = CALCULATE(COUNTROWS('fact_stroke'), 'fact_stroke'[stroke_key] = 1)
Non-Stroke Cases = CALCULATE(COUNTROWS('fact_stroke'), 'fact_stroke'[stroke_key] = 0)
Stroke Rate % = DIVIDE([Stroke Cases], [Total Patients], 0)
Avg Age = AVERAGE('fact_stroke'[age])
Avg Glucose Level = AVERAGE('fact_stroke'[avg_glucose_level])
Avg BMI = AVERAGE('fact_stroke'[bmi])
```

### 4. Power BI Executive Dashboard
Built and saved **`Stroke_Prediction_Dashboard`** connected to the Direct Lake semantic model:
- **Executive KPI Strip:** Total Patients (`5.11K`), Stroke Cases (`249`), Stroke Rate % (`4.87%`), Average Age (`43.23`), and Average Glucose Level (`106.15`).
- **Interactive Slicers:** Cross-filtering by `Gender`, `Residence Type`, `Marital Status`, and `Stroke Status`.
- **Analytical Visuals:**
  - *Line & Clustered Column Chart:* Patient volume vs. `Stroke Rate %` across age.
  - *Clustered Bar & Column Charts:* `Stroke Rate %` segmented by Hypertension, Heart Disease, Diabetes Status, and Smoking Status.
  - *Donut Chart:* Stroke distribution across employment sectors (`work_type`).

### 5. PySpark Notebook & SVM Classification
Attached a Fabric PySpark Notebook to the `Stroke` Lakehouse to extract encoded features via `spark.sql()`, impute missing `bmi` values with the median, and train a Support Vector Machine (`svm.SVC`) on an 80/20 stratified split (`4,088` train / `1,022` test records, `random_state=42`).

#### Baseline SVM Results (`svm.SVC()`)
| Class / Metric | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Class 0 (No Stroke)** | 0.95 | 1.00 | 0.97 | 972 |
| **Class 1 (Stroke)** | 0.00 | 0.00 | 0.00 | 50 |
| **Overall Accuracy** | — | — | **0.9511 (95.11%)** | **1,022** |
| **Macro Avg** | 0.48 | 0.50 | 0.49 | 1,022 |
| **Weighted Avg** | 0.90 | 0.95 | 0.93 | 1,022 |

**Confusion Matrix:**
```text
[[972   0]
 [ 50   0]]
```

> **Key Diagnostic Takeaway (Class-Imbalance Accuracy Paradox):** While the unscaled, unweighted baseline `SVC()` achieves **95.11% accuracy**, it predicts Class `0` for every test instance (`0%` sensitivity on actual stroke cases) due to the 19.5:1 class imbalance and unscaled continuous features (`avg_glucose_level`). Wrapping `StandardScaler()` with `SVC(kernel="rbf", class_weight="balanced", probability=True)` and tuning decision thresholds addresses minority-class recall and ROC-AUC.

---

## Repository Structure

```text
├── data/
│   └── healthcare-dataset-stroke-data.csv      # Raw Kaggle dataset (5,110 records)
├── sql/
│   └── stroke_star_schema_views.sql            # T-SQL definitions for fact_stroke & 10 dim_* views
├── notebooks/
│   └── stroke_notebook.ipynb                   # Fabric PySpark & Scikit-Learn SVM pipeline
├── powerbi/
│   └── Stroke_Prediction_Dashboard.pbix        # Power BI report connected to Direct Lake model
├── docs/
│   └── End_to_End_Stroke_Prediction_Microsoft_Fabric_Documentation.docx
└── README.md
```

---

## How to Reproduce

1. **Provision Fabric Assets:** Create a Microsoft Fabric workspace and a Lakehouse named `Stroke`.
2. **Ingest Data:** Upload `healthcare-dataset-stroke-data.csv` into `Files/` and load it into a managed Delta table (`healthcare-dataset-stroke-data`).
3. **Deploy SQL Views:** Open the Lakehouse **SQL Analytics Endpoint** and run the `CREATE OR ALTER VIEW` scripts in `sql/stroke_star_schema_views.sql` to create `fact_stroke` and the 10 `dim_*` views.
4. **Configure Semantic Model & Report:** Create a **Direct Lake on SQL** semantic model including `fact_stroke` and all `dim_*` views, link the 10 `*_key` relationships (`*:1`), add the DAX measures, and build/open the Power BI report.
5. **Run ML Notebook:** Import `notebooks/stroke_notebook.ipynb` into your workspace, attach the `Stroke` Lakehouse, and execute all cells to reproduce the preprocessing, stratified split, and SVM evaluation.