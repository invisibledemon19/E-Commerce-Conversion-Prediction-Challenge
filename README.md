# E-Commerce Conversion Prediction Challenge

[![Summer Analytics 2026](https://img.shields.io/badge/Summer%20Analytics-2026-blue.svg)](https://github.com/invisibledemon19/E-Commerce-Conversion-Prediction-Challenge)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Latest-orange.svg)](https://scikit-learn.org/)
[![F1-Score](https://img.shields.io/badge/F1--Score-0.57002-brightgreen.svg)](#model-performance-summary)

This repository contains the complete, reproducible machine learning pipeline and methodology for the **E-Commerce Conversion Prediction Challenge** (Summer Analytics 2026 — Mini-Hackathon Week 2), organized by the **Consulting & Analytics Club, IIT Guwahati**.

---

## 📌 Challenge Overview

The objective of this challenge is to build a predictive classification model that determines whether an e-commerce website visitor will convert (`Converted = 1`) or not (`Converted = 0`) based on their browsing behavior, demographic profile, and site interaction metrics.

* **Primary Evaluation Metric:** F1-Score on the hidden labels of the private test set (`private_test.csv`).
* **Generalization Strategy:** 5-Fold Stratified Cross-Validation on the combined labeled dataset (Train + Public Test).

---

## 📁 Repository Structure

```tree
E-Commerce Conversion Prediction Challenge/
│
├── .gitignore                      # Python and Jupyter file exclusions
├── HackerEarth Hackathon8fc332d.pdf # Official challenge description and rules
├── notebook.ipynb                  # Complete pipeline (data prep, CV, ensembling, and prediction)
├── report.pdf                      # One-page methodology and performance summary
│
├── train.csv                       # Labeled training dataset (10,000 samples)
├── public_test.csv                 # Labeled public validation dataset (3,000 samples)
├── private_test.csv                # Unlabeled test dataset (3,000 samples)
├── submission.csv                  # Generated predictions for private_test.csv
└── README.md                       # Repository documentation (this file)
```

---

## 📊 Dataset Features

The dataset comprises anonymized user-level observations with the following variables:

| Column Name | Type | Description |
| :--- | :---: | :--- |
| **User_ID** | Categorical | Unique record identifier |
| **Age** | Numerical | Age of the user (contains missing values) |
| **Income** | Numerical | Estimated annual income of the user (contains missing values) |
| **City_Tier** | Categorical | City classification tier |
| **Device_Type** | Categorical | Category of device used (e.g., Desktop, Mobile, Tablet) |
| **Traffic_Source** | Categorical | Acquisition source (e.g., Search, Direct, Social) |
| **Pages_Viewed** | Numerical | Number of pages viewed in the current session |
| **Products_Viewed** | Numerical | Number of products viewed in the current session |
| **Time_On_Site** | Numerical | Session duration in seconds (contains outliers and missing values) |
| **Previous_Purchases** | Numerical | Historical purchases made by the user |
| **Discount_Seen** | Binary | Whether the user was shown a discount |
| **Browser_Version** | Categorical | Browser version identifier (high-cardinality) |
| **Campaign_Code** | Categorical | Campaign identifier (high-cardinality) |
| **Converted** | Binary | **Target Variable** (1 = Converted, 0 = Not Converted) |

---

## 🛠️ Methodology & Pipeline

The pipeline is split into five distinct logical phases, implemented in [`notebook.ipynb`](file:///c:/Users/sajal/OneDrive/Desktop/E-Commerce%20Conversion%20Prediction%20Challenge/notebook.ipynb):

### 1. Data Preprocessing

* **Missing Value Imputation:** Features like `Age`, `Income`, and `Time_On_Site` contain missing values. Instead of simple imputation, binary indicator variables (e.g., `Income_is_missing`) were created to preserve the missingness pattern, followed by **median imputation**.
* **Skewness & Outlier Treatment:** `Time_On_Site` exhibits a highly skewed distribution with long-tail outliers. We stabilized variance by applying a logarithmic transformation:
  $$\text{Log\_Time\_On\_Site} = \log(1 + \text{Time\_On\_Site})$$

### 2. Feature Engineering

Domain-specific interaction features were engineered to capture deeper user intent:

* **Time per Page:** Average duration spent per page.
  $$\text{Time\_Per\_Page} = \frac{\text{Time\_On\_Site}}{\text{Pages\_Viewed}}$$
* **Products to Pages Ratio:** Ratio of product views relative to total page views.
  $$\text{Products\_to\_Pages} = \frac{\text{Products\_Viewed}}{\text{Pages\_Viewed}}$$
* **Total Interactions:** Cumulative page and product interactions.
  $$\text{Total\_Interactions} = \text{Pages\_Viewed} + \text{Products\_Viewed}$$

### 3. Categorical Variable Encoding

* **One-Hot Encoding:** Applied to nominal/low-cardinality variables (`Device_Type`, `Traffic_Source`, `City_Tier`).
* **Frequency Encoding:** Applied to high-cardinality categorical variables (`Campaign_Code`, `Browser_Version`) to map categories to their total counts across the combined dataset. This prevents tree-based estimators from overfitting to rare levels.

### 4. Overfitting Mitigation (Feature Selection)

High cardinality in `Campaign_Code` posed a severe overfitting threat to linear and neural models.

* **Tree-based models** (HistGradientBoosting, Random Forest, Extra Trees) were trained on **all features** (including `Campaign_Code_Freq`).
* **Linear and Neural models** (Logistic Regression, MLPClassifier) were trained on **all features excluding Campaign Code** to ensure proper regularization. Standard scaling was also applied to numerical columns.

### 5. Blending & Threshold Optimization

Due to target class imbalance (~30% positive conversion rate), the default probability threshold of $0.5$ results in sub-optimal F1 Scores. We tuned the decision threshold and ensembled the classifiers using grid search on the Out-Of-Fold (OOF) validation predictions.

---

## Model Performance Summary

A 5-Fold Stratified Cross-Validation was performed on the merged labeled set (13,000 samples). Below is the performance summary of individual classifiers and the final hybrid ensemble:

| Model / Ensemble Blend | Features Used | Optimal Threshold | 5-Fold OOF F1-Score |
| :--- | :--- | :---: | :---: |
| **HistGradientBoosting (HGB)** | All Features | 0.27 | 0.56212 |
| **Random Forest (RF)** | All Features (Imputed) | 0.30 | 0.55735 |
| **Extra Trees (ET)** | All Features (Imputed) | 0.26 | 0.54912 |
| **Logistic Regression (LR)** | No Campaign Code (Scaled/Imputed) | 0.28 | **0.56747** |
| **MLPClassifier (MLP)** | No Campaign Code (Scaled/Imputed) | 0.25 | 0.56033 |
| **Hybrid Ensemble Blend** | **Weighted Average (0, 2, 1, 2, 2)** | **0.26** | **0.57002** |

### Final Blending Equation:

$$\text{Blend Probs} = \frac{2 \times P_{\text{RF}} + 1 \times P_{\text{ET}} + 2 \times P_{\text{LR}} + 2 \times P_{\text{MLP}}}{7}$$
*An instance is predicted as converted (`1`) if $\text{Blend Probs} \ge 0.26$.*

---

## 🚀 How to Reproduce Predictions

Follow these instructions to set up the environment and run the pipeline:

### Prerequisite: Set up Virtual Environment

Ensure you have Python 3.10+ installed. In the root directory:

```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# Install required dependencies
pip install pandas numpy scikit-learn pypdf jupyter
```

### Run the Pipeline

You can run the notebook using Jupyter:

```bash
# Start Jupyter
jupyter notebook notebook.ipynb
```

Select "Run All Cells" in the Jupyter interface. This will:

1. Preprocess and engineer features for all sets.
2. Conduct 5-fold cross-validation and output metrics.
3. Train the final ensemble on all 13,000 labeled instances.
4. Generate predictions on `private_test.csv` and export them to `submission.csv`.

---

## 🏆 Project Delivery Details

Organized by: **Consulting & Analytics Club, IIT Guwahati**
Academic Term: **Summer Analytics 2026**
Target Metric: **F1-Score**
Submission File: `submission.csv` (contains `User_ID` and `Converted`)
Methodology Report: `report.pdf`
Notebook Pipeline: `notebook.ipynb`
