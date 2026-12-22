# Real Estate Analytics System

A data analysis and machine learning project for Egyptian
real estate listings, featuring an interactive Streamlit dashboard.

## Project Objectives

- Data cleaning and preprocessing.
- Outlier detection and descriptive analysis.
- Exploratory data analysis.
- Feature engineering and price prediction.
- Probability and hypothesis testing.
- Principal Component Analysis (PCA).
- Interactive dashboard and final integration.

## Dataset

- Cleaned listings: 37,445
- Final listings: 37,364
- Sale listings: 18,568
- Rent listings: 18,796
- Dataset features: 40

## Model Performance

The regression model predicts property sale prices in EGP.

| Metric | Result |
|---|---|
| R2 Score | 0.6503 |
| MAE | 5.03 million EGP |
| RMSE | 10.17 million EGP |
| Test Samples | 3,701 |

## PCA Results

| Metric | Result |
|---|---|
| Original Features | 27 |
| Selected Components | 13 |
| Retained Variance | 81.05% |
| Dimensionality Reduction | 51.85% |

## Team Contributions

| Member | Responsibility |
|---|---|
| Sama | Data Collection and Preprocessing |
| Salma | Outliers and Descriptive Analysis |
| Mariam | EDA and Regression Evaluation |
| Moaz | Feature Engineering and Regression |
| Adham | Probability and Hypothesis Testing |
| Zeyad | PCA Implementation |
| Youssef | PCA Evaluation and Visualization |
| Ahmed | GUI and Final Integration |

## Installation

Python 3.13 is recommended.

Clone the repository:

```bash
git clone https://github.com/Samaali1-9/real-estate-data-analysis.git
cd real-estate-data-analysis
```

The integrated application is currently maintained on the ahmed branch.

```bash
git switch ahmed
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the Application

```bash
python -m streamlit run app.py
```

## Dashboard Pages

1. Overview
2. Data Explorer
3. Descriptive Analysis
4. EDA Analysis
5. Price Prediction
6. Statistical Analysis
7. PCA Analysis
8. About Project

## Model Integration Test

```bash
python testing/test_model_evaluation.py
```

## Limitations

- The regression model predicts sale prices only.
- Prices are advertised asking prices.
- Some property areas are unknown.
- Predictions are estimates, not exact valuations.
- Dataset coverage differs across locations.
- A verified urban/rural classification is unavailable.
- The alternative geographic hypothesis test requires instructor approval.

## Technologies

Python, Pandas, NumPy, SciPy, Scikit-learn, Matplotlib,
Seaborn, Plotly, Streamlit, Jupyter Notebook and GitHub.
