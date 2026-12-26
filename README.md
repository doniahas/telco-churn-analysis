# Telco Customer Churn Analysis

**Which telecom services and customer characteristics are most strongly associated with churn, and what can a company do with that knowledge?**

An end-to-end churn analysis of 7,043 customers. Python covers the statistics, predictive models, customer segments and business impact, and three interactive Tableau dashboards present the results.

**[Research report (PDF, 25 pages)](reports/telco_customer_churn_final_report.pdf)** · [Notebooks](notebooks/) · [Tableau dashboards](#interactive-tableau-dashboards) · [Getting started](#getting-started)

**Tools:** Python, pandas, scikit-learn, XGBoost, statsmodels, SciPy, Matplotlib, Jupyter, pytest, Tableau

| | |
|---|---|
| **26.5%** | of customers churned |
| **45.8% → 2.5%** | churn on month-to-month against two-year contracts |
| **27% → 69%** | fiber customers on monthly contracts are 27% of customers, but 69% of the monthly charges lost to churn |
| **0.913** | ROC AUC of the final model on held-out customers |

![Churn rate by contract and internet type](visualizations/01_contract_by_internet.png)

## Research objectives

1. Describe how churn is distributed across customers and services.
2. Measure which associations are reliable, how strong they are, and what remains after adjustment.
3. Recognise churners using only information that would be available before the outcome.
4. Turn the results into customer segments and retention decisions.

## Dataset

The analysis uses the [Telco customer churn (11.1.3+)](https://www.kaggle.com/datasets/alfathterry/telco-customer-churn-11-1-3) dataset from Kaggle, which is based on an IBM sample dataset. It describes 7,043 customers of a **fictional** Californian telecom company at the end of one quarter. Its 50 columns cover demographics, services, billing and churn. The widely used Telco file with 21 columns has a different structure and does not work here.

The raw data is not part of this repository. There are two ways to get it:

- **Script:** `scripts/get_dataset.py` downloads the file, verifies its checksum and saves it as `telco.csv` in the project folder (see [Getting started](#getting-started)).
- **Manual download:** download the dataset from Kaggle and place `telco.csv` in the project folder, next to this README. `python -m telco_churn.data` then checks that it is the right file.

## Methodology

| Step | Approach |
|---|---|
| Data validation | Checksum, column types, allowed values and consistency rules |
| Feature policy | Every column is classified as approved, leaking, uncertain or descriptive; tests enforce it |
| Inference | Bootstrap, chi-square and Mann–Whitney tests, Holm correction, effect sizes, adjusted logistic regression |
| Modelling | Pipelines, nested cross-validation, a stated selection rule, final evaluation on held-out customers |
| Explainability | Permutation importance and SHAP values |
| Segmentation | Rule-based segments compared with K-Means clusters |
| Business impact | Observed revenue exposure and hypothetical retention scenarios, kept strictly apart |

## Statistical findings

- **Contract and tenure** have the strongest associations with churn (Cramér's V 0.45 and Cliff's delta −0.48), followed by internet type, online security and tech support. Nine of eleven tested associations are significant after Holm's correction.
- **Contract stays important after adjustment.** If every customer had a monthly contract, the model would expect 33.5% churn, against 6.9% with two-year contracts.
- **Price is not a simple explanation.** Churners pay more overall, but *less* than retained customers with the same fiber or DSL service.
- **Phone service** shows no clear overall association. Churn is 26.7% with and 24.9% without it, and the 95% interval for the difference is −1.7 to +5.2 points. This is a lack of evidence, not proof of no difference.
- **Referrals** are strongly related too, but in an odd way: customers with exactly one referral churn the most. The data does not explain why.

![Median monthly charge of retained and churned customers](visualizations/01_monthly_charge_reversal.png)

## Machine learning evaluation

Five models were tuned with nested cross-validation on training customers. The table shows them on 1,409 held-out customers.

| Model | ROC AUC | Average precision | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.500 | 0.265 | 0.000 | 0.000 | 0.000 | 0.735 |
| Logistic regression | 0.901 | 0.763 | 0.669 | 0.714 | 0.691 | 0.830 |
| kNN | 0.875 | 0.716 | 0.636 | 0.687 | 0.661 | 0.813 |
| Random forest | 0.906 | 0.778 | 0.698 | 0.741 | 0.719 | 0.846 |
| **XGBoost (selected)** | **0.913** | **0.790** | **0.673** | **0.775** | **0.720** | **0.840** |

The 95% interval of the selected model's ROC AUC is 0.898 to 0.929. Its probabilities are well calibrated, and it scores at chance level when the labels are shuffled (a negative control). Its lead over simpler models is small.

No modelling decision used held-out results, but the held-out customers were evaluated twice: an XGBoost configuration with random row and column sampling (ROC AUC 0.915) gave different results on Windows and Linux. It was replaced by one without sampling, judged on training customers only. The table shows the second evaluation (0.913).

### Experiment: does feature availability matter?

Two columns almost reveal the outcome: `Churn Score`, the output of another churn model, and `Satisfaction Score`, where every customer who scored 1–2 churned and nobody who scored 4–5 did. An experiment with a simple kNN model measures what they do to the results:

| Simple kNN model | Accuracy | Valid prediction? |
|---|---:|---|
| With both scores | 93.5% | **No:** it reads the outcome from the features |
| Without them | 76.4% | Yes |
| Always predicting "no churn" | 71.6% | Reference |

Both columns are excluded from the five models above. The experiment uses its own random split, so its reference (71.6%) differs from the baseline in the previous table (73.5%).

## Explainability

SHAP values and permutation importance agree: the model relies most on contract, referrals and tenure. The model learned the same patterns that the statistical analysis found. Importance describes the model, not the causes of churn.

![Most important features](visualizations/03_feature_importance.png)

## Customer segmentation

Seven segments follow from contract, internet type and tenure. They separate churn better than K-Means clusters do, and anyone can assign them without a model.

![Seven customer segments](visualizations/04_segment_profiles.png)

## Business insights

- **Observed:** churned customers had been paying $139,131 a month, 30.5% of all monthly charges.
- **Hypothetical:** with a $40 contact that retains 20% of churners, contacting all held-out customers would *lose* $22,943. Contacting only those whose expected benefit exceeds the cost would gain $10,623.
- **What decides the result** is the assumed effectiveness, which only an experiment can measure. A small randomised trial among fiber customers on monthly contracts is the sensible first step.

## Interactive Tableau dashboards

Three interactive dashboards turn the analysis into a tool for exploring churn, comparing customer segments and testing retention decisions.

![Dashboard 1: Churn Overview](visualizations/06_dashboard_1_overview.png)

| Customer Segmentation | Predictive & Business Insights |
|---|---|
| ![Dashboard 2](visualizations/06_dashboard_2_segmentation.png) | ![Dashboard 3](visualizations/06_dashboard_3_predictive.png) |

| Dashboard | Question | Interaction |
|---|---|---|
| **Churn Overview** | Who churned, and what were they paying? | Five filters that update every KPI and chart |
| **Customer Segmentation** | In which of the seven segments does churn concentrate? | A click on a segment filters the other charts |
| **Predictive & Business Insights** | Whom would the model flag, and would contacting them pay off? | Four adjustable parameters: contact cost, effectiveness, horizon and margin |

- **KPIs and calculated fields.** Eleven KPIs cover churn, charges lost, predicted risk and the retention scenario. They are calculated fields in the workbook. When a parameter changes, Tableau selects the customers worth contacting again and recalculates cost, benefit and net value.
- **Python and Tableau.** Python prepares the data, adds each customer's segment and predicted churn probability, and exports Tableau extracts. The workbook is maintained in Tableau Desktop. Refreshing the data leaves its design unchanged and checks all 11 KPIs against the notebook results.

[dashboard/README.md](dashboard/README.md) explains how to open, use and update the dashboards.

## Limitations

- The company and its customers are fictional. The methods transfer to real data; the numbers do not.
- The data is observational: it shows associations, not causes.
- It is one snapshot. The model has not been shown to predict churn in advance.
- All customers were explored before the test set was defined, and the test set was evaluated twice.
- Business scenarios rest on assumed costs and effects. They are not savings.

## Getting started

You need Python 3.12 or 3.13.

**Windows PowerShell** (tested on Windows 11)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock-windows.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe scripts\get_dataset.py    # download and verify the dataset
.\.venv\Scripts\python.exe scripts\run_all.py        # rebuild all results (10 to 20 minutes)
```

**Linux** (tested on Ubuntu 24.04, needs `python3-venv` or `uv`)

```bash
bash scripts/setup_linux.sh                    # create .venv and run the tests
.venv/bin/python scripts/get_dataset.py        # download and verify the dataset
.venv/bin/python scripts/run_all.py            # rebuild all results (10 to 20 minutes)
```

`run_all.py` checks the dataset, runs the five notebooks, refreshes the Tableau data and runs the tests. To explore the notebooks interactively, start `python -m jupyterlab` in the same environment.

**Reproducibility.** Seeds and package versions are fixed, and the results are the same on Windows and Linux. The figures use a system font, so the image files can differ slightly.

**Tests.** `python -m pytest` covers data validation, leakage prevention, train/test separation, statistics, segments, business metrics and the Tableau workbook, and checks that the numbers in this README match the computed results. Most tests use synthetic customers and run without the dataset.

## Repository structure

```text
├── notebooks/          Analysis in five steps, 01 to 05
├── reports/            Research report (PDF) and saved results (JSON)
├── visualizations/     Figures and dashboard screenshots
├── dashboard/          Tableau workbook and data dictionary
├── src/telco_churn/    Shared Python code
├── scripts/            Setup, dataset download, rebuild and Tableau data refresh
└── tests/              Automated tests
```
