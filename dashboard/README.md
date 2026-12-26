# Tableau dashboards

Three interactive dashboards for exploring churn, comparing customer segments and testing retention decisions.

![Churn Overview](../visualizations/06_dashboard_1_overview.png)

## The three dashboards

1. **Churn Overview** *(observed data)*: customers, churned customers, churn rate and monthly charges lost, with churn by contract, tenure and internet type. Five filters (contract, internet type, tenure, age group and customer status) apply to every KPI and chart.
2. **Customer Segmentation** *(observed data)*: churn, lost charges and profile of the seven segments, contract by tenure, and support add-ons. Clicking a bar in the churn rate chart filters the other charts, and clicking it again resets them.
3. **Predictive & Business Insights:** model comparison, observed outcome by predicted risk band, the ten most important features, risk-weighted charges of current customers, and a retention scenario. Section headings separate model evaluation, estimates and the hypothetical scenario.

The tab **All Features** has the complete feature ranking.

**Colours** have the same meaning everywhere: orange is observed churn and losses, blue is the model, green is a hypothetical gain, and grey is context.

**Scenario parameters.** Contact cost, effectiveness, horizon and margin can be changed on dashboard 3. The calculated field `Contact` selects every customer whose expected benefit is larger than the contact cost, and the number of contacts, cost, benefit and net value follow from it.

**Predicted risk.** Every churn probability comes from a model that never saw that customer: *held-out* scores for test customers and *out-of-fold* scores for training customers. The scenario and the risk-band charts use held-out customers only.

[data_dictionary.md](data_dictionary.md) lists every field, all 11 KPI formulas and their comparison with the notebook results.

## Open the dashboards

You need Tableau Desktop or the free Tableau Desktop Public Edition.

1. Set up the project and get the dataset, as described in the main [README](../README.md#getting-started). `run_all.py` also prepares the Tableau data. To refresh only that, run:

   ```bash
   .venv/bin/python scripts/build_dashboard.py              # Linux
   .\.venv\Scripts\python.exe scripts\build_dashboard.py    # Windows
   ```

2. Open `telco_churn_dashboard.twbx`. The dashboards are 1880 × 1010 pixels and look best in Presentation Mode (F7) on a full HD screen.

| File | Content |
|---|---|
| `telco_churn_dashboard.twb` | The workbook: design, calculated fields, filters, actions and parameters. No customer data |
| `data_dictionary.md` | Fields, KPI formulas and comparison with the notebooks |
| `data/` | Data files and extracts (`.csv` and `.hyper`), created by the script |
| `telco_churn_dashboard.twbx` | Workbook and data in one file, created by the script |

The last two contain customer-level data and are therefore not part of the repository.

## Update the dashboards

The workbook is maintained in Tableau Desktop. The Python scripts read it and never change its design.

- **New data:** close the workbook in Tableau and run `scripts/build_dashboard.py`. It replaces the data files, checks the KPIs and packages the current workbook. The percentages in the text cards are fixed text; the tests report any that no longer match the results.
- **New design:** open `telco_churn_dashboard.twb`, edit it and choose **File > Save**. In the Public Edition, Ctrl+S publishes to Tableau Public instead, which would share the customer-level data.
- **After saving:** Tableau stores full local paths and hashed author and computer IDs in the file. Run `scripts/clean_workbook.py` to restore the relative paths and remove the IDs, then `scripts/build_dashboard.py --reuse-scores` to package the workbook again, and `python -m pytest` to check it.

## Compatibility and expected values

The workbook uses format version 18.1 and was checked with Tableau Desktop Public Edition 2026.3.3 on Windows 11. Other versions and macOS were not checked.

- Dashboard 1, with no filter, should read **7,043**, **1,869**, **26.5%**, **$139,131** and **30.5%**. Without month-to-month contracts, the KPIs should read 3,433, 214, 6.2%, $18,284 and 8.3%.
- Dashboard 3, with the default assumptions, should read **345** customers, **$13,800** cost, **$24,423** benefit and **$10,623** net value. With a contact cost of $35, it should read 388, $13,580, $26,512 and $12,932.
