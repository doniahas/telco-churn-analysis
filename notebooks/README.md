# Notebooks

The analysis in five steps, to be read in order. Each notebook saves its figures to `visualizations/` and its key numbers to `reports/results/`.

| Notebook | Question |
|---|---|
| `01_exploratory_analysis.ipynb` | Who churns, and which patterns mislead at first sight? |
| `02_statistical_inference.ipynb` | Which associations are reliable, how strong are they, and what remains after adjustment? |
| `03_churn_modelling.ipynb` | Which features may a model use, and how well can churners be recognised? |
| `04_segmentation.ipynb` | Which simple customer groups matter, and do clusters add anything? |
| `05_business_impact.ipynb` | What did churn represent in revenue, and when would a retention campaign pay off? |

Notebook 05 uses the model chosen in notebook 03. `python scripts/run_all.py` runs all of them in the right order.
