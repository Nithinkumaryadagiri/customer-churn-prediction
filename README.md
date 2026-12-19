# Customer Churn Prediction
Learning project (synthetic data): predict which telecom/subscription customers will churn, a top industry use case for retention teams.
## Run
```bash
python3 demo.py
python3 -m unittest discover -s tests -v
```
No dependencies, Python 3.10+ standard library only.
## What it does
- Generates synthetic customers (tenure, charges, support tickets, usage, contract type)
- Logistic regression from scratch (standardisation + gradient descent)
- Accuracy / precision / recall / F1, confusion counts, risk bands (low/medium/high)
## Learning notes
- Churn is imbalanced, so accuracy alone misleads; precision/recall/F1 matter. Recall = catching churners, precision = not wasting retention offers.
- Standardise features before gradient descent or large-scale features dominate.
- Weight signs should make business sense: tickets/month-to-month increase risk, tenure/usage decrease it. Always sanity-check.
- In production: add real CRM/billing features, calibrate threshold by retention-offer cost, monitor drift (see ml-model-monitoring project).
## Structure
`src/churn.py` model+data · `demo.py` · `tests/test_churn.py`
