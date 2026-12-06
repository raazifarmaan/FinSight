# FinSight - Machine Learning-Based Fraud Detection

End-to-end pipeline that flags anomalous financial transactions with XGBoost, plus an interactive dashboard to visualize fraud activity and assess risk.

**Tech:** Pandas, Scikit-learn, XGBoost, Flask, Chart.js

## Pipeline
1. `generate_data.py` - creates a synthetic, imbalanced transactions dataset (or use the Kaggle credit-card fraud dataset).
2. `train.py` - preprocessing (one-hot encoding), feature engineering (night flag, amount per txn), XGBoost with class-imbalance weighting, evaluation (precision/recall, ROC-AUC, confusion matrix).
3. `app.py` - Flask API + dashboard.

## Run
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python generate_data.py
python train.py
python app.py                                      # http://localhost:5001
```

## API
- `GET /api/stats` - fraud rate, charts data, model metrics
- `POST /api/predict` - JSON transaction -> fraud probability and risk level

## Results
Paste your `train.py` output (ROC-AUC, precision/recall) and a dashboard screenshot here.

## Future work
SHAP explanations, SMOTE, real dataset, Docker deployment.
