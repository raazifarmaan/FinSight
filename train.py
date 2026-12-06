import json, joblib, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier

df = pd.read_csv("data/transactions.csv")
df = pd.get_dummies(df, columns=["merchant_category"])          # preprocessing
df["night"] = (df.hour < 6).astype(int)                         # feature engineering
df["amount_per_txn"] = df.amount / (df.txn_last_24h + 1)
X, y = df.drop(columns="is_fraud"), df.is_fraud
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                      scale_pos_weight=(ytr == 0).sum() / max((ytr == 1).sum(), 1), eval_metric="logloss")
model.fit(Xtr, ytr)
pred, proba = model.predict(Xte), model.predict_proba(Xte)[:, 1]
print(classification_report(yte, pred))
print("ROC-AUC:", roc_auc_score(yte, proba))

joblib.dump({"model": model, "columns": list(X.columns)}, "models/xgb_model.joblib")
json.dump({"roc_auc": float(roc_auc_score(yte, proba)),
           "confusion_matrix": confusion_matrix(yte, pred).tolist(),
           "feature_importance": dict(zip(X.columns, map(float, model.feature_importances_)))},
          open("models/metrics.json", "w"), indent=2)
