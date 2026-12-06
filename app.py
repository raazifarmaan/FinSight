import json, joblib, pandas as pd
from flask import Flask, jsonify, request, render_template

app = Flask(__name__)
bundle = joblib.load("models/xgb_model.joblib")
MODEL, COLS = bundle["model"], bundle["columns"]
CATS = ["grocery", "travel", "electronics", "dining", "online", "fuel"]

def featurize(d):
    row = pd.DataFrame([{
        "amount": d["amount"], "hour": d["hour"], "distance_from_home_km": d["distance_from_home_km"],
        "txn_last_24h": d["txn_last_24h"], "card_present": d["card_present"],
        **{f"merchant_category_{c}": int(d["merchant_category"] == c) for c in CATS}}])
    row["night"] = (row.hour < 6).astype(int)
    row["amount_per_txn"] = row.amount / (row.txn_last_24h + 1)
    return row.reindex(columns=COLS, fill_value=0)

@app.get("/")
def home():
    return render_template("dashboard.html")

@app.post("/api/predict")
def predict():
    p = float(MODEL.predict_proba(featurize(request.json))[0, 1])
    return jsonify(fraud_probability=round(p, 4),
                   risk="High" if p > 0.7 else "Medium" if p > 0.3 else "Low")

@app.get("/api/stats")
def stats():
    df = pd.read_csv("data/transactions.csv")
    return jsonify(
        fraud_rate=round(df.is_fraud.mean() * 100, 2), total=len(df), frauds=int(df.is_fraud.sum()),
        by_category=df.groupby("merchant_category").is_fraud.mean().mul(100).round(2).to_dict(),
        by_hour=df.groupby("hour").is_fraud.sum().to_dict(),
        metrics=json.load(open("models/metrics.json")))

if __name__ == "__main__":
    app.run(debug=True, port=5001)
