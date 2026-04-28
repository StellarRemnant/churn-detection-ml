import joblib
import pandas as pd
import numpy as np
import math
from flask import Flask, request, render_template, jsonify
import io
import os

app = Flask(__name__)

MODEL_PATH = "../models/churn_model.pkl"
model = joblib.load(MODEL_PATH)

FEATURES = ["AvgDaysBetweenPurchases", "TotalTransactions", "FavoriteSeason_Automne", "FirstPurchaseDaysAgo"]
                                        

def sanitize(v):
    """Convert numpy types and NaN/Inf to JSON-safe Python types."""
    if hasattr(v, 'item'):
        v = v.item()
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v

@app.route('/')
def index():
    return render_template('index.html', features=FEATURES)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    try:
        input_df = pd.DataFrame([{f: float(data[f]) for f in FEATURES}])
        pred = int(model.predict(input_df)[0])
        proba = float(model.predict_proba(input_df)[0][1])
        return jsonify({
            'churn': pred,
            'label': 'Churn' if pred == 1 else 'No Churn',
            'probability': round(proba * 100, 1)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/predict_csv', methods=['POST'])
def predict_csv():
    try:
        file = request.files['file']
        filename = file.filename.lower()

        if filename.endswith('.csv'):
            df = pd.read_csv(file)
        elif filename.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(file)
        else:
            return jsonify({'error': 'Unsupported file type. Please upload a CSV or Excel file.'}), 400

        missing = [f for f in FEATURES if f not in df.columns]
        if missing:
            return jsonify({'error': f'Missing columns: {missing}'}), 400

        X = df[FEATURES]
        preds = model.predict(X)
        probas = model.predict_proba(X)[:, 1]

        df['Churn_Prediction'] = preds.astype(int)
        df['Churn_Probability'] = (probas * 100).round(1)

        summary = {
            'total': len(preds),
            'churned': int(preds.sum()),
            'not_churned': int((preds == 0).sum()),
            'churn_rate': round(float(preds.mean()) * 100, 1)
        }

        rows = [{k: sanitize(v) for k, v in row.items()} for row in df.to_dict(orient='records')]
        return jsonify({'rows': rows, 'summary': summary})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)
