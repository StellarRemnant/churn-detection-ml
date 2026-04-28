# EverGift — Customer Churn Predictor

A machine learning system that predicts customer churn for EverGift, built on a Gradient Boosting classifier with a Flask web interface for single and batch predictions.

---

## Project Structure

```
projet_ml_retail/
│
├── data/
│   ├── raw/                    # raw.xlsx (source data)
│   ├── processed/              # processed.xlsx (after cleaning)
│   └── train_test/             # train.xlsx / test.xlsx
│
├── models/
│   └── churn_model.pkl         # trained pipeline (joblib)
│
├── notebooks/
│   ├── clean.ipynb             # data cleaning & encoding
│   ├── exploration.ipynb       # EDA
│   ├── feature_selection.ipynb # VIF, correlation, selection
│   ├── split.ipynb             # train/test split
│   ├── model_comparison.ipynb  # baseline + Optuna tuning
│   └── evaluation.ipynb        # final evaluation & plots
│
├── src/
│   ├── utils.py                # shared helpers
│   ├── preprocessing.py        # full preprocessing script
│   ├── train_model.py          # training + Optuna + save model
│   └── predict.py              # CLI prediction script
│
├── app/
│   ├── app.py                  # Flask API
│   └── templates/
│       └── index.html          # web UI
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Quickstart

### 1. Clone the repository

```bash
git clone https://github.com/your-username/projet_ml_retail.git
cd projet_ml_retail
```

### 2. Create and activate a virtual environment

```bash
# Create
python -m venv venv

# Activate — macOS/Linux
source venv/bin/activate

# Activate — Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Reproducing the Pipeline

Run these steps in order from the `src/` directory:

```bash
# 1. Clean and encode the raw data
python preprocessing.py

# 2. Split into train / test sets
#    (or run notebooks/split.ipynb)

# 3. Train the model (runs Optuna tuning, saves to models/)
python train_model.py
```

Alternatively, each step has a corresponding notebook in `notebooks/` if you prefer an interactive walkthrough.

---

## Running the Web App

```bash
cd app
python app.py
```

Then open [http://localhost:5000](http://localhost:5000) in your browser.

The app supports:
- **Single prediction** — fill in the 6 features and get an instant churn probability
- **Batch prediction** — upload a `.csv` or `.xlsx` file and download the results enriched with `Churn_Prediction` and `Churn_Probability` columns

---

## CLI Prediction

```bash
cd src
python predict.py <FavoriteSeason_Automne> <Frequency> <PreferredMonth> <FirstPurchaseDaysAgo> <TotalTransactions> <MonetaryTotal>

# Example
python predict.py 1 12 3 365 20 5000.0
```

---

## Model

| Detail | Value |
|---|---|
| Algorithm | Gradient Boosting Classifier |
| Tuning | Optuna (100 trials, maximizing ROC-AUC) |
| Resampling | SMOTE (training only, inside pipeline) |
| Scaler | RobustScaler |
| Imputer | Median imputation |
| CV strategy | Stratified 5-Fold |

**Test set performance:**

| Metric | Score |
|---|---|
| Accuracy | 0.9029 |
| ROC-AUC | 0.9674 |
| Recall (Churn) | 0.9107 |
| F1 (Churn) | 0.8618 |
| F2 (Churn) | 0.8905 |

### Features used

| Feature | Description |
|---|---|
| `FavoriteSeason_Automne` | Whether the customer's favourite season is Autumn (0/1) |
| `Frequency` | Number of purchase sessions |
| `PreferredMonth` | Month with the highest purchase activity (1–12) |
| `FirstPurchaseDaysAgo` | Days since first purchase |
| `TotalTransactions` | Total number of transactions |
| `MonetaryTotal` | Total amount spent (£) |

---

## Requirements

```
flask
joblib
pandas
numpy
scikit-learn
imbalanced-learn
xgboost
optuna
openpyxl
statsmodels
matplotlib
seaborn
ipaddress
```

Generate the pinned file with:

```bash
pip freeze > requirements.txt
```