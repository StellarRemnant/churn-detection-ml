import joblib
import pandas as pd
import sys
from utils import validate_input

selected_features = ['FavoriteSeason_Automne', 'Frequency', 'PreferredMonth', 
                     'FirstPurchaseDaysAgo', 'TotalTransactions', 'MonetaryTotal']

model = joblib.load("../models/churn_model.pkl")

def predict(vector):
    df    = pd.DataFrame([vector], columns=selected_features)
    pred  = model.predict(df)[0]
    proba = model.predict_proba(df)[0][1]
    return pred, proba

if __name__ == "__main__":
    # Usage: python predict.py 1 12 3 365 20 5000.0
    # Args : FavoriteSeason_Automne Frequency PreferredMonth FirstPurchaseDaysAgo TotalTransactions MonetaryTotal
    if len(sys.argv) != 7:
        print("Expected 6 values: FavoriteSeason_Automne Frequency PreferredMonth FirstPurchaseDaysAgo TotalTransactions MonetaryTotal")
        sys.exit(1)

    vector = [float(x) for x in sys.argv[1:]]

    if not validate_input(vector):
        sys.exit(1)

    pred, proba = predict(vector)
    print(f"Churn        : {'Yes' if pred == 1 else 'No'}")
    print(f"Probability  : {proba:.2%}")