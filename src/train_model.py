import joblib
import os
import pandas as pd
import optuna
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score, fbeta_score, make_scorer
optuna.logging.set_verbosity(optuna.logging.WARNING)

selected_features = ["AvgDaysBetweenPurchases", "TotalTransactions", "FavoriteSeason_Automne", "FirstPurchaseDaysAgo"]
                                        

# ── Load data ─────────────────────────────────────────────────────────────────
X_train = pd.read_excel("../data/train_test/train.xlsx")
X_test  = pd.read_excel("../data/train_test/test.xlsx")

y_train = X_train.pop("Churn")
y_test  = X_test.pop("Churn")

X_train_sel = X_train[selected_features]
X_test_sel  = X_test[selected_features]

# ── Pipeline ──────────────────────────────────────────────────────────────────
def make_pipeline(clf):
    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler())        
        ]), selected_features)
    ], remainder="drop")

    return Pipeline([
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=42)),    
        ("clf", clf),
    ])

CV      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
SCORING = {"accuracy": "accuracy", "recall": "recall", "roc_auc": "roc_auc",
           "f1": "f1", "precision": "precision", "f2": make_scorer(fbeta_score, beta=2)}

# ── Optuna tuning for roc_auc ────────────────────────────────────
print("=" * 55)
print("  OPTUNA TUNING (Gradient Boosting, 100 trials)")
print("=" * 55)

def objective(trial):
    clf = GradientBoostingClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 500),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        max_depth=trial.suggest_int("max_depth", 2, 6),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
        max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        random_state=42
    )
    pipe = make_pipeline(clf)
    scores = cross_val_score(pipe, X_train_sel, y_train, cv=CV, scoring="roc_auc", n_jobs=1)
    return scores.mean()

sampler = optuna.samplers.TPESampler(seed=42)
study   = optuna.create_study(direction="maximize", sampler=sampler)
study.optimize(objective, n_trials=100)

best_params = study.best_params
print(f"\n  Best roc_auc : {study.best_value:.4f}")
print(f"  Best params  : {best_params}")

# ── CV evaluation with best params ───────────────────────────────────────────
print("\n" + "=" * 55)
print("  CV RESULTS (Gradient Boosting)")
print("=" * 55)

clf  = GradientBoostingClassifier(**best_params, random_state=42)
pipe = make_pipeline(clf)

cv_res = cross_validate(pipe, X_train_sel, y_train, cv=CV, scoring=SCORING, n_jobs=1)
for metric in SCORING:
    vals = cv_res[f"test_{metric}"]
    print(f"  {metric:12}: {vals.mean():.4f} ± {vals.std():.4f}")

# ── Train on full training set ────────────────────────────────────────────────
final_clf  = GradientBoostingClassifier(**best_params, random_state=42)
final_pipe = make_pipeline(final_clf)
final_pipe.fit(X_train_sel, y_train)

# ── Test set evaluation ───────────────────────────────────────────────────────
y_pred  = final_pipe.predict(X_test_sel)
y_proba = final_pipe.predict_proba(X_test_sel)[:, 1]

print("\n" + "=" * 55)
print("  TEST SET RESULTS (Gradient Boosting)")
print("=" * 55)
print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"], digits=4))
print(f"  {'roc_auc':12}: {roc_auc_score(y_test, y_proba):.4f}")
print(f"  {'f2':12}: {fbeta_score(y_test, y_pred, beta=2):.4f}")

# ── Save ──────────────────────────────────────────────────────────────────────
save_path = "../models/churn_model.pkl"
joblib.dump(final_pipe, save_path)

if os.path.exists(save_path):
    print(f"\nModel saved → {save_path}")
else:
    print("\nFAILED to save — trying local save instead")
    joblib.dump(final_pipe, "churn_model.pkl")
    print(f"Saved to: {os.path.abspath('churn_model.pkl')}")