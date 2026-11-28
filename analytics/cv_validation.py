"""5-fold stratified cross-validation for the Titanic classifiers.

Place in analytics/ and run:  python cv_validation.py
Preprocessing sits inside each pipeline, so imputation and scaling are fitted
on training folds only (no leakage). Results go to cv_results.csv.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*ill-defined.*")  # baseline never predicts class 1
BASE_DIR = Path(__file__).resolve().parent
df = pd.read_csv(BASE_DIR / "clean_titanic.csv")
df = df.drop(columns=["deck", "alive", "age_zscore", "fare_zscore"], errors="ignore")  # `alive` leaks the target
X, y = df.drop(columns=["survived"]), df["survived"]

num = X.select_dtypes(include=[np.number]).columns.tolist()
cat = [c for c in X.columns if c not in num]


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ])


models = {
    "baseline_majority_class": DummyClassifier(strategy="most_frequent"),
    "logistic_regression": LogisticRegression(max_iter=2000, random_state=42),
    "decision_tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    "random_forest": RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=2,
                                            random_state=42, n_jobs=-1),
}
scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

rows = []
for name, model in models.items():
    pipe = Pipeline([("preprocess", make_preprocessor()), ("model", model)])
    res = cross_validate(pipe, X, y, cv=cv, scoring=scoring)
    row = {"model": name}
    for m in scoring:
        scores = res[f"test_{m}"]
        row[m] = f"{scores.mean():.3f} +/- {scores.std():.3f}"
    rows.append(row)

out = pd.DataFrame(rows)
print(f"5-fold stratified CV on {len(df)} rows (mean +/- std across folds)\n")
print(out.to_string(index=False))
out.to_csv(BASE_DIR / "cv_results.csv", index=False)
print("\nSaved cv_results.csv")