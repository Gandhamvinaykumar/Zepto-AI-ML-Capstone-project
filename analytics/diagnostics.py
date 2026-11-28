"""Model diagnostics for the Titanic classifier: confusion matrix, precision/recall
trade-off by threshold, permutation feature importance, and error slices.

Place in analytics/ and run:  python diagnostics.py
Uses the same stratified 80/20 split (random_state=42) as 02_modeling.py.
Saves diagnostics_summary.csv, error_slices.csv, feature_importance.csv, pr_tradeoff.png.
"""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_curve, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
BASE_DIR = Path(__file__).resolve().parent
df = pd.read_csv(BASE_DIR / "clean_titanic.csv")
df = df.drop(columns=["deck", "alive", "age_zscore", "fare_zscore"], errors="ignore")
X, y = df.drop(columns=["survived"]), df["survived"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

num = X.select_dtypes(include=[np.number]).columns.tolist()
cat = [c for c in X.columns if c not in num]
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
])
model = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42))])
model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
pred = (proba >= 0.5).astype(int)

# 1. Confusion matrix
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
print("Model: Logistic Regression (class_weight=balanced), threshold 0.5")
print(f"Confusion matrix  TN={tn}  FP={fp}  FN={fn}  TP={tp}")
print(f"Precision {precision_score(y_test, pred):.3f}  Recall {recall_score(y_test, pred):.3f}  F1 {f1_score(y_test, pred):.3f}")

# 2. Precision/recall trade-off across thresholds
prec, rec, thr = precision_recall_curve(y_test, proba)
rows = []
for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
    p = (proba >= t).astype(int)
    rows.append({"threshold": t, "precision": precision_score(y_test, p, zero_division=0),
                 "recall": recall_score(y_test, p), "f1": f1_score(y_test, p)})
trade = pd.DataFrame(rows).round(3)
print("\nThreshold trade-off:\n" + trade.to_string(index=False))
plt.figure(figsize=(5, 4))
plt.plot(rec, prec)
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-recall trade-off"); plt.tight_layout()
plt.savefig(BASE_DIR / "pr_tradeoff.png", dpi=150)
trade.to_csv(BASE_DIR / "diagnostics_summary.csv", index=False)

# 3. Permutation importance (on the held-out set, on the original columns)
imp = permutation_importance(model, X_test, y_test, scoring="f1", n_repeats=20, random_state=42)
fi = pd.DataFrame({"feature": X.columns, "f1_drop": imp.importances_mean}).sort_values("f1_drop", ascending=False)
print("\nPermutation importance (drop in F1 when the feature is shuffled):\n" + fi.head(6).round(3).to_string(index=False))
fi.round(4).to_csv(BASE_DIR / "feature_importance.csv", index=False)

# 4. Error slices
test = X_test.copy()
test["y"], test["pred"] = y_test.values, pred
slices = []
for col in ["sex", "pclass"]:
    for val, g in test.groupby(col):
        slices.append({"slice": f"{col}={val}", "n": len(g), "accuracy": (g.y == g.pred).mean(),
                       "recall": recall_score(g.y, g.pred, zero_division=0) if g.y.sum() else np.nan,
                       "false_negatives": int(((g.y == 1) & (g.pred == 0)).sum())})
sl = pd.DataFrame(slices).round(3)
print("\nError slices:\n" + sl.to_string(index=False))
sl.to_csv(BASE_DIR / "error_slices.csv", index=False)
print("\nSaved CSV files and pr_tradeoff.png")
