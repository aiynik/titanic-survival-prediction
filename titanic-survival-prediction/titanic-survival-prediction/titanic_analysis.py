# ============================================================
#  Titanic Survival Prediction
#  Author : <Ankit>
#  Date   : January 2026
#  Tools  : Python, Pandas, Scikit-learn
# ============================================================

# ── 0. Imports ───────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)
from sklearn.preprocessing import LabelEncoder

import warnings
warnings.filterwarnings("ignore")

# prettier plots
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 120

print("=" * 55)
print("  TITANIC SURVIVAL PREDICTION")
print("=" * 55)



df = pd.read_csv("data/train.csv")

print(f"\n[1] Dataset loaded → {df.shape[0]} rows, {df.shape[1]} columns")
print(df.head())


# ── 2. Exploratory Data Analysis ────────────────────────────
print("\n[2] Missing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
fig.suptitle("EDA — Survival Distributions", fontsize=14, fontweight="bold")

# 2a. Overall survival
df["Survived"].value_counts().rename({0: "Died", 1: "Survived"}).plot(
    kind="bar", ax=axes[0], color=["#e74c3c", "#2ecc71"], rot=0)
axes[0].set_title("Overall Survival")
axes[0].set_ylabel("Count")

# 2b. Survival by Sex
sns.countplot(data=df, x="Sex", hue="Survived", ax=axes[1],
              palette={0: "#e74c3c", 1: "#2ecc71"})
axes[1].set_title("Survival by Gender")
axes[1].legend(["Died", "Survived"])

# 2c. Survival by Pclass
sns.countplot(data=df, x="Pclass", hue="Survived", ax=axes[2],
              palette={0: "#e74c3c", 1: "#2ecc71"})
axes[2].set_title("Survival by Passenger Class")
axes[2].legend(["Died", "Survived"])

plt.tight_layout()
plt.savefig("outputs/01_eda_survival.png")
plt.show()
print("  → Saved: outputs/01_eda_survival.png")


# ── 3. Feature Engineering ───────────────────────────────────
print("\n[3] Feature engineering ...")

# 3a. Extract Title from Name
df["Title"] = df["Name"].str.extract(r',\s*([^\.]+)\.')
df["Title"] = df["Title"].str.strip()

# Simplify rare titles
title_map = {
    "Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", "Master": "Master"
}
df["Title"] = df["Title"].apply(lambda t: title_map.get(t, "Other"))

print("  Titles found:", df["Title"].value_counts().to_dict())

# 3b. Family Size
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

# 3c. IsAlone
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

print("  Sample engineered features:")
print(df[["Name", "Title", "SibSp", "Parch", "FamilySize", "IsAlone"]].head())


# ── 4. Preprocessing ─────────────────────────────────────────
print("\n[4] Preprocessing ...")

# 4a. Fill missing Age with median per Title group
df["Age"] = df.groupby("Title")["Age"].transform(
    lambda x: x.fillna(x.median()))

# 4b. Fill Embarked with mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# 4c. Drop columns not needed
df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"], inplace=True)

# 4d. One-hot encode categorical columns
df = pd.get_dummies(df, columns=["Sex", "Embarked", "Title"], drop_first=False)

print("  Final columns:", list(df.columns))
print(f"  Shape after preprocessing: {df.shape}")


# ── 5. Train / Test Split ────────────────────────────────────
X = df.drop("Survived", axis=1)
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\n[5] Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")


# ── 6. Model 1 — Logistic Regression ────────────────────────
print("\n[6] Training Logistic Regression ...")

lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_acc  = accuracy_score(y_test, lr_pred)

lr_cv = cross_val_score(lr, X, y, cv=5, scoring="accuracy")

print(f"  Accuracy  : {lr_acc:.4f}  ({lr_acc*100:.1f}%)")
print(f"  CV Scores : {lr_cv.round(3)}  →  Mean {lr_cv.mean():.3f}")
print("\n  Classification Report:")
print(classification_report(y_test, lr_pred, target_names=["Died", "Survived"]))


# ── 7. Model 2 — Decision Tree ───────────────────────────────
print("[7] Training Decision Tree ...")

dt = DecisionTreeClassifier(max_depth=5, random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
dt_acc  = accuracy_score(y_test, dt_pred)

dt_cv = cross_val_score(dt, X, y, cv=5, scoring="accuracy")

print(f"  Accuracy  : {dt_acc:.4f}  ({dt_acc*100:.1f}%)")
print(f"  CV Scores : {dt_cv.round(3)}  →  Mean {dt_cv.mean():.3f}")
print("\n  Classification Report:")
print(classification_report(y_test, dt_pred, target_names=["Died", "Survived"]))


# ── 8. Confusion Matrices ────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("Confusion Matrices", fontsize=14, fontweight="bold")

for ax, model, pred, name in zip(
        axes,
        [lr, dt],
        [lr_pred, dt_pred],
        ["Logistic Regression", "Decision Tree"]):
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred,
        display_labels=["Died", "Survived"],
        colorbar=False, ax=ax,
        cmap="Blues")
    ax.set_title(f"{name}\nAccuracy: {accuracy_score(y_test, pred)*100:.1f}%")

plt.tight_layout()
plt.savefig("outputs/02_confusion_matrices.png")
plt.show()
print("  → Saved: outputs/02_confusion_matrices.png")


# ── 9. Feature Importance ────────────────────────────────────
# Logistic Regression coefficients
lr_coef = pd.Series(np.abs(lr.coef_[0]), index=X.columns)
lr_coef = lr_coef.sort_values(ascending=False).head(10)

# Decision Tree feature importances
dt_imp = pd.Series(dt.feature_importances_, index=X.columns)
dt_imp = dt_imp.sort_values(ascending=False).head(10)

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
fig.suptitle("Top 10 Feature Importances", fontsize=14, fontweight="bold")

lr_coef.sort_values().plot(kind="barh", ax=axes[0], color="#3498db")
axes[0].set_title("Logistic Regression — |Coefficient|")
axes[0].set_xlabel("Absolute Coefficient")

dt_imp.sort_values().plot(kind="barh", ax=axes[1], color="#e67e22")
axes[1].set_title("Decision Tree — Gini Importance")
axes[1].set_xlabel("Importance Score")

plt.tight_layout()
plt.savefig("outputs/03_feature_importance.png")
plt.show()
print("  → Saved: outputs/03_feature_importance.png")


# ── 10. Model Comparison ─────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))

models     = ["Logistic Regression", "Decision Tree"]
accuracies = [lr_acc * 100, dt_acc * 100]
colors     = ["#3498db", "#e67e22"]

bars = ax.bar(models, accuracies, color=colors, width=0.4, edgecolor="white", linewidth=1.2)

for bar, acc in zip(bars, accuracies):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.4,
            f"{acc:.1f}%", ha="center", va="bottom", fontweight="bold")

ax.set_ylim(70, 90)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Model Comparison — Test Accuracy", fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/04_model_comparison.png")
plt.show()
print("  → Saved: outputs/04_model_comparison.png")


# ── 11. Summary ──────────────────────────────────────────────
print("\n" + "=" * 55)
print("  RESULTS SUMMARY")
print("=" * 55)
print(f"  Logistic Regression  →  {lr_acc*100:.1f}% accuracy")
print(f"  Decision Tree        →  {dt_acc*100:.1f}% accuracy")
print(f"\n  Top predictors (LR): {', '.join(lr_coef.index[:3].tolist())}")
print(f"  Top predictors (DT): {', '.join(dt_imp.index[:3].tolist())}")
print("\n  All plots saved to outputs/")
print("=" * 55)
