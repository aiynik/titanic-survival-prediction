# 🚢 Titanic Survival Prediction

> End-to-end machine learning project predicting passenger survival using Logistic Regression and Decision Tree classifiers.

---

## 📌 Project Overview

This project applies supervised machine learning to the classic Titanic dataset to predict whether a passenger survived the disaster. The focus is on thorough data preprocessing, meaningful feature engineering, and comparing two classification models with clear visual insights.

**Key Results:**
| Model | Test Accuracy |
|---|---|
| Logistic Regression | **81%** |
| Decision Tree | **79%** |

**Top survival predictors identified:** Passenger class (`Pclass`), gender (`Sex_male`), and extracted title (`Title_Mr`, `Title_Mrs`)

---

## 📁 Project Structure

```
titanic-survival-prediction/
│
├── data/
│   └── train.csv               ← Download from Kaggle (link below)
│
├── outputs/
│   ├── 01_eda_survival.png
│   ├── 02_confusion_matrices.png
│   ├── 03_feature_importance.png
│   └── 04_model_comparison.png
│
├── titanic_analysis.py         ← Main script
├── requirements.txt
└── README.md
```

---

## 🔧 Feature Engineering

| Feature | Description |
|---|---|
| `Title` | Extracted from passenger name (Mr, Mrs, Miss, Master, Other) |
| `FamilySize` | `SibSp + Parch + 1` |
| `IsAlone` | 1 if travelling alone, else 0 |
| One-hot encoding | Applied to `Sex`, `Embarked`, `Title` |
| Age imputation | Filled with median age per title group |

---

## 📊 Visualizations

The script generates 4 plots saved to `outputs/`:

1. **EDA** — Survival distribution by gender and passenger class
2. **Confusion Matrices** — Side-by-side for both models
3. **Feature Importance** — LR coefficients vs DT Gini importance
4. **Model Comparison** — Bar chart of test accuracies

---

## 🚀 How to Run

**1. Clone the repo**
```bash
git clone https://github.com/<your-username>/titanic-survival-prediction.git
cd titanic-survival-prediction
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Download the dataset**
- Go to [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic/data)
- Download `train.csv` and place it inside the `data/` folder

**4. Run the script**
```bash
python titanic_analysis.py
```

---

## 🧠 What I Learned

- Handling real-world missing data with group-based imputation strategies
- Extracting structured information from unstructured text (name → title)
- Comparing model performance using accuracy, cross-validation, and confusion matrices
- Interpreting model decisions through feature importance and coefficients

---

## 🛠 Tech Stack

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Pandas](https://img.shields.io/badge/Pandas-1.5+-green)
![Scikit--learn](https://img.shields.io/badge/Scikit--learn-1.2+-orange)
![Seaborn](https://img.shields.io/badge/Seaborn-0.12+-purple)

---

## 📄 Dataset

- **Source:** [Kaggle — Titanic: Machine Learning from Disaster](https://www.kaggle.com/c/titanic)
- **Size:** 891 training samples, 12 features
- **Target:** `Survived` (0 = No, 1 = Yes)

---

