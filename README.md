# 🏦 Loan Status Prediction System

A Machine Learning project that predicts whether a loan application will be **Approved** or **Rejected** based on applicant information using a Random Forest Classifier.

---

## 📌 Project Overview

Banks receive thousands of loan applications daily. This project automates the approval decision using 11 applicant features — income, credit history, education, marital status, and more.

**Key challenge solved:** SVM was initially used but consistently approved inputs regardless of features due to Credit_History dominating the decision boundary. Random Forest was selected as the final model — its ensemble of 100 trees prevents any single feature from overriding all others, producing correct and balanced predictions.

---

## 📊 Dataset

**File:** `loan_dataset.csv`

| Property | Value |
|---|---|
| Total Records | 614 |
| After Dropping Nulls | 480 |
| Loan Approved (Y) | 360 applicants (75%) |
| Loan Rejected (N) | 120 applicants (25%) |
| Train / Test Split | 90% / 10% (stratified) |

### Features

| Feature | Description |
|---|---|
| Gender | Male / Female |
| Married | Yes / No |
| Dependents | 0 / 1 / 2 / 3+ (encoded as 4) |
| Education | Graduate / Not Graduate |
| Self_Employed | Yes / No |
| ApplicantIncome | Monthly income of applicant |
| CoapplicantIncome | Monthly income of co-applicant |
| LoanAmount | Loan amount requested (thousands) |
| Loan_Amount_Term | Loan term in months |
| Credit_History | 1 = good credit history, 0 = bad |
| Property_Area | Rural / Semiurban / Urban |

---

## 📈 Results

| Metric | Score |
|---|---|
| Training Accuracy | 93.98% |
| Test Accuracy | 83.33% |
| Recall — Rejections (0) | 60% |
| Recall — Approvals (1) | 94% |

---

## 🌲 Why Random Forest Over SVM

SVM found a single decision boundary dominated by Credit_History — it approved nearly every input with Credit_History=1 regardless of other features.

Random Forest builds **100 decision trees**, each seeing a random subset of features. No single feature can dominate every tree. The majority vote across all trees produces balanced, accurate predictions — correctly handling edge cases SVM consistently failed on.

---

## 🔍 How It Works

```
Raw Input String (comma-separated)
          ↓
Split → Handle missing values → Encode categories
          ↓
Convert to float → StandardScaler transform
          ↓
Random Forest (100 trees) → Vote
          ↓
Loan Approved / Loan Not Approved
```

---

## 🛠️ Tech Stack

- Python 3.x
- NumPy
- Pandas
- Seaborn
- Matplotlib
- Scikit-learn (RandomForestClassifier, StandardScaler, train_test_split, accuracy_score)

---

## 🚀 How to Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/AliSufyaan/loan-status-prediction.git
   cd loan-status-prediction
   ```

2. **Install dependencies**
   ```bash
   pip install numpy pandas seaborn matplotlib scikit-learn jupyter
   ```

3. **Run the notebook**
   ```bash
   jupyter notebook Loan_Status_Prediction.ipynb
   ```

---

## 📁 Project Structure

```
loan-status-prediction/
├── Loan_Status_Prediction.ipynb    # Main notebook
├── loan_dataset.csv               # Dataset
└── README.md                      # You are here
```

---

## ⚠️ Limitations

- 134 rows dropped due to missing values — imputation would retain more data
- Recall on rejections is 60% — model misses 40% of actual rejections
- Small test set (48 samples) — accuracy may fluctuate with different random states
- Credit_History remains the strongest predictor despite ensemble approach

---

## 🧠 What I Learned

- Handling mixed categorical and numerical missing values
- Why `map()` vs `replace()` matters for partial vs full column encoding
- Why `astype(float)` is essential when input comes from string splitting
- Algorithm selection based on model behavior — not just accuracy numbers
- How Random Forest prevents feature dominance through random feature subsets
- Feature importance visualization to interpret model decisions

---

## 📚 Reference

- Dataset: [Kaggle Loan Prediction Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset)
