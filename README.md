# Telecom Customer Churn Prediction

Predicting whether a telecom customer will churn (discontinue service) using historical customer account, service, and billing data. This is an end-to-end supervised classification project — from raw data cleaning through model selection and hyperparameter tuning.

## Problem Statement

Customer churn is one of the most expensive problems for subscription-based businesses like telecom providers — acquiring a new customer costs significantly more than retaining an existing one. The goal of this project is to build a machine learning model that predicts which customers are at risk of churning, so the business can take proactive retention action.

## Dataset

- ~7,000 customer records from a telecom provider, with 20 features covering:
  - **Demographics**: gender, senior citizen status, partner, dependents
  - **Account info**: tenure, contract type, payment method, paperless billing
  - **Services subscribed**: phone, internet, online security, tech support, streaming, etc.
  - **Billing**: monthly charges, total charges
  - **Target**: `Churn` (Yes/No)

## Approach

1. **Data Cleaning**
   - Removed non-predictive identifiers (customer ID)
   - Handled inconsistent/missing values in `TotalCharges`
   - Removed zero-tenure records (customers who cannot logically have churned yet) and duplicate rows
2. **Exploratory Data Analysis (EDA)**
   - Analyzed churn distribution across gender, contract type, tenure, and monthly charges
   - Found that customers on month-to-month contracts, with higher monthly charges, and shorter tenure are more likely to churn
   - Visualized correlations and multicollinearity (VIF) between features
3. **Feature Engineering**
   - Label encoding for binary categorical features
   - Checked and addressed multicollinearity using Variance Inflation Factor (VIF)
   - Feature scaling using `StandardScaler`
4. **Model Building & Comparison**
   - Trained and benchmarked 8 classification algorithms:
     - Logistic Regression, KNN, Decision Tree, SVM, Random Forest, Gaussian Naive Bayes, AdaBoost, Gradient Boosting
   - Combined top performers into a `VotingClassifier` ensemble
   - Evaluated using accuracy, precision, recall, F1-score, and confusion matrices
5. **Hyperparameter Tuning**
   - Used `RandomizedSearchCV` and `GridSearchCV` to tune AdaBoost and Gradient Boosting
6. **Feature Importance**
   - Identified **Contract type, Monthly Charges, and Tenure** as the strongest predictors of churn

## Tech Stack

`Python` · `Pandas` · `NumPy` · `Matplotlib` · `Seaborn` · `Scikit-learn` · `Statsmodels`

## Results

| Model | Test Accuracy |
|---|---|
| Logistic Regression | 81.1% |
| Random Forest | 81% |
| AdaBoost (tuned) | 80.6% |
| Gradient Boosting (tuned) | **81.1%** |
| Voting Classifier | 81% |

The best-performing tuned model achieved **~81% accuracy** with a weighted F1-score of 0.80–0.81 on the held-out test set.

## Key Insights

- Customers on **month-to-month contracts** churn at a much higher rate than those on 1- or 2-year contracts.
- **Newer customers** (low tenure) are significantly more likely to churn than long-tenured ones.
- **Higher monthly charges** correlate positively with churn likelihood.

## How to Run

1. Clone this repository
2. Install dependencies: `pip install pandas numpy matplotlib seaborn scikit-learn statsmodels missingno`
3. Update the dataset path in the notebook to point to your local copy of the data
4. Run the notebook cells sequentially

## Future Improvements

- Address class imbalance (churn is the minority class) using SMOTE or class weighting to improve recall on churners
- Deploy the final model as a REST API for real-time scoring
- Add SHAP-based explainability for individual customer predictions
