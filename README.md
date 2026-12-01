# Customer Churn Prediction — End-to-End Machine Learning Project

A realistic portfolio-style machine learning project for a fictional telecommunications company. The goal is to identify customers who are more likely to leave so the business can investigate retention opportunities.

**Problem type:** Binary classification  
**Dataset:** IBM Telco Customer Churn sample (7,043 customer records)  
**Target:** `Churn` (`Yes` = customer left, `No` = customer stayed)

> This is an educational case study using a fictional-company sample dataset. It is not a live customer system and predictions should not be used to make real customer decisions.

## 1. Project structure

```text
customer-churn-prediction/
├── data/
│   ├── raw/                 # Downloaded original CSV (not committed)
│   └── processed/           # Cleaned data (not committed)
├── models/                  # Trained model artefacts (not committed)
├── notebooks/               # Space for exploratory notebooks
├── reports/                 # Evaluation outputs
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── download.py
│   ├── features/
│   │   ├── __init__.py
│   │   └── preprocessing.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train.py
│   │   └── predict.py
│   └── evaluation/
│       ├── __init__.py
│       └── evaluate.py
├── tests/
│   ├── test_preprocessing.py
│   └── test_data_download.py
├── app.py                   # Streamlit demo interface
├── requirements.txt
├── .gitignore
└── README.md
```

## 2. Setup (Windows PowerShell / VS Code)

Open the extracted project folder in VS Code. In the terminal, make sure you are in the folder containing `README.md`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If activation is blocked:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

Install dependencies:
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Download the dataset

```powershell
python -m src.data.download
```

The script downloads the public IBM Telco Customer Churn CSV into `data/raw/`. Internet access is required for this step.

Dataset source: [IBM Telco Customer Churn sample](https://github.com/IBM/telco-customer-churn-on-icp4d/tree/master/data)

The dataset represents a fictional telecommunications provider. It contains customer demographics, subscribed services, contract details, billing information and the churn label.

## 4. Train and evaluate models

```powershell
python -m src.models.train
```

The training pipeline:
1. Loads and validates the raw data.
2. Removes the customer ID from model inputs.
3. Converts `TotalCharges` to numeric and handles missing values.
4. Splits the data into training and test sets using stratification.
5. Builds preprocessing pipelines for numeric and categorical features.
6. Trains Logistic Regression and Random Forest models.
7. Reports accuracy, precision, recall, F1-score and ROC-AUC.
8. Saves the best model to `models/churn_model.joblib` and metrics to `reports/metrics.json`.

Model selection uses ROC-AUC on the held-out test set in this teaching example. In a production workflow, use a separate validation set or cross-validation for model selection and keep the test set untouched until final evaluation.

## 5. Make predictions

After training:
```powershell
python -m src.models.predict
```

This runs a sample prediction using a customer record from the dataset. The result is a model score, not a guarantee that a customer will leave.

## 6. Run the demo app

```powershell
streamlit run app.py
```

The app loads the saved model and lets you enter a small set of customer details to receive a churn-risk score. Train the model first.

## 7. Run tests

```powershell
pytest -q
```

## 8. Git and GitHub workflow practice

### A. Create the GitHub repository
1. Sign in at https://github.com.
2. Click **New repository**.
3. Name it `customer-churn-prediction`.
4. Choose Public or Private.
5. Do not initialise it with a README or `.gitignore` (these are already in this project).
6. Create the repository and copy its HTTPS URL.

### B. Push the local project to `main`
Run these commands from the project root:

```powershell
git init
git add .
git commit -m "Initial commit: customer churn prediction project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/customer-churn-prediction.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username.

### C. Create a feature branch
```powershell
git switch -c feature/add-business-insight
```

### D. Make a small, meaningful change
Open `README.md` and add a new subsection under the project goal:

```markdown
## Business question
Which customer characteristics are associated with a higher churn rate, and how can the company use this information to prioritise customer-retention investigations?
```

Save the file. Then check the changes:

```powershell
git status
git diff
```

### E. Commit and push the feature branch
```powershell
git add README.md
git commit -m "docs: add business question"
git push -u origin feature/add-business-insight
```

### F. Create a pull request
1. Open the repository on GitHub.
2. Click **Compare & pull request** (or open **Pull requests** → **New pull request**).
3. Base: `main`; compare: `feature/add-business-insight`.
4. Title: `Add business question to project documentation`.
5. Describe what you changed and why.
6. Click **Create pull request**.

### G. Review
1. Open **Files changed**.
2. Confirm the change is limited to the intended README section.
3. Add a review comment if needed.
4. For practice, click **Review changes** → **Approve** → **Submit review**. In a real team, ask another contributor to review it.

### H. Merge
1. Return to the PR conversation.
2. Click **Merge pull request** → **Confirm merge**.
3. Optionally delete the feature branch on GitHub.
4. Update your local `main`:

```powershell
git switch main
git pull origin main
```

### I. Verify
```powershell
git status
git log --oneline --all --graph
```

## 9. Business questions to investigate

After completing the baseline pipeline, explore:
- Is churn higher among month-to-month customers?
- Does customer tenure relate to churn?
- Are customers without tech support more likely to churn?
- How do monthly charges differ between customers who churn and those who stay?
- Which metric should the company prioritise if missing a likely churner is costly?

Do not assume correlation means causation. The dataset is a single customer snapshot, not a time-series record of future churn.

## 10. Next improvements

- Add cross-validation and hyperparameter tuning.
- Add a confusion matrix and ROC curve.
- Add explainability (e.g. permutation importance or SHAP).
- Add a CI workflow that runs tests on each pull request.
- Track experiments with MLflow.
- Add a batch scoring endpoint and monitor model drift.

## Useful commands

| Command | Purpose |
|---|---|
| `python -m src.data.download` | Download dataset |
| `python -m src.models.train` | Train and evaluate models |
| `python -m src.models.predict` | Run a sample prediction |
| `streamlit run app.py` | Start demo app |
| `pytest -q` | Run tests |
| `git status` | Check working tree |
| `git switch -c feature/name` | Create feature branch |
| `git push -u origin branch-name` | Push branch to GitHub |

tested