# Finance / Real Estate Regression — California Housing

## Goal
Predict **median house value** based on neighborhood statistics (income, rooms, population, etc.).
This is a **supervised regression** problem.

## Dataset
California Housing dataset (loaded from `sklearn.datasets.fetch_california_housing`).
The script automatically exports the dataset to:
- `data/california_housing.csv`

## What the code does
1. Loads dataset and saves it to CSV
2. Splits data into train/test sets
3. Trains multiple regression models:
   - Ridge
   - Lasso
   - SVR (RBF)
   - Random Forest
   - Gradient Boosting
4. Compares models using 5-fold cross-validation:
   - RMSE (lower is better)
   - MAE (lower is better)
   - R² (higher is better)
5. Selects the best model by RMSE and improves it using **GridSearchCV**
6. Evaluates final model on test set and saves results

## How to run (VS Code / Terminal)
```bash
pip install -r requirements.txt
python california_housing_regression.py
