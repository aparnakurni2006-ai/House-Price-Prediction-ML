# House Price Prediction Using Machine Learning

**Group project | Python, Pandas, NumPy, Scikit-learn | March 2025**

A beginner-friendly regression project that estimates a property's price from its location, floor area, bedrooms, bathrooms, age, parking and amenities.

## 1. Project overview

The project follows a typical machine-learning workflow:

1. Load and inspect housing data.
2. Clean missing values using preprocessing pipelines.
3. Convert the categorical `location` field into numeric features with one-hot encoding.
4. Split data into training and test sets.
5. Train and compare Linear Regression, Random Forest Regression and HistGradientBoosting Regression.
6. Evaluate each model using MAE, RMSE and R².
7. Save the best-performing pipeline and use it to predict a sample house price.

## 2. Dataset

`data/housing.csv` contains 1,200 **synthetic demonstration records** generated for this repository. It is included so the code can run immediately. It is not real market data and must not be used to make real property decisions.

| Column | Meaning |
|---|---|
| `location` | City |
| `area_sqft` | Property area in square feet |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms |
| `property_age_years` | Approximate age of property |
| `parking_spaces` | Number of parking spaces |
| `garden` | 1 = yes, 0 = no |
| `lift` | 1 = yes, 0 = no |
| `price_inr` | Target price in Indian rupees |

For an academic submission based on actual research, replace this sample with a trustworthy, appropriately licensed housing dataset. Keep the same column names or update `train.py` and `predict.py` to match.

## 3. Folder structure

```text
House_Price_Prediction_ML/
├── data/
│   └── housing.csv
├── models/
│   └── (generated model and evaluation files)
├── train.py
├── predict.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 4. Requirements

- Python 3.9 or newer
- pip
- VS Code or PyCharm

## 5. Run the project (Windows)

Open PowerShell or the PyCharm terminal in this project folder.

### Step 1 — Create a virtual environment

```powershell
py -m venv .venv
```

### Step 2 — Activate it

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can use Command Prompt and run:

```bat
.venv\Scripts\activate.bat
```

### Step 3 — Install libraries

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4 — Train and evaluate models

```powershell
python train.py
```

The script prints MAE, RMSE and R² for all candidate models. It saves the selected pipeline and evaluation table in `models/`.

### Step 5 — Predict a house price

```powershell
python predict.py
```

Edit the values in `sample_house` inside `predict.py` to try a different property.

## 6. Machine-learning concepts used

- **Regression:** predicts a continuous numeric value (house price).
- **Linear Regression:** models a linear relationship between input features and price.
- **Random Forest Regressor:** combines predictions from multiple decision trees.
- **HistGradientBoosting Regressor:** builds an ensemble of trees sequentially to improve prediction.
- **One-hot encoding:** converts city names into numeric indicator columns.
- **Train/test split:** evaluates performance on records not used for fitting.
- **Pipeline:** keeps preprocessing and model steps together to reduce training/prediction inconsistencies.

## 7. Evaluation metrics

- **MAE (Mean Absolute Error):** average absolute difference between actual and predicted prices. Lower is better.
- **RMSE (Root Mean Squared Error):** gives larger errors more weight. Lower is better.
- **R² (coefficient of determination):** indicates how much target variation is explained by the model; closer to 1 is generally better.

Do not describe regression performance as classification "accuracy". Report the measured MAE, RMSE and R² from your own run.

## 8. Limitations and future improvements

- The bundled data is synthetic, so results demonstrate the workflow rather than real-world market accuracy.
- Real prices depend on neighbourhood, property condition, legal status, market timing and many other factors not represented here.
- Add data validation, outlier analysis, cross-validation and hyperparameter tuning.
- Use a larger real-world dataset with a clear source and licence.
- Build a Streamlit or Django interface for user input and predictions.
- Add visualizations such as price distributions, feature relationships and actual-vs-predicted plots.

## 9. Resume description

**House Price Prediction Using Machine Learning** | Group Project | Python, Pandas, NumPy, Scikit-learn | March 2025

- Developed a regression workflow to estimate house prices from property features such as location, area, bedrooms and amenities.
- Cleaned and prepared tabular data using Pandas, NumPy and Scikit-learn preprocessing pipelines.
- Trained and compared Linear Regression, Random Forest and Gradient Boosting models.
- Evaluated models using MAE, RMSE and R² metrics.

Only claim the algorithms, results and dataset details you actually used in your submitted project.

## 10. GitHub

Suggested repository name: `House-Price-Prediction-ML`

Suggested description: `A Python machine-learning regression project for estimating house prices from property features.`

Upload the project folder contents to a new public or private GitHub repository. Do not upload your `.venv` folder or personal/private data.
