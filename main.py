import pandas as pd
import numpy as np
import pickle
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer, r2_score, mean_squared_error

# Load and clean data
df = pd.read_csv("ipl_final.csv").dropna(how='all')
df = df[df['Sold Price'] > 0].copy()

# Feature engineering
df['Is_Allrounder'] = ((df['Batting Innings'] > 5) & (df['Bowling Innings'] > 5)).astype(int)
df['Years_Active'] = df['Span'].str[-4:].astype(int) - df['Span'].str[:4].astype(int)
df['Recent_Form'] = df['Runs Made'] / df['Matches'].replace(0, np.nan)

# Define features and target
features = [
    'Matches', 'Batting Average', 'Bowling Average',
    'Economy', 'Wickets', 'Years_Active', 'Is_Allrounder',
    'Recent_Form', 'Batting Strike Rate', 'Base Price'
]
X = df[features]
y = np.log(df['Sold Price'])

# Train-test split with fallback
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
        stratify=pd.qcut(df['Sold Price'], q=5)
    )
except ValueError:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

# Feature groups
batting_features = ['Matches', 'Batting Average', 'Recent_Form', 'Batting Strike Rate']
bowling_features = ['Matches', 'Bowling Average', 'Economy', 'Wickets']
common_features = ['Years_Active', 'Is_Allrounder', 'Base Price']

# Pipeline and parameters
base_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler()),
    ('selector', SelectKBest(mutual_info_regression)),
    ('model', GradientBoostingRegressor(random_state=42))
])

params = {
    'selector__k': [3, 5],
    'model__n_estimators': [100, 150],
    'model__max_depth': [2, 3],
    'model__learning_rate': [0.05, 0.1],
    'imputer__strategy': ['median', 'mean']
}

# Adjusted R2 scorer
def adjusted_r2(y_true, y_pred, n_features):
    r2 = r2_score(y_true, y_pred)
    n = len(y_true)
    return 1 - (1 - r2) * (n - 1) / (n - n_features - 1)

scorer = make_scorer(
    lambda y_true, y_pred: adjusted_r2(np.exp(y_true), np.exp(y_pred), 5),
    greater_is_better=True
)

# Training function
def train_and_evaluate(feature_set):
    X_train_sub = X_train[feature_set]
    grid = GridSearchCV(
        base_pipeline,
        param_grid=params,
        scoring=scorer,
        cv=5,
        n_jobs=-1,
        error_score='raise'
    )
    grid.fit(X_train_sub, y_train)
    return grid.best_estimator_

# Train models
batting_model = train_and_evaluate(batting_features + common_features)
bowling_model = train_and_evaluate(bowling_features + common_features)
combined_model = train_and_evaluate(features)

# Dump all models into one pickle file
models = {
    'batting_model': batting_model,
    'bowling_model': bowling_model,
    'combined_model': combined_model
}


with open("ipl_models.pkl", "wb") as f:
    pickle.dump({
        'batting_model': batting_model,
        'bowling_model': bowling_model,
        'combined_model': combined_model
    }, f)


