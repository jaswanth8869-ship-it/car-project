import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load Dataset
df = pd.read_excel(r"D:\car project\used_car_price_dataset.xlsx")

# Remove unnecessary column
df.drop(columns=["Car_ID"], inplace=True)

# Features and Target
X = df.drop("Selling_Price_Lakh", axis=1)
y = df["Selling_Price_Lakh"]

# Numerical Columns
numeric_features = [
    "Year",
    "Km_Driven",
    "Mileage_kmpl",
    "Engine_CC",
    "Max_Power_bhp",
    "Seats"
]

# Categorical Columns
categorical_features = [
    "Brand",
    "Model",
    "City",
    "Fuel_Type",
    "Transmission",
    "Seller_Type",
    "Owner_Type"
]

# Preprocessing
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Model
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train
pipeline.fit(X_train, y_train)

# Predict
pred = pipeline.predict(X_test)

# Evaluation
print("=" * 40)
print("R2 Score :", r2_score(y_test, pred))
print("MAE      :", mean_absolute_error(y_test, pred))
print("RMSE     :", mean_squared_error(y_test, pred) ** 0.5)
print("=" * 40)

# Save Model
joblib.dump(pipeline, "car_price_model.pkl")

print("Model Saved Successfully!")