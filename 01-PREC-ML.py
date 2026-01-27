import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
# Load data
df = pd.read_csv("./FAOSTAT_data_en_1-27-2026.csv")

# Keep relevant columns
df = df[[
    "Area",        # Country
    "Item",        # Crop
    "Year",
    "Value"        # Yield
]]

# Drop missing values
df = df.dropna()

X = df.drop(columns="Value")
y = df["Value"]

categorical_features = ["Area", "Item"]
numeric_features = ["Year"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numeric_features)
    ]
)

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

model.fit(X, y)

# Get unique country-crop pairs
pairs = df[["Area", "Item"]].drop_duplicates()

# Define future years
last_year = df["Year"].max()
future_years = np.arange(last_year + 1, last_year + 6)

# Build future dataset
future_data = []
for _, row in pairs.iterrows():
    for year in future_years:
        future_data.append({
            "Area": row["Area"],
            "Item": row["Item"],
            "Year": year
        })

future_df = pd.DataFrame(future_data)

# Predict yields
future_df["Predicted_Yield"] = model.predict(future_df)
print(future_df.head(10))
