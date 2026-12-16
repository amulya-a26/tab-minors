import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# LOAD DATASET
df = pd.read_csv("house_price_dataset.csv")
print(df.head())
print("\nDataset Shape:", df.shape)
print("\nDataset Information:")
df.info()
print("\nStatistical Summary:")
print(df.describe())
print("\nMissing Values:")
print(df.isnull().sum())
print("\nDuplicate Rows:", df.duplicated().sum())

# DATA CLEANING
df = df.drop_duplicates()
numerical_columns = ['Area', 'Bedrooms', 'Bathrooms', 'Floors', 'House Age', 'Garage', 'Distance to City']
categorical_columns = ['Location', 'Furnishing', 'Condition']
for col in numerical_columns:
    df[col] = df[col].fillna(df[col].median())
for col in categorical_columns:
    df[col] = df[col].fillna(df[col].mode()[0])
print("\nShape After Cleaning:", df.shape)

# A. Numerical Feature Distribution
df[numerical_columns + ['Price']].hist(figsize=(14, 10), bins=20, edgecolor='black')
plt.suptitle("Numerical Feature Distribution")
plt.tight_layout()
plt.show()

# B. Categorical Feature Distribution
plt.figure(figsize=(15, 4))
for i, col in enumerate(categorical_columns):
    plt.subplot(1, 3, i + 1)
    sns.countplot(data=df, x=col)
    plt.title(col)
    plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# C. Price Distribution
plt.figure(figsize=(7, 4))
sns.histplot(df['Price'], bins=30, kde=True)
plt.title("House Price Distribution")
plt.xlabel("Price (Lakhs)")
plt.show()

# D. Numerical Features vs Price
for col in numerical_columns:
    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=df, x=col, y='Price', alpha=0.4)
    plt.title(f"{col} vs Price")
    plt.show()

# E. Categorical Features vs Price
for col in categorical_columns:
    plt.figure(figsize=(7, 4))
    sns.boxplot(data=df, x=col, y='Price')
    plt.title(f"{col} vs Price")
    plt.xticks(rotation=20)
    plt.show()

# F. Correlation Heatmap
plt.figure(figsize=(10, 7))
correlation = df[numerical_columns + ['Price']].corr()
sns.heatmap(correlation, annot=True, cmap='coolwarm', fmt='.2f')
plt.title("Correlation Heatmap")
plt.show()

# FEATURE SELECTION
X = df.drop(['HouseID', 'Price'], axis=1)
y = df['Price']
print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# CONVERT CATEGORICAL DATA INTO NUMERICAL DATA
X = pd.get_dummies(X, columns=categorical_columns, dtype=int)
print("\nFeatures After Encoding:")
print(X.head())

# TRAIN-TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# STANDARD SCALING
scaler = StandardScaler()
X_train = X_train.copy()
X_test = X_test.copy()
X_train[numerical_columns] = scaler.fit_transform(X_train[numerical_columns])
X_test[numerical_columns] = scaler.transform(X_test[numerical_columns])

# MODEL CREATION
model = LinearRegression()

# MODEL TRAINING
model.fit(X_train, y_train)
print("\nLinear Regression Model Trained Successfully!")

# PREDICTION
y_pred = model.predict(X_test)
print("\nActual Values:")
print(y_test.head(10).values)
print("\nPredicted Values:")
print(np.round(y_pred[:10], 2))

# MODEL EVALUATION
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
print("\nMAE :", round(mae, 3))
print("MSE :", round(mse, 3))
print("RMSE:", round(rmse, 3))
print("R2 Score:", round(r2, 4))

# COEFFICIENTS
coef = pd.Series(model.coef_, index=X_train.columns).sort_values()
coef.plot(kind='barh', figsize=(8, 6), title="Linear Regression - Coefficients")
plt.tight_layout()
plt.show()

# ACTUAL vs PREDICTED
plt.figure(figsize=(6, 5))
plt.scatter(y_test, y_pred, alpha=0.4)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Linear Regression - Actual vs Predicted")
plt.show()

# RESIDUAL PLOT
residuals = y_test - y_pred
plt.figure(figsize=(6, 4))
sns.histplot(residuals, bins=30, kde=True)
plt.title("Linear Regression - Residuals")
plt.xlabel("Actual - Predicted")
plt.show()

# PREDICTION FOR A NEW HOUSE
new_house = pd.DataFrame({
    'Area': [1800],
    'Bedrooms': [3],
    'Bathrooms': [2],
    'Floors': [2],
    'House Age': [5],
    'Garage': [1],
    'Distance to City': [8],
    'Location': ['Urban'],
    'Furnishing': ['Semi-Furnished'],
    'Condition': ['Good']
})
new_house = pd.get_dummies(new_house, columns=categorical_columns, dtype=int)
new_house = new_house.reindex(columns=X_train.columns, fill_value=0)
new_house[numerical_columns] = scaler.transform(new_house[numerical_columns])
prediction = model.predict(new_house)
print("\n========== NEW HOUSE PREDICTION ==========")
print("Estimated Price: Rs.", round(float(prediction[0]), 2), "Lakhs")
