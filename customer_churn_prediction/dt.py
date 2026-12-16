
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# LOAD DATASET
df = pd.read_csv("customer_churn_dataset-testing-master.csv")
print(df.head())
print("\nDataset Shape:", df.shape)
print("\nDataset Information:")
df.info()
print("\nStatistical Summary:")
print(df.describe())
print("\nMissing Values:")
print(df.isnull().sum())
print("\nDuplicate Rows:", df.duplicated().sum())
print("\nChurn Distribution:")
print(df['Churn'].value_counts())

# DATA CLEANING
df = df.drop_duplicates()
print("\nShape After Removing Duplicates:", df.shape)

# FEATURE COLUMNS
numerical_columns = ['Age', 'Tenure', 'Usage Frequency', 'Support Calls', 'Payment Delay', 'Total Spend', 'Last Interaction']
categorical_columns = ['Gender', 'Subscription Type', 'Contract Length']

# A. Numerical Feature Distribution
df[numerical_columns].hist(figsize=(14, 10), bins=20, edgecolor='black')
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

# C. Churn Distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='Churn')
plt.title("Customer Churn Distribution")
plt.xlabel("Churn (0 = Stay, 1 = Leave)")
plt.ylabel("Number of Customers")
plt.show()

# D. Numerical Features vs Churn
for col in numerical_columns:
    plt.figure(figsize=(6, 4))
    sns.boxplot(data=df, x='Churn', y=col)
    plt.title(f"{col} vs Churn")
    plt.show()

# E. Categorical Features vs Churn
for col in categorical_columns:
    plt.figure(figsize=(7, 4))
    sns.countplot(data=df, x=col, hue='Churn')
    plt.title(f"{col} vs Churn")
    plt.xticks(rotation=20)
    plt.show()

# F. Correlation Heatmap
plt.figure(figsize=(10, 7))
correlation = df[numerical_columns + ['Churn']].corr()
sns.heatmap(correlation, annot=True, cmap='coolwarm', fmt='.2f')
plt.title("Correlation Heatmap")
plt.show()

# FEATURE SELECTION
X = df.drop(['CustomerID', 'Churn'], axis=1)
y = df['Churn']
print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# CONVERT CATEGORICAL DATA INTO NUMERICAL DATA
X = pd.get_dummies(X, columns=categorical_columns, dtype=int)
print("\nFeatures After Encoding:")
print(X.head())

# TRAIN-TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# MODEL CREATION
model = DecisionTreeClassifier(random_state=42)

# MODEL TRAINING
model.fit(X_train, y_train)
print("\nDecision Tree Model Trained Successfully!")

# PREDICTION
y_pred = model.predict(X_test)
print("\nActual Values:")
print(y_test.head(10).values)
print("\nPredicted Values:")
print(y_pred[:10])

# MODEL EVALUATION
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy * 100, "%")

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# CONFUSION MATRIX VISUALIZATION
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Stay', 'Churn'], yticklabels=['Stay', 'Churn'])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Decision Tree - Confusion Matrix")
plt.show()

# PREDICTION FOR A NEW CUSTOMER
new_customer = pd.DataFrame({
    'Age': [35],
    'Gender': ['Male'],
    'Tenure': [12],
    'Usage Frequency': [8],
    'Support Calls': [9],
    'Payment Delay': [25],
    'Subscription Type': ['Basic'],
    'Contract Length': ['Monthly'],
    'Total Spend': [300],
    'Last Interaction': [25]
})

new_customer = pd.get_dummies(new_customer, columns=categorical_columns, dtype=int)
new_customer = new_customer.reindex(columns=X_train.columns, fill_value=0)

prediction = model.predict(new_customer)

print("\n========== NEW CUSTOMER PREDICTION ==========")
if prediction[0] == 1:
    print("Customer is likely to CHURN")
else:
    print("Customer is likely to STAY")
