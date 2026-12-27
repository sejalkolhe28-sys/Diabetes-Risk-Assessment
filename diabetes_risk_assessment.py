
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# -----------------------------------
# 1. Load Dataset
# -----------------------------------

url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"

try:
    df = pd.read_csv(url)
    print("Dataset loaded successfully!")

except Exception as e:
    print("Dataset download failed:", e)
    print("Please place diabetes.csv in the same folder as this script.")

    df = pd.read_csv("diabetes.csv")

print("\nDataset Shape:", df.shape)
print("\nFirst 5 Records:")
print(df.head())

# -----------------------------------
# 2. Explore Dataset
# -----------------------------------

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nOutcome Distribution:")
print(df["Outcome"].value_counts())

# -----------------------------------
# 3. Data Preprocessing
# -----------------------------------

columns_to_fix = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

for column in columns_to_fix:
    df[column] = df[column].replace(0, np.nan)
    df[column] = df[column].fillna(df[column].median())

print("\nData cleaning completed!")

# -----------------------------------
# 4. Separate Features and Target
# -----------------------------------

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# -----------------------------------
# 5. Split Dataset
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", X_train.shape[0])
print("Testing Records:", X_test.shape[0])

# -----------------------------------
# 6. Feature Scaling
# -----------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeature scaling completed!")

# -----------------------------------
# 7. Train Model
# -----------------------------------

model = LogisticRegression(max_iter=1000)

model.fit(X_train_scaled, y_train)

print("\nModel trained successfully!")

# -----------------------------------
# 8. Model Evaluation
# -----------------------------------

y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:",
      round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

# -----------------------------------
# 9. Confusion Matrix
# -----------------------------------

cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Diabetes", "Diabetes"]
)

display.plot(cmap="Blues")

plt.title("Diabetes Classification - Confusion Matrix")
plt.show()

# -----------------------------------
# 10. Sample Prediction
# -----------------------------------

sample = pd.DataFrame([{
    "Pregnancies": 2,
    "Glucose": 120,
    "BloodPressure": 70,
    "SkinThickness": 25,
    "Insulin": 80,
    "BMI": 28.5,
    "DiabetesPedigreeFunction": 0.5,
    "Age": 30
}])

sample_scaled = scaler.transform(sample)

prediction = model.predict(sample_scaled)[0]

print("\nSample Prediction:")

if prediction == 1:
    print("Predicted Class: Diabetes")
else:
    print("Predicted Class: Non-Diabetes")

print("\nProject execution completed!")
print("Note: This is an educational model, not a medical diagnostic tool.")
