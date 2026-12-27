# Diabetes Risk Assessment Using Machine Learning

## About the Project
This project uses Machine Learning to classify diabetes-related records into two categories: Diabetes (1) and Non-Diabetes (0).

It uses the Pima Indians Diabetes dataset and Logistic Regression to build a simple classification model.

## Technologies Used
- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Machine Learning Algorithm
**Logistic Regression**

Logistic Regression is a supervised machine learning algorithm used for classification problems.

## Dataset
The project uses the Pima Indians Diabetes dataset, containing 768 records and 8 input features.

Features include:
- Pregnancies
- Glucose
- BloodPressure
- SkinThickness
- Insulin
- BMI
- DiabetesPedigreeFunction
- Age

Target column: `Outcome`

- 0 = Non-Diabetes
- 1 = Diabetes

## Project Workflow
1. Import required libraries.
2. Load the dataset.
3. Explore the dataset.
4. Handle invalid zero values.
5. Separate features and target.
6. Split data into training and testing sets.
7. Apply feature scaling.
8. Train the Logistic Regression model.
9. Evaluate model performance.
10. Generate a sample prediction.

## Model Evaluation
The model is evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## How to Run
1. Clone or download this repository.
2. Install the required libraries:
   `pip install pandas numpy matplotlib scikit-learn`
3. Run:
   `python diabetes_risk_assessment.py`

## Project Files
- `diabetes_risk_assessment.py` – Python source code.
- `Diabetes_Risk_Assessment.ipynb` – Google Colab notebook.

## Disclaimer
This project is developed for educational and learning purposes only. It is not a clinically validated medical diagnostic system and must not be used to diagnose diabetes or make healthcare decisions.

## Author
Machine Learning Project – Diabetes Risk Assessment
