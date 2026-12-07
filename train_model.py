import pandas as pd
import joblib

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# ==========================================
# 1. LOAD DATASET
# ==========================================

data = pd.read_csv("loan.csv")

print("Dataset loaded successfully!")
print(data.head())


# ==========================================
# 2. HANDLE MISSING VALUES
# ==========================================

data["LoanAmount"] = data["LoanAmount"].fillna(
    data["LoanAmount"].median()
)

data["Loan_Amount_Term"] = data["Loan_Amount_Term"].fillna(
    data["Loan_Amount_Term"].median()
)

data["Credit_History"] = data["Credit_History"].fillna(
    data["Credit_History"].median()
)

data["Gender"] = data["Gender"].fillna(data["Gender"].mode()[0])
data["Married"] = data["Married"].fillna(data["Married"].mode()[0])
data["Self_Employed"] = data["Self_Employed"].fillna(
    data["Self_Employed"].mode()[0]
)


# ==========================================
# 3. DROP UNNECESSARY COLUMNS
# ==========================================

data = data.drop(
    columns=["Loan_ID", "Dependents", "CoapplicantIncome"]
)


# ==========================================
# 4. FEATURES AND TARGET
# ==========================================

X = data[
    [
        "Gender",
        "Married",
        "Education",
        "Self_Employed",
        "ApplicantIncome",
        "LoanAmount",
        "Loan_Amount_Term",
        "Credit_History",
        "Property_Area"
    ]
]

y = data["Loan_Status"]


# ==========================================
# 5. CATEGORICAL AND NUMERICAL FEATURES
# ==========================================

categorical_features = [
    "Gender",
    "Married",
    "Education",
    "Self_Employed",
    "Property_Area"
]

numerical_features = [
    "ApplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History"
]


# ==========================================
# 6. PREPROCESSING
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)


# ==========================================
# 7. CREATE MODEL PIPELINE
# ==========================================

model =Pipeline(
    steps=
    [("preprocessor",preprocessor),
     ("classifire",DecisionTreeClassifier(criterion='gini',max_depth=3,random_state=42)
      )])


# ==========================================
# 8. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ==========================================
# 9. TRAIN MODEL
# ==========================================

model.fit(X_train, y_train)

print("\nModel trained successfully!")


# ==========================================
# 10. PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)


# ==========================================
# 11. MODEL EVALUATION
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\n==============================")
print("MODEL RESULTS")
print("==============================")

print("Accuracy:", accuracy)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# ==========================================
# 12. TRAINING / TESTING ACCURACY
# ==========================================

training_accuracy = model.score(X_train, y_train)
testing_accuracy = model.score(X_test, y_test)

print("\nTraining Accuracy:", training_accuracy)
print("Testing Accuracy:", testing_accuracy)


# ==========================================
# 13. SAVE MODEL
# ==========================================

joblib.dump(model, "loan_model.pkl")

print("\nModel saved successfully as loan_model.pkl")