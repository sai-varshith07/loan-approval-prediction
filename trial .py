import pandas as pd
import joblib

# ==========================================
# MACHINE LEARNING ALGORITHMS
# ==========================================

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier

# ==========================================
# PREPROCESSING
# ==========================================

from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_val_score

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from sklearn.pipeline import Pipeline

# ==========================================
# EVALUATION
# ==========================================

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ==========================================
# 1. LOAD DATASET
# ==========================================

data = pd.read_csv("loan.csv")

print("==========================================")
print("DATASET LOADED SUCCESSFULLY")
print("==========================================")

print(data.head())

print("\nDataset Shape:")
print(data.shape)


# ==========================================
# 2. HANDLE MISSING VALUES
# ==========================================

# Numerical columns

data["LoanAmount"] = data["LoanAmount"].fillna(
    data["LoanAmount"].median()
)

data["Loan_Amount_Term"] = data["Loan_Amount_Term"].fillna(
    data["Loan_Amount_Term"].median()
)

data["Credit_History"] = data["Credit_History"].fillna(
    data["Credit_History"].median()
)


# Categorical columns

data["Gender"] = data["Gender"].fillna(
    data["Gender"].mode()[0]
)

data["Married"] = data["Married"].fillna(
    data["Married"].mode()[0]
)

data["Self_Employed"] = data["Self_Employed"].fillna(
    data["Self_Employed"].mode()[0]
)


print("\nMissing values handled successfully!")


# ==========================================
# 3. DROP UNNECESSARY COLUMNS
# ==========================================

data = data.drop(
    columns=[
        "Loan_ID",
        "Dependents",
        "CoapplicantIncome"
    ]
)


print("\nUnnecessary columns removed!")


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
# 5. CATEGORICAL FEATURES
# ==========================================

categorical_features = [
    "Gender",
    "Married",
    "Education",
    "Self_Employed",
    "Property_Area"
]


# ==========================================
# 6. NUMERICAL FEATURES
# ==========================================

numerical_features = [
    "ApplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History"
]


# ==========================================
# 7. PREPROCESSING
# ==========================================

preprocessor = ColumnTransformer(

    transformers=[

        (
            "categorical",

            OneHotEncoder(
                handle_unknown="ignore"
            ),

            categorical_features
        )

    ],

    remainder="passthrough"
)


# ==========================================
# 8. TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=42,

    stratify=y
)


print("\n==========================================")
print("TRAIN / TEST SPLIT")
print("==========================================")

print("Training data:", X_train.shape)
print("Testing data :", X_test.shape)


# ==========================================
# 9. CREATE MACHINE LEARNING MODELS
# ==========================================

models = {

    "Logistic Regression":
        LogisticRegression(
            max_iter=1000
        ),

    "Decision Tree":
        DecisionTreeClassifier(
            criterion="gini",
            max_depth=3,
            random_state=42
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=200,
            random_state=42
        ),

    "KNN":
        KNeighborsClassifier(
            n_neighbors=5
        ),

    "SVM":
        SVC(
            random_state=42
        ),

    "Gradient Boosting":
        GradientBoostingClassifier(
            random_state=42
        )
}


# ==========================================
# 10. CROSS VALIDATION
# ==========================================

cv = StratifiedKFold(

    n_splits=5,

    shuffle=True,

    random_state=42
)


# ==========================================
# 11. STORE RESULTS
# ==========================================

results = []

trained_models = {}


# ==========================================
# 12. TRAIN AND TEST EVERY MODEL
# ==========================================

for name, classifier in models.items():

    print("\n")
    print("==========================================")
    print(name)
    print("==========================================")


    # --------------------------------------
    # Create pipeline
    # --------------------------------------

    model = Pipeline(

        steps=[

            (
                "preprocessor",
                preprocessor
            ),

            (
                "classifier",
                classifier
            )

        ]
    )


    # --------------------------------------
    # Train model
    # --------------------------------------

    model.fit(
        X_train,
        y_train
    )


    # --------------------------------------
    # Prediction
    # --------------------------------------

    y_pred = model.predict(
        X_test
    )


    # --------------------------------------
    # Evaluation
    # --------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        pos_label="Y"
    )

    recall = recall_score(
        y_test,
        y_pred,
        pos_label="Y"
    )

    f1 = f1_score(
        y_test,
        y_pred,
        pos_label="Y"
    )


    # --------------------------------------
    # Cross Validation
    # --------------------------------------

    cv_scores = cross_val_score(

        model,

        X,

        y,

        cv=cv,

        scoring="f1"
    )

    cv_f1 = cv_scores.mean()


    # --------------------------------------
    # Store results
    # --------------------------------------

    results.append({

        "Algorithm": name,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1 Score": f1,

        "CV F1 Score": cv_f1

    })


    # Store trained model

    trained_models[name] = model


    # --------------------------------------
    # Print results
    # --------------------------------------

    print("\nAccuracy:")
    print(round(accuracy, 4))


    print("\nPrecision:")
    print(round(precision, 4))


    print("\nRecall:")
    print(round(recall, 4))


    print("\nF1 Score:")
    print(round(f1, 4))


    print("\nCross Validation F1 Score:")
    print(round(cv_f1, 4))


    # --------------------------------------
    # Confusion Matrix
    # --------------------------------------

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            y_test,
            y_pred
        )
    )


# ==========================================
# 13. CREATE RESULTS TABLE
# ==========================================

results_df = pd.DataFrame(
    results
)


# ==========================================
# 14. SORT BY F1 SCORE
# ==========================================

results_df = results_df.sort_values(

    by="F1 Score",

    ascending=False
)


print("\n\n")
print("==========================================")
print("MODEL COMPARISON")
print("==========================================")

print(
    results_df.to_string(
        index=False
    )
)


# ==========================================
# 15. FIND BEST MODEL
# ==========================================

best_algorithm = results_df.iloc[0]["Algorithm"]

best_f1 = results_df.iloc[0]["F1 Score"]


print("\n")
print("==========================================")
print("BEST MODEL")
print("==========================================")


print(
    "Best Algorithm:",
    best_algorithm
)

print(
    "Best F1 Score:",
    round(best_f1, 4)
)


# ==========================================
# 16. GET BEST MODEL
# ==========================================

best_model = trained_models[
    best_algorithm
]


# ==========================================
# 17. FINAL EVALUATION
# ==========================================

final_predictions = best_model.predict(
    X_test
)


print("\n")
print("==========================================")
print("FINAL MODEL EVALUATION")
print("==========================================")


print("\nAccuracy:")

print(
    accuracy_score(
        y_test,
        final_predictions
    )
)


print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        final_predictions
    )
)


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        final_predictions
    )
)


# ==========================================
# 18. TRAINING ACCURACY
# ==========================================

training_accuracy = best_model.score(
    X_train,
    y_train
)


# ==========================================
# 19. TESTING ACCURACY
# ==========================================

testing_accuracy = best_model.score(
    X_test,
    y_test
)


print("\n")
print("==========================================")
print("TRAINING / TESTING ACCURACY")
print("==========================================")


print(
    "Training Accuracy:",
    round(training_accuracy, 4)
)

print(
    "Testing Accuracy :",
    round(testing_accuracy, 4)
)


# ==========================================
# 20. SAVE BEST MODEL
# ==========================================

joblib.dump(

    best_model,

    "loan_model.pkl"

)


print("\n")
print("==========================================")
print("MODEL SAVED")
print("==========================================")


print(
    "Best model saved as: loan_model.pkl"
)

print(
    "Algorithm saved:",
    best_algorithm
)

print("\nProcess completed successfully!")