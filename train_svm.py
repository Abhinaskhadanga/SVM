"""Train from the CSV alone. Never load or overwrite a saved estimator."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

DATA = Path(__file__).with_name("loan_approved (1).csv")
TARGET = "Loan_Status (Approved)"
NUMERIC = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]
CATEGORICAL = ["Gender", "Married", "Dependents", "Education", "Self_Employed",
               "Credit_History", "Property_Area"]


def model_search():
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical = make_pipeline(SimpleImputer(strategy="most_frequent"),
                                OneHotEncoder(handle_unknown="ignore"))
    prep = ColumnTransformer([("numeric", numeric, NUMERIC),
                              ("categorical", categorical, CATEGORICAL)])
    pipeline = Pipeline([("prep", prep), ("svc", SVC())])
    # Gamma has no effect on the linear kernel, so skip duplicate candidates.
    penalties = [0.1, 1, 10, 100]
    grid = [
        {"svc__kernel": ["linear"], "svc__C": penalties},
        {"svc__kernel": ["rbf"], "svc__C": penalties, "svc__gamma": ["scale", "auto"]},
    ]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    return GridSearchCV(pipeline, grid, cv=folds, scoring="accuracy", error_score="raise")


def evaluate(path=DATA):
    frame = pd.read_csv(path)
    if set(frame[TARGET].dropna()) != {"N", "Y"} or frame[TARGET].isna().any():
        raise ValueError("Expected both N and Y, with no missing labels.")
    if not frame["Loan_ID"].is_unique or frame["Loan_ID"].isna().any():
        raise ValueError("Loan_ID must uniquely identify each example.")
    # Match the notebook's outer split. Exclude identifiers from the predictors.
    x = frame[NUMERIC + CATEGORICAL]
    y = frame[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )
    search = model_search().fit(x_train, y_train)
    pred = search.predict(x_test)
    baseline = (y_test == y_train.mode().iat[0]).mean()
    matrix = confusion_matrix(y_test, pred, labels=["N", "Y"])
    print(f"Training rows: {len(y_train)} | Test rows: {len(y_test)}")
    print("Chosen parameters:", search.best_params_)
    print(f"Mean validation accuracy: {search.best_score_:.2%}")
    print(f"Majority baseline accuracy: {baseline:.2%}")
    print(f"Test accuracy: {accuracy_score(y_test, pred):.2%}")
    print(f"Macro F1: {f1_score(y_test, pred, average='macro'):.4f}")
    print("Rows: actual N, Y | Columns: predicted N, Y")
    print(matrix)
    return matrix


if __name__ == "__main__":
    evaluate()
