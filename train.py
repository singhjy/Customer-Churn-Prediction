# Train & Serialize the pipeline

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
import joblib

# Load and clean data
def load_data(file_path):
    df = pd.read_csv(file_path)

    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    return df

def train_model(df):

    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"].map({"Yes": 1, "No": 0}) 

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Separate numeric and categorical columns

    numeric_features = ["tenure", "MonthlyCharges", "TotalCharges"]
    
    categorical_features = [col for col in X.columns if col not in numeric_features]

    # Build ColumnTransformer (passthrough keeps numeric columns as-is)
    # Build preprocessing + model pipeline

    preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numeric_features),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_features,
        ),
        ]
        )
    
    # Pipeline (pass a list of tuples giving each step a clean, predictable name)

    clf = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            DecisionTreeClassifier(
                max_depth=5,  # Prevents unconstrained overfitting
                min_samples_leaf=20,
                random_state=42,
            ),
        ),
        ]
        )
    
    # Fit, evaluate, and save the full pipeline
    clf.fit(X_train, y_train)
    print(f"Train Accuracy: {clf.score(X_train, y_train):.4f}")
    print(f"Test Accuracy:  {clf.score(X_test, y_test):.4f}")

    y_preds = clf.predict(X_test)

    # Predict the probabilities for the positive class (class 1)
    y_probs = clf.predict_proba(X_test)[:,1]

    return clf

def save_model(trained_model):

    # Save the complete artifact (model) to your disk
    joblib.dump(trained_model, "model_decisiontree.joblib")

df = load_data("WA_Fn-UseC_-Telco-Customer-Churn.csv")
pipeline = train_model(df)
save_model(pipeline)