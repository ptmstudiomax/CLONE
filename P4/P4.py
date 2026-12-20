import os
import pickle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

os.makedirs("p4_outputs", exist_ok=True)
sns.set_theme(style="whitegrid", palette="Set2")


def load_data() -> pd.DataFrame:
    if os.path.exists("titanic_cleaned.csv"):
        return pd.read_csv("titanic_cleaned.csv")
    try:
        df = sns.load_dataset("titanic")
    except Exception:
        rng = np.random.default_rng(42)
        n = 891
        pclass = rng.choice([1, 2, 3], size=n, p=[0.24, 0.21, 0.55])
        sex = rng.choice(["male", "female"], size=n, p=[0.65, 0.35])
        age = np.clip(rng.normal(29.7, 14.0, size=n), 0.5, 80).round(1)
        sibsp = rng.choice([0, 1, 2, 3], size=n, p=[0.68, 0.23, 0.06, 0.03])
        parch = rng.choice([0, 1, 2], size=n, p=[0.76, 0.14, 0.10])
        embarked = rng.choice(["S", "C", "Q"], size=n, p=[0.72, 0.19, 0.09])
        base_fare = np.where(pclass == 1, 84.0, np.where(pclass == 2, 21.0, 13.5))
        fare = np.round(np.clip(base_fare + rng.normal(0, 15, size=n), 5.0, 512.0), 2)
        logit = -1.1 + 2.3 * (sex == "female") + 1.0 * (pclass == 1) - 0.025 * age
        survived = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
        df = pd.DataFrame(
            {
                "survived": survived,
                "pclass": pclass,
                "sex": sex,
                "age": age,
                "sibsp": sibsp,
                "parch": parch,
                "fare": fare,
                "embarked": embarked,
            }
        )
    df["age"] = df["age"].fillna(df["age"].median())
    df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])
    return df


def main() -> None:
    df = load_data()

    features = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
    X = df[features]
    y = df["survived"].astype(int)

    num_cols = ["pclass", "age", "sibsp", "parch", "fare"]
    cat_cols = ["sex", "embarked"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    }

    rows = []
    fitted = {}
    for name, clf in models.items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", clf)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append(
            {
                "Model": name,
                "Accuracy": round(accuracy_score(y_test, pred), 4),
                "Precision": round(precision_score(y_test, pred, zero_division=0), 4),
                "Recall": round(recall_score(y_test, pred, zero_division=0), 4),
                "F1-Score": round(f1_score(y_test, pred, zero_division=0), 4),
            }
        )
        fitted[name] = (pipe, pred)

    results_df = pd.DataFrame(rows).sort_values("F1-Score", ascending=False)
    print("=== MODEL COMPARISON ===")
    print(results_df.to_string(index=False))

    best_name = results_df.iloc[0]["Model"]
    best_pipe, best_pred = fitted[best_name]
    print(f"\nBest Model: {best_name}")
    print("\n=== CLASSIFICATION REPORT ===")
    print(classification_report(y_test, best_pred, target_names=["Did Not Survive", "Survived"]))

    # Save trained Decision Tree model
    dt_pipe, _ = fitted["Decision Tree"]
    with open("titanic_decision_tree.pkl", "wb") as f:
        pickle.dump(dt_pipe, f)

    # Confusion Matrix chart
    cm = confusion_matrix(y_test, best_pred)
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred: 0", "Pred: 1"],
        yticklabels=["Actual: 0", "Actual: 1"],
    )
    plt.title(f"Confusion Matrix – {best_name}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("p4_outputs/confusion_matrix.png", dpi=150)
    plt.close()

    print("\nSaved titanic_decision_tree.pkl and p4_outputs/confusion_matrix.png")


if __name__ == "__main__":
    main()
