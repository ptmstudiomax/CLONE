import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

MODEL_PATH = "titanic_decision_tree.pkl"


@st.cache_resource
def load_or_train_model() -> Pipeline:
    """Load saved Decision Tree model, or train a fallback model."""
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)

    # Standalone fallback if saved model file is not present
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

    X = pd.DataFrame(
        {
            "pclass": pclass,
            "sex": sex,
            "age": age,
            "sibsp": sibsp,
            "parch": parch,
            "fare": fare,
            "embarked": embarked,
        }
    )
    y = survived

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["pclass", "age", "sibsp", "parch", "fare"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["sex", "embarked"]),
        ]
    )
    pipe = Pipeline(
        [
            ("preprocess", preprocessor),
            ("model", DecisionTreeClassifier(max_depth=5, random_state=42)),
        ]
    )
    pipe.fit(X, y)
    return pipe


def main() -> None:
    st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")
    st.title("🚢 Titanic Survival Predictor")
    st.caption("Interactive Machine Learning Web App")

    model = load_or_train_model()

    st.subheader("Enter Passenger Details")
    col1, col2 = st.columns(2)
    with col1:
        pclass = st.selectbox("Passenger Class", [1, 2, 3], format_func=lambda x: f"Class {x}")
        sex = st.selectbox("Gender", ["female", "male"])
        age = st.slider("Age (Years)", min_value=1, max_value=80, value=25)
    with col2:
        sibsp = st.slider("Siblings / Spouses Aboard", min_value=0, max_value=5, value=0)
        parch = st.slider("Parents / Children Aboard", min_value=0, max_value=5, value=0)
        fare = st.slider("Ticket Fare ($)", min_value=5, max_value=250, value=32)

    embarked = st.selectbox(
        "Port of Embarkation",
        ["S", "C", "Q"],
        format_func=lambda x: {"S": "Southampton (S)", "C": "Cherbourg (C)", "Q": "Queenstown (Q)"}[x],
    )

    input_df = pd.DataFrame(
        [
            {
                "pclass": pclass,
                "sex": sex,
                "age": age,
                "sibsp": sibsp,
                "parch": parch,
                "fare": float(fare),
                "embarked": embarked,
            }
        ]
    )

    if st.button("Predict Survival", type="primary", use_container_width=True):
        prediction = int(model.predict(input_df)[0])
        proba = float(model.predict_proba(input_df)[0][1])

        st.divider()
        if prediction == 1:
            st.success(f"Prediction: **LIKELY TO SURVIVE** (Confidence: {proba * 100:.1f}%)")
        else:
            st.error(f"Prediction: **UNLIKELY TO SURVIVE** (Survival Probability: {proba * 100:.1f}%)")
        st.progress(min(max(proba, 0.0), 1.0))


if __name__ == "__main__":
    main()
