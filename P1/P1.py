import numpy as np
import pandas as pd
import seaborn as sns


def load_titanic_data() -> pd.DataFrame:
    """Load Titanic dataset from Seaborn, or generate a realistic offline copy."""
    try:
        df = sns.load_dataset("titanic")
        print("Loaded classic Titanic dataset via Seaborn.")
        return df
    except Exception:
        print("Could not download dataset online; using built-in synthetic Titanic dataset.")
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

        logit = (
            -1.1
            + 2.3 * (sex == "female")
            + 1.0 * (pclass == 1)
            + 0.3 * (pclass == 2)
            - 0.025 * age
        )
        prob = 1 / (1 + np.exp(-logit))
        survived = (rng.random(n) < prob).astype(int)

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
        # Inject realistic missing values for cleaning demonstration
        df.loc[rng.choice(n, 177, replace=False), "age"] = np.nan
        df.loc[rng.choice(n, 2, replace=False), "embarked"] = np.nan
        return df


def main() -> None:
    df = load_titanic_data()

    print("\n=== 1. DATASET SHAPE & COLUMNS ===")
    print(f"Shape: {df.shape}")
    print("Columns:", list(df.columns))

    print("\n=== 2. FIRST 5 ROWS ===")
    print(df[["survived", "pclass", "sex", "age", "fare", "embarked"]].head())

    print("\n=== 3. MISSING VALUES BEFORE CLEANING ===")
    missing = df.isna().sum()
    print(missing[missing > 0])

    # Data Cleaning
    cleaned = df.copy()
    cleaned["age"] = cleaned["age"].fillna(cleaned["age"].median())
    cleaned["embarked"] = cleaned["embarked"].fillna(cleaned["embarked"].mode()[0])
    cleaned["family_size"] = cleaned["sibsp"] + cleaned["parch"] + 1

    print("\n=== 4. SUMMARY STATISTICS (NUMERIC) ===")
    print(cleaned[["survived", "pclass", "age", "fare", "family_size"]].describe().round(2))

    print("\n=== 5. KEY SURVIVAL INSIGHTS ===")
    print(f"Overall Survival Rate: {cleaned['survived'].mean() * 100:.2f}%")

    print("\nSurvival Rate by Gender (%):")
    print((cleaned.groupby("sex")["survived"].mean() * 100).round(2))

    print("\nSurvival Rate by Passenger Class (%):")
    print((cleaned.groupby("pclass")["survived"].mean() * 100).round(2))

    print("\nSurvival Rate by Embarkation Port (%):")
    print((cleaned.groupby("embarked")["survived"].mean() * 100).round(2))

    # Age group analysis
    cleaned["age_group"] = pd.cut(
        cleaned["age"],
        bins=[0, 12, 18, 35, 60, 100],
        labels=["Child (0-12)", "Teen (13-18)", "Young Adult (19-35)", "Adult (36-60)", "Senior (60+)"],
    )
    print("\nSurvival Rate by Age Group (%):")
    print((cleaned.groupby("age_group", observed=False)["survived"].mean() * 100).round(2))

    cleaned.to_csv("titanic_cleaned.csv", index=False)
    print("\nSaved cleaned dataset to titanic_cleaned.csv")


if __name__ == "__main__":
    main()
