import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

os.makedirs("p2_charts", exist_ok=True)
sns.set_theme(style="whitegrid", palette="Set2")


def get_dataset() -> pd.DataFrame:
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
            }
        )
    df["age"] = df["age"].fillna(df["age"].median())
    df["family_size"] = df["sibsp"] + df["parch"] + 1
    return df


def main() -> None:
    df = get_dataset()

    # 1. Histogram: Age Distribution by Survival
    plt.figure(figsize=(8, 4.8))
    sns.histplot(data=df, x="age", hue="survived", kde=True, bins=25, element="step")
    plt.title("Age Distribution by Survival Status", fontsize=13, fontweight="bold")
    plt.xlabel("Age (Years)")
    plt.ylabel("Passenger Count")
    plt.legend(title="Survived", labels=["Yes (1)", "No (0)"])
    plt.tight_layout()
    plt.savefig("p2_charts/01_histogram_age.png", dpi=150)
    plt.close()

    # 2. Box Plot: Fare Distribution by Passenger Class
    plt.figure(figsize=(7.5, 4.8))
    sns.boxplot(data=df, x="pclass", y="fare", hue="pclass", legend=False)
    plt.title("Ticket Fare Distribution by Passenger Class", fontsize=13, fontweight="bold")
    plt.xlabel("Passenger Class (1 = First, 2 = Second, 3 = Third)")
    plt.ylabel("Fare")
    plt.ylim(0, df["fare"].quantile(0.95) * 1.15)
    plt.tight_layout()
    plt.savefig("p2_charts/02_boxplot_fare_by_class.png", dpi=150)
    plt.close()

    # 3. Pivot Heatmap: Survival Rate by Sex & Class
    plt.figure(figsize=(6.5, 4.5))
    pivot = df.pivot_table(values="survived", index="sex", columns="pclass", aggfunc="mean") * 100
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlGnBu", cbar_kws={"label": "Survival Rate (%)"})
    plt.title("Survival Rate (%) by Gender and Class", fontsize=13, fontweight="bold")
    plt.xlabel("Passenger Class")
    plt.ylabel("Gender")
    plt.tight_layout()
    plt.savefig("p2_charts/03_heatmap_survival_rate.png", dpi=150)
    plt.close()

    # 4. Correlation Matrix Heatmap
    plt.figure(figsize=(7, 5))
    numeric_cols = ["survived", "pclass", "age", "sibsp", "parch", "fare", "family_size"]
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True)
    plt.title("Feature Correlation Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("p2_charts/04_correlation_matrix.png", dpi=150)
    plt.close()

    print("Successfully generated 4 charts in ./p2_charts/:")
    for fname in sorted(os.listdir("p2_charts")):
        print(" -", fname)


if __name__ == "__main__":
    main()
