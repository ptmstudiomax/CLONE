import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

os.makedirs("p3_charts", exist_ok=True)
sns.set_theme(style="whitegrid", palette="Set2")


def create_ecommerce_dataset(n_orders: int = 1500, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    order_dates = rng.choice(dates, size=n_orders)
    customer_ids = [f"C-{cid:03d}" for cid in rng.integers(1, 351, size=n_orders)]

    categories = ["Electronics", "Fashion", "Home & Kitchen", "Beauty", "Books"]
    cat_probs = [0.28, 0.27, 0.20, 0.14, 0.11]
    chosen_cat = rng.choice(categories, size=n_orders, p=cat_probs)

    base_price = {
        "Electronics": 3200,
        "Fashion": 1100,
        "Home & Kitchen": 1800,
        "Beauty": 750,
        "Books": 450,
    }
    regions = ["North", "South", "East", "West"]
    segments = ["Premium", "Regular", "Budget"]

    unit_price = np.array(
        [max(150, round(base_price[c] * rng.uniform(0.65, 1.6), 2)) for c in chosen_cat]
    )
    quantity = rng.choice([1, 2, 3, 4], size=n_orders, p=[0.55, 0.26, 0.13, 0.06])
    revenue = np.round(unit_price * quantity, 2)

    df = pd.DataFrame(
        {
            "order_id": [f"ORD-{10000 + i}" for i in range(n_orders)],
            "order_date": pd.to_datetime(order_dates),
            "customer_id": customer_ids,
            "category": chosen_cat,
            "region": rng.choice(regions, size=n_orders, p=[0.30, 0.26, 0.20, 0.24]),
            "segment": rng.choice(segments, size=n_orders, p=[0.22, 0.50, 0.28]),
            "quantity": quantity,
            "unit_price": unit_price,
            "revenue": revenue,
        }
    )
    df["month"] = df["order_date"].dt.to_period("M").astype(str)
    return df.sort_values("order_date").reset_index(drop=True)


def main() -> None:
    df = create_ecommerce_dataset()
    df.to_csv("ecommerce_sales_data.csv", index=False)

    print("=== E-COMMERCE SALES OVERVIEW ===")
    print(f"Total Orders: {len(df)}")
    print(f"Unique Customers: {df['customer_id'].nunique()}")
    print(f"Total Revenue: ₹{df['revenue'].sum():,.2f}")
    print(f"Average Order Value (AOV): ₹{df['revenue'].mean():,.2f}")

    # Monthly trend
    monthly_rev = df.groupby("month")["revenue"].sum().reset_index()
    print("\n=== TOP 3 REVENUE MONTHS ===")
    print(monthly_rev.sort_values("revenue", ascending=False).head(3).to_string(index=False))

    # Category summary
    cat_summary = (
        df.groupby("category")
        .agg(orders=("order_id", "count"), revenue=("revenue", "sum"))
        .sort_values("revenue", ascending=False)
    )
    print("\n=== REVENUE BY CATEGORY ===")
    print(cat_summary.to_string())

    # Customer segment summary
    seg_summary = (
        df.groupby("segment")
        .agg(orders=("order_id", "count"), revenue=("revenue", "sum"), avg_order=("revenue", "mean"))
        .sort_values("revenue", ascending=False)
        .round(2)
    )
    print("\n=== REVENUE BY CUSTOMER SEGMENT ===")
    print(seg_summary.to_string())

    # Churn proxy: customers with last order > 90 days before year-end
    cutoff = df["order_date"].max() - pd.Timedelta(days=90)
    last_order = df.groupby("customer_id")["order_date"].max()
    churned_count = (last_order < cutoff).sum()
    churn_rate = churned_count / len(last_order) * 100
    print(f"\nEstimated At-Risk / Churned Customers (>90 days inactive): {churned_count} / {len(last_order)} ({churn_rate:.1f}%)")

    # Chart 1: Monthly Revenue Trend
    plt.figure(figsize=(9, 4.6))
    plt.plot(monthly_rev["month"], monthly_rev["revenue"] / 1e5, marker="o", linewidth=2.2)
    plt.title("Monthly E-Commerce Revenue Trend (2025)", fontsize=13, fontweight="bold")
    plt.xlabel("Month")
    plt.ylabel("Revenue (₹ Lakhs)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("p3_charts/01_monthly_revenue_trend.png", dpi=150)
    plt.close()

    # Chart 2: Revenue by Category
    plt.figure(figsize=(7.5, 4.5))
    sns.barplot(x=cat_summary.index, y=cat_summary["revenue"].values / 1e5, hue=cat_summary.index, legend=False)
    plt.title("Total Revenue by Product Category", fontsize=13, fontweight="bold")
    plt.xlabel("Category")
    plt.ylabel("Revenue (₹ Lakhs)")
    plt.tight_layout()
    plt.savefig("p3_charts/02_revenue_by_category.png", dpi=150)
    plt.close()

    # Chart 3: Revenue by Customer Segment & Region
    plt.figure(figsize=(7.5, 4.5))
    pivot = df.pivot_table(values="revenue", index="region", columns="segment", aggfunc="sum") / 1e5
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="YlGn", cbar_kws={"label": "Revenue (₹ Lakhs)"})
    plt.title("Revenue Heatmap: Region vs Customer Segment", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("p3_charts/03_segment_region_heatmap.png", dpi=150)
    plt.close()

    print("\nSaved ecommerce_sales_data.csv and 3 charts inside ./p3_charts/")


if __name__ == "__main__":
    main()
