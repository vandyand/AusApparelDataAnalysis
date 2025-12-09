"""Core descriptive statistics and analysis for AAL Q4 2020 sales data."""

from __future__ import annotations

import pandas as pd


def descriptive_stats(df: pd.DataFrame) -> None:
    """Print descriptive statistics for Unit and Sales (overall and segmented)."""

    numeric_cols = ["Unit", "Sales"]

    print("\n=== Overall descriptive statistics (Unit, Sales) ===")
    print(df[numeric_cols].describe(percentiles=[0.25, 0.5, 0.75]).T)

    print("\n=== Overall mode (Unit, Sales) ===")
    print(df[numeric_cols].mode().T)

    print("\n=== State-wise mean and std of Sales ===")
    print(
        df.groupby("State")["Sales"]
        .agg(["mean", "std", "min", "max", "count"])
        .sort_values("mean", ascending=False)
    )

    print("\n=== Group-wise mean and std of Sales ===")
    print(
        df.groupby("Group")["Sales"]
        .agg(["mean", "std", "min", "max", "count"])
        .sort_values("mean", ascending=False)
    )


def segmented_descriptive_stats(df: pd.DataFrame) -> None:
    """Richer segmented statistics for Unit and Sales."""

    numeric_cols = ["Unit", "Sales"]

    print("\n=== Descriptive statistics by State (Unit, Sales) ===")
    print(df.groupby("State")[numeric_cols].describe().transpose())

    print("\n=== Descriptive statistics by Group (Unit, Sales) ===")
    print(df.groupby("Group")[numeric_cols].describe().transpose())


def best_and_worst_states(df: pd.DataFrame) -> None:
    """Identify states with highest and lowest total sales."""

    state_sales = df.groupby("State")["Sales"].sum().sort_values(ascending=False)
    print("\n=== Total Sales by State ===")
    print(state_sales)

    best_state = state_sales.idxmax()
    worst_state = state_sales.idxmin()

    print(f"\nState with highest total sales: {best_state} ({state_sales[best_state]:,.0f})")
    print(f"State with lowest total sales: {worst_state} ({state_sales[worst_state]:,.0f})")


def best_and_worst_groups(df: pd.DataFrame) -> None:
    """Identify best and worst performing groups overall and by state."""

    group_sales = df.groupby("Group")["Sales"].sum().sort_values(ascending=False)
    print("\n=== Total Sales by Group (overall) ===")
    print(group_sales)

    best_group = group_sales.idxmax()
    worst_group = group_sales.idxmin()

    print(f"\nGroup with highest total sales: {best_group} ({group_sales[best_group]:,.0f})")
    print(f"Group with lowest total sales: {worst_group} ({group_sales[worst_group]:,.0f})")

    print("\n=== Total Sales by State and Group ===")
    print(df.groupby(["State", "Group"])["Sales"].sum())


def correlation_analysis(df: pd.DataFrame) -> None:
    """Correlation between Unit and Sales overall and by key segments."""

    print("\n=== Correlation between Unit and Sales (overall) ===")
    overall_corr = df["Unit"].corr(df["Sales"])
    print(f"Overall Pearson correlation: {overall_corr:.3f}")

    print("\n=== Correlation between Unit and Sales by State ===")
    by_state = df.groupby("State").apply(lambda g: g["Unit"].corr(g["Sales"]))
    print(by_state.sort_values(ascending=False))

    print("\n=== Correlation between Unit and Sales by Group ===")
    by_group = df.groupby("Group").apply(lambda g: g["Unit"].corr(g["Sales"]))
    print(by_group.sort_values(ascending=False))


def sales_volatility(df: pd.DataFrame) -> None:
    """Coefficient of variation of Sales by State and Group (sales stability)."""

    print("\n=== Sales volatility by State (coefficient of variation) ===")
    by_state = df.groupby("State")["Sales"].agg(["mean", "std"])
    by_state["cv"] = by_state["std"] / by_state["mean"]
    print(by_state.sort_values("cv"))

    print("\n=== Sales volatility by Group (coefficient of variation) ===")
    by_group = df.groupby("Group")["Sales"].agg(["mean", "std"])
    by_group["cv"] = by_group["std"] / by_group["mean"]
    print(by_group.sort_values("cv"))


def time_based_aggregates(df: pd.DataFrame) -> None:
    """Generate daily, weekly, monthly, and quarterly aggregates and print summaries."""

    print("\n=== Daily total sales ===")
    daily = df.groupby("Date")["Sales"].sum()
    print(daily.head())
    print("\nTop 5 highest-sales days:")
    print(daily.sort_values(ascending=False).head())

    print("\n=== Weekly total sales ===")
    weekly = df.groupby("Week")["Sales"].sum()
    print(weekly.head())
    print("\nTop 5 highest-sales weeks:")
    print(weekly.sort_values(ascending=False).head())

    print("\n=== Monthly total sales ===")
    monthly = df.groupby("Month")["Sales"].sum()
    print(monthly)

    print("\n=== Quarterly total sales ===")
    quarterly = df.groupby("Quarter")["Sales"].sum()
    print(quarterly)

    print("\n=== Time-of-day total sales ===")
    by_time = df.groupby("Time", observed=True)["Sales"].sum()
    print(by_time)

    if "DayOfWeek" in df.columns:
        print("\n=== Average sales by Day-of-week ===")
        by_dow = df.groupby("DayOfWeek")["Sales"].mean().sort_values(ascending=False)
        print(by_dow)


__all__ = [
    "descriptive_stats",
    "segmented_descriptive_stats",
    "best_and_worst_states",
    "best_and_worst_groups",
    "correlation_analysis",
    "sales_volatility",
    "time_based_aggregates",
]
