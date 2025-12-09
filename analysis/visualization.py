"""Visualization utilities for AAL Q4 2020 sales data.

Designed to work both in notebooks and in a Sixel-capable terminal.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import pandas as pd


# Global Matplotlib configuration – avoid scientific notation and use readable ticks
mpl.rcParams["axes.formatter.useoffset"] = False
mpl.rcParams["axes.formatter.limits"] = (-3, 5)

sns.set_theme(style="whitegrid")


def _format_axis_currency_millions(ax: plt.Axes) -> None:
    """Format Y axis as currency in millions, e.g. $112.1M."""

    ax.yaxis.set_major_formatter(
        ticker.FuncFormatter(lambda x, _pos: f"${x / 1e6:.1f}M")
    )


def _format_axis_currency_thousands(ax: plt.Axes) -> None:
    """Format Y axis as currency in thousands, e.g. $45K."""

    ax.yaxis.set_major_formatter(
        ticker.FuncFormatter(lambda x, _pos: f"${x / 1e3:.0f}K")
    )


def _add_bar_labels(ax: plt.Axes, fmt: str = "{:.0f}", as_millions: bool = False) -> None:
    """Attach numeric labels to all bar containers on a bar plot."""

    for container in ax.containers:
        values = container.datavalues
        if as_millions:
            labels = [f"${v / 1e6:.1f}M" for v in values]
        else:
            labels = [fmt.format(v) for v in values]
        ax.bar_label(container, labels=labels, padding=3)


def state_group_sales_heatmap(df: pd.DataFrame) -> None:
    """Heatmap of total sales by State and Group with non-overlapping labels."""

    base_pivot = df.pivot_table(
        index="State", columns="Group", values="Sales", aggfunc="sum", observed=True
    )

    # Sort by total revenue (descending)
    base_pivot["Total"] = base_pivot.sum(axis=1)
    base_pivot = base_pivot.sort_values("Total", ascending=False)
    base_pivot = base_pivot.drop(columns=["Total"])

    pivot = base_pivot.copy()
    grand_total = float(pivot.values.sum())
    pct_pivot = (pivot / grand_total) * 100.0

    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(1, 1, left=0.15, right=0.88, top=0.92, bottom=0.12)
    ax = fig.add_subplot(gs[0, 0])

    # Create annotation array with value + percentage
    annot_text = np.empty_like(pivot, dtype=object)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.iloc[i, j]
            pct = pct_pivot.iloc[i, j]
            annot_text[i, j] = f"${val/1e6:.1f}M\n({pct:.1f}%)"

    # Plot heatmap via imshow for fine layout control
    im = ax.imshow(pivot.values, cmap="YlOrRd", aspect="auto")

    # Ticks BEFORE annotations to avoid overlap issues
    ax.set_xticks(np.arange(pivot.shape[1]))
    ax.set_yticks(np.arange(pivot.shape[0]))
    ax.set_xticklabels(pivot.columns, fontsize=11, fontweight="bold")
    ax.set_yticklabels(pivot.index, fontsize=11, fontweight="bold")

    # Cell annotations with white background to keep text legible
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(
                j,
                i,
                annot_text[i, j],
                ha="center",
                va="center",
                color="black",
                fontsize=9,
                fontweight="bold",
                bbox=dict(
                    boxstyle="round,pad=0.4",
                    facecolor="white",
                    alpha=0.85,
                    edgecolor="gray",
                    linewidth=0.5,
                ),
            )

    # Row totals placed to the right, outside heatmap
    row_totals = pivot.sum(axis=1)
    for i, (state, total) in enumerate(row_totals.items()):
        pct = (total / grand_total) * 100.0
        ax.text(
            pivot.shape[1] + 0.8,
            i,
            f"${total/1e6:.1f}M ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor="lightyellow",
                alpha=0.9,
                edgecolor="orange",
                linewidth=1,
            ),
        )

    # Column totals placed above, outside heatmap
    col_totals = pivot.sum(axis=0)
    for j, (group, total) in enumerate(col_totals.items()):
        pct = (total / grand_total) * 100.0
        ax.text(
            j,
            -0.8,
            f"${total/1e6:.1f}M\n({pct:.1f}%)",
            ha="center",
            va="top",
            fontsize=9,
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor="lightblue",
                alpha=0.9,
                edgecolor="blue",
                linewidth=1,
            ),
        )

    # Colorbar with padding so labels are not obscured
    cbar = plt.colorbar(im, ax=ax, pad=0.15, fraction=0.046)
    cbar.set_label("Sales ($)", rotation=270, labelpad=25, fontweight="bold", fontsize=11)
    cbar.ax.yaxis.set_major_formatter(
        ticker.FuncFormatter(lambda x, _p: f"${x/1e6:.0f}M")
    )

    # Highlight top-3 states (rows) with a dashed border
    top_n = min(3, pivot.shape[0])
    for i in range(top_n):
        ax.add_patch(
            plt.Rectangle(
                (-0.5, i - 0.5),
                pivot.shape[1],
                1,
                fill=False,
                edgecolor="gold",
                linewidth=2.5,
                linestyle="--",
            )
        )

    # Dynamic title with top state and gap to second
    state_totals = base_pivot.sum(axis=1)
    top_state = state_totals.sort_values(ascending=False).index[0]
    top_val = state_totals[top_state]
    if len(state_totals) > 1:
        second_val = state_totals.sort_values(ascending=False).iloc[1]
        gap_pct = (top_val / second_val - 1.0) * 100.0
        subtitle = (
            f"{top_state} leads with ${top_val/1e6:.1f}M "
            f"({top_val/grand_total:.1%} of total), "
            f"≈{gap_pct:.0f}% ahead of next state"
        )
    else:
        subtitle = (
            f"{top_state} accounts for ${top_val/1e6:.1f}M "
            f"({top_val/grand_total:.1%} of total)"
        )

    ax.tick_params(top=False, bottom=False, left=False, right=False)
    ax.set_title(
        "Q4 2020 Sales by State and Customer Group (Sorted by Total Revenue)\n"
        + subtitle,
        fontsize=13,
        fontweight="bold",
        pad=20,
    )
    ax.set_xlabel("Customer Group", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("State", fontsize=11, fontweight="bold", labelpad=10)

    plt.savefig("state_group_heatmap_fixed.png", dpi=300, bbox_inches="tight")
    plt.show()


def time_of_day_sales_bar(df: pd.DataFrame) -> None:
    """Bar plot of sales by time of day."""

    by_time = (
        df.groupby("Time", observed=True)["Sales"]
        .sum()
        .reindex(df["Time"].cat.categories)
    )

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(
        by_time.index,
        by_time.values,
        color=["#1f77b4", "#2ca02c", "#ff7f0e"],
        width=0.6,
        edgecolor="black",
        linewidth=1.0,
    )

    _format_axis_currency_millions(ax)

    # Value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"${height/1e6:.1f}M",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )

    # Percentage difference vs overall mean
    overall_mean = by_time.values.mean()
    for val, bar in zip(by_time.values, bars):
        pct_diff = (val - overall_mean) / overall_mean * 100.0
        color = "green" if pct_diff >= 0 else "red"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val * 0.5,
            f"{pct_diff:+.1f}%",
            ha="center",
            va="center",
            fontweight="bold",
            fontsize=9,
            color=color,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
        )

    ax.set_xlabel("Time of Day", fontsize=11, fontweight="bold")
    ax.set_ylabel("Total Sales", fontsize=11, fontweight="bold")
    ax.set_title(
        "Q4 2020 Total Sales by Time of Day\n"
        "Morning leads slightly despite a balanced distribution",
        fontsize=12,
        fontweight="bold",
        pad=16,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_ylim(0, max(by_time.values) * 1.15)

    plt.tight_layout()
    plt.show()


def state_time_sales_heatmap(df: pd.DataFrame) -> None:
    """Heatmap of total sales by State and Time-of-day with non-overlapping labels."""

    base_pivot = df.pivot_table(
        index="State", columns="Time", values="Sales", aggfunc="sum", observed=True
    )

    # Sort states by total revenue
    base_pivot["Total"] = base_pivot.sum(axis=1)
    base_pivot = base_pivot.sort_values("Total", ascending=False)
    base_pivot = base_pivot.drop(columns=["Total"])

    pivot = base_pivot.copy()
    grand_total = float(pivot.values.sum())
    pct_pivot = (pivot / grand_total) * 100.0

    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(1, 1, left=0.15, right=0.87, top=0.92, bottom=0.12)
    ax = fig.add_subplot(gs[0, 0])

    # Create annotation array with smaller font (multiple lines)
    annot_text = np.empty_like(pivot, dtype=object)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.iloc[i, j]
            pct = pct_pivot.iloc[i, j]
            annot_text[i, j] = f"${val/1e6:.1f}M\n({pct:.1f}%)"

    # Plot
    im = ax.imshow(pivot.values, cmap="Greens", aspect="auto")

    # Ticks BEFORE annotations
    ax.set_xticks(np.arange(pivot.shape[1]))
    ax.set_yticks(np.arange(pivot.shape[0]))
    ax.set_xticklabels(pivot.columns, fontsize=11, fontweight="bold")
    ax.set_yticklabels(pivot.index, fontsize=11, fontweight="bold")

    # Cell annotations
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(
                j,
                i,
                annot_text[i, j],
                ha="center",
                va="center",
                color="black",
                fontsize=8.5,
                fontweight="bold",
                bbox=dict(
                    boxstyle="round,pad=0.35",
                    facecolor="white",
                    alpha=0.85,
                    edgecolor="darkgray",
                    linewidth=0.5,
                ),
            )

    # Row totals (far right) with "Best" time-of-day
    row_totals = pivot.sum(axis=1)
    for i, (state, total) in enumerate(row_totals.items()):
        pct = (total / grand_total) * 100.0
        best_time = pivot.iloc[i].idxmax()
        ax.text(
            pivot.shape[1] + 0.8,
            i,
            f"${total/1e6:.1f}M\n({pct:.1f}%)\nBest: {best_time}",
            va="center",
            ha="left",
            fontsize=8,
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor="#fffacd",
                alpha=0.9,
                edgecolor="orange",
                linewidth=1,
            ),
        )

    # Column totals (top)
    col_totals = pivot.sum(axis=0)
    for j, (time_label, total) in enumerate(col_totals.items()):
        pct = (total / grand_total) * 100.0
        ax.text(
            j,
            -0.7,
            f"${total/1e6:.1f}M\n({pct:.1f}%)",
            ha="center",
            va="top",
            fontsize=8,
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor="lightblue",
                alpha=0.9,
                edgecolor="blue",
                linewidth=1,
            ),
        )

    # Colorbar with proper spacing
    cbar = plt.colorbar(im, ax=ax, pad=0.15, fraction=0.046)
    cbar.set_label(
        "Sales ($)", rotation=270, labelpad=25, fontweight="bold", fontsize=11
    )
    cbar.ax.yaxis.set_major_formatter(
        ticker.FuncFormatter(lambda x, _p: f"${x/1e6:.0f}M")
    )

    ax.tick_params(top=False, bottom=False, left=False, right=False)
    ax.set_title(
        "Q4 2020 Sales by State and Time-of-day (Peak Hours Analysis)\n"
        "Morning and Afternoon dominate; VIC strong across all periods",
        fontsize=13,
        fontweight="bold",
        pad=20,
    )
    ax.set_xlabel("Time of Day", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("State", fontsize=11, fontweight="bold", labelpad=10)

    plt.savefig("state_time_heatmap_fixed.png", dpi=300, bbox_inches="tight")
    plt.show()

    # Print actionable summary: best time and peak/off-peak ratio per state
    print("\n=== Best time-of-day per State (by total sales) ===")
    best_times = pivot.idxmax(axis=1)
    for state, best_time in best_times.items():
        row = pivot.loc[state]
        peak = row.max()
        off_peak = row.min()
        ratio = peak / off_peak if off_peak > 0 else float("inf")
        print(
            f"{state}: best = {best_time}, "
            f"peak={peak:,.0f}, off-peak={off_peak:,.0f}, "
            f"peak/off-peak ratio={ratio:.2f}"
        )


def state_sales_boxplot(df: pd.DataFrame) -> None:
    """Boxplot of Sales distribution by State."""

    # Order states by median sales (high to low)
    order = (
        df.groupby("State")["Sales"]
        .median()
        .sort_values(ascending=False)
        .index
    )

    plt.figure(figsize=(8, 4))
    ax = sns.boxplot(data=df, x="State", y="Sales", order=order)
    _format_axis_currency_thousands(ax)

    # Overall median reference line
    overall_median = df["Sales"].median()
    ax.axhline(overall_median, linestyle="--", color="red", alpha=0.7, label="Overall median")

    # Append sample size to x tick labels
    counts = df["State"].value_counts()
    ax.set_xticklabels(
        [f"{state}\n(n={counts[state]})" for state in order]
    )

    ax.set_title("Sales Distribution by State (sorted by median)\n"
                 "Red dashed line = overall median")
    ax.set_xlabel("State")
    ax.set_ylabel("Sales")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.show()


def group_sales_boxplot(df: pd.DataFrame) -> None:
    """Distribution of Sales by Group with supporting statistics table."""

    fig = plt.figure(figsize=(12, 7))
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1], hspace=0.3, wspace=0.3)

    # Left: Violin plot with inner box
    ax1 = fig.add_subplot(gs[0, 0])
    sns.violinplot(
        data=df,
        x="Group",
        y="Sales",
        palette="Set2",
        inner="box",
        linewidth=2,
        ax=ax1,
    )
    _format_axis_currency_thousands(ax1)
    ax1.set_title(
        "Sales Distribution by Customer Group (Violin)", fontsize=12, fontweight="bold"
    )
    ax1.set_xlabel("")
    ax1.set_ylabel("Sales per Transaction", fontsize=10, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)

    # Right: Boxplot without outliers
    ax2 = fig.add_subplot(gs[0, 1])
    sns.boxplot(
        data=df,
        x="Group",
        y="Sales",
        palette="Set2",
        showfliers=False,
        ax=ax2,
    )
    _format_axis_currency_thousands(ax2)
    ax2.set_title(
        "Sales Distribution by Customer Group (Box, no outliers)",
        fontsize=12,
        fontweight="bold",
    )
    ax2.set_xlabel("")
    ax2.set_ylabel("")
    ax2.grid(axis="y", alpha=0.3)

    # Bottom: summary statistics table
    ax3 = fig.add_subplot(gs[1, :])
    ax3.axis("tight")
    ax3.axis("off")

    stats_rows = []
    groups = sorted(df["Group"].unique())
    for group in groups:
        subset = df[df["Group"] == group]["Sales"]
        stats_rows.append(
            [
                group,
                f"${subset.mean():,.0f}",
                f"${subset.median():,.0f}",
                f"${subset.std():,.0f}",
                f"${subset.min():,.0f}",
                f"${subset.max():,.0f}",
                f"{len(subset):,}",
            ]
        )

    table = ax3.table(
        cellText=stats_rows,
        colLabels=["Group", "Mean", "Median", "Std Dev", "Min", "Max", "Count"],
        cellLoc="center",
        loc="center",
        colWidths=[0.13, 0.16, 0.16, 0.16, 0.12, 0.12, 0.1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.0)

    # Header styling
    for col_idx in range(7):
        cell = table[(0, col_idx)]
        cell.set_facecolor("#40466e")
        cell.set_text_props(weight="bold", color="white")

    fig.suptitle(
        "Q4 2020 Sales Distribution by Customer Group\n"
        "Similar central tendencies with differences in tail behaviour",
        fontsize=13,
        fontweight="bold",
        y=0.97,
    )

    plt.tight_layout()
    plt.show()


def group_time_of_day_sales(df: pd.DataFrame) -> None:
    """Bar plot of sales by Time-of-day, split by Group."""

    pivot = df.pivot_table(
        index="Time", columns="Group", values="Sales", aggfunc="sum", observed=True
    )

    # Percent contribution of each group within a time-of-day
    pct_table = pivot.div(pivot.sum(axis=1), axis=0) * 100.0

    # Prepare bar plot data
    melted = pivot.reset_index().melt(
        id_vars="Time", var_name="Group", value_name="Sales"
    )

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 7), gridspec_kw={"height_ratios": [3, 1]}
    )

    sns.barplot(
        data=melted,
        x="Time",
        y="Sales",
        hue="Group",
        palette="Set2",
        width=0.7,
        ax=ax1,
    )
    _format_axis_currency_millions(ax1)
    _add_bar_labels(ax1, as_millions=True)
    ax1.set_ylabel("Total Sales", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Time of Day", fontsize=11, fontweight="bold")
    ax1.set_title(
        "Q4 2020 Sales by Time-of-day and Customer Group\n"
        "All groups contribute ~25% within each time period",
        fontsize=12,
        fontweight="bold",
        pad=16,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.legend(title="Group", loc="upper left", framealpha=0.95)

    # Percentage table as a small subplot
    ax2.axis("tight")
    ax2.axis("off")

    table_rows = []
    for time_label in pct_table.index:
        row = [time_label]
        for group in pct_table.columns:
            row.append(f"{pct_table.loc[time_label, group]:.1f}%")
        table_rows.append(row)

    table = ax2.table(
        cellText=table_rows,
        colLabels=["Time"] + list(pct_table.columns),
        cellLoc="center",
        loc="center",
        colWidths=[0.18] + [0.18] * len(pct_table.columns),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.0)

    # Header styling
    for col_idx in range(len(pct_table.columns) + 1):
        cell = table[(0, col_idx)]
        cell.set_facecolor("#40466e")
        cell.set_text_props(weight="bold", color="white")

    plt.tight_layout()
    plt.show()

    print("\n=== Group share of sales within each Time-of-day ===")
    print((pct_table.round(1).astype(str) + "%"))
    plt.tight_layout()
    plt.show()


def daily_sales_trend(df: pd.DataFrame, top_n_states: int = 3) -> None:
    """Daily sales trend lines for top-N states by total sales."""

    state_totals = (
        df.groupby("State")["Sales"]
        .sum()
        .sort_values(ascending=False)
    )
    top_states = state_totals.head(top_n_states).index

    daily = (
        df[df["State"].isin(top_states)]
        .groupby(["Date", "State"])["Sales"]
        .sum()
        .reset_index()
    )

    # 7-day moving average (overall portfolio)
    overall_daily = (
        df.groupby("Date")["Sales"]
        .sum()
        .sort_index()
        .reset_index()
    )
    overall_daily["Sales_MA7"] = overall_daily["Sales"].rolling(window=7, min_periods=1).mean()

    plt.figure(figsize=(10, 4))
    ax = sns.lineplot(data=daily, x="Date", y="Sales", hue="State", marker="o")
    sns.lineplot(
        data=overall_daily,
        x="Date",
        y="Sales_MA7",
        color="black",
        linestyle="--",
        label="7-day MA (overall)",
        ax=ax,
    )

    _format_axis_currency_millions(ax)
    ax.set_title(f"Daily Sales Trend – Top {top_n_states} States (Q4 2020)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Sales")

    # Vertical lines at month boundaries
    months = sorted(df["Date"].dt.to_period("M").unique())
    for m in months:
        boundary = m.to_timestamp()
        ax.axvline(boundary, color="grey", linestyle=":", alpha=0.3)

    plt.tight_layout()
    plt.show()


def weekly_sales_trend(df: pd.DataFrame) -> None:
    """Weekly total sales trend for the whole portfolio."""

    weekly = (
        df.groupby("Week")["Sales"]
        .sum()
        .reset_index()
        .sort_values("Week")
    )

    # Detect potentially incomplete weeks (fewer distinct dates than the maximum)
    days_per_week = df.groupby("Week")["Date"].nunique()
    max_days = days_per_week.max()
    incomplete_weeks = days_per_week[days_per_week < max_days].index.tolist()

    weekly_filtered = weekly[~weekly["Week"].isin(incomplete_weeks)]

    fig, ax = plt.subplots(figsize=(14, 8))

    ax.plot(
        weekly_filtered["Week"],
        weekly_filtered["Sales"],
        marker="o",
        linewidth=2.5,
        markersize=8,
        color="#1f77b4",
        label="Weekly sales",
        zorder=3,
    )

    # Linear trendline
    z = np.polyfit(weekly_filtered["Week"], weekly_filtered["Sales"], 1)
    trend = np.poly1d(z)
    ax.plot(
        weekly_filtered["Week"],
        trend(weekly_filtered["Week"]),
        color="#d62728",
        linestyle="--",
        linewidth=2.5,
        label=f"Trend (slope: ${z[0]/1e6:.2f}M/week)",
        zorder=2,
    )

    _format_axis_currency_millions(ax)
    ax.set_xlabel("ISO Week Number", fontsize=11, fontweight="bold")
    ax.set_ylabel("Weekly Sales", fontsize=11, fontweight="bold")

    # Peak and trough annotations with smart positioning
    peak_idx = weekly_filtered["Sales"].idxmax()
    low_idx = weekly_filtered["Sales"].idxmin()
    peak_week = int(weekly_filtered.loc[peak_idx, "Week"])
    low_week = int(weekly_filtered.loc[low_idx, "Week"])
    peak_val = float(weekly_filtered.loc[peak_idx, "Sales"])
    low_val = float(weekly_filtered.loc[low_idx, "Sales"])

    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min

    # Peak annotation – above and slightly to the right
    ax.annotate(
        f"Peak: Week {peak_week}\n${peak_val/1e6:.1f}M",
        xy=(peak_week, peak_val),
        xytext=(peak_week + 0.5, peak_val + y_range * 0.08),
        arrowprops=dict(
            arrowstyle="->", color="green", lw=2.5, connectionstyle="arc3,rad=0.3"
        ),
        fontsize=10,
        fontweight="bold",
        color="darkgreen",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="lightgreen",
            edgecolor="green",
            linewidth=2,
            alpha=0.95,
        ),
        ha="center",
    )

    # Low annotation – below and to the left (avoids x-axis label overlap)
    ax.annotate(
        f"Low: Week {low_week}\n${low_val/1e6:.1f}M",
        xy=(low_week, low_val),
        xytext=(low_week - 1.8, low_val - y_range * 0.15),
        arrowprops=dict(
            arrowstyle="->", color="red", lw=2.5, connectionstyle="arc3,rad=-0.3"
        ),
        fontsize=10,
        fontweight="bold",
        color="darkred",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="lightcoral",
            edgecolor="red",
            linewidth=2,
            alpha=0.95,
        ),
        ha="center",
    )

    # Business event markers at top of chart
    y_max = ax.get_ylim()[1]
    if 45 in weekly_filtered["Week"].values:
        ax.axvline(x=45, color="orange", linestyle=":", alpha=0.4, linewidth=2)
        ax.text(
            45,
            y_max * 0.88,
            "Early Nov\nSlump",
            ha="center",
            fontsize=8,
            bbox=dict(
                boxstyle="round,pad=0.4",
                facecolor="#fff9e6",
                edgecolor="orange",
                alpha=0.8,
            ),
        )
    if 49 in weekly_filtered["Week"].values:
        ax.axvline(x=49, color="gold", linestyle=":", alpha=0.4, linewidth=2)
        ax.text(
            49,
            y_max * 0.80,
            "Holiday\nRamp",
            ha="center",
            fontsize=8,
            bbox=dict(
                boxstyle="round,pad=0.4",
                facecolor="#fffacd",
                edgecolor="gold",
                alpha=0.8,
            ),
        )

    # Overall improvement from trough to peak
    improvement_pct = (peak_val / low_val - 1.0) * 100.0 if low_val > 0 else 0.0
    ax.set_title(
        "Q4 2020 Weekly Sales Trend (Weeks 41–52)\n"
        f"Strong holiday recovery: +{improvement_pct:.0f}% from trough to peak",
        fontsize=13,
        fontweight="bold",
        pad=20,
    )

    ax.legend(loc="upper left", fontsize=10, framealpha=0.95)
    ax.grid(True, alpha=0.3, linestyle="--")

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.12, left=0.12, right=0.95, top=0.90)
    plt.show()

    if incomplete_weeks:
        print(
            "\nNote: The following weeks appear to have incomplete data "
            f"(fewer days than {max_days}) and were excluded from the trend plot: "
            f"{list(incomplete_weeks)}"
        )


def boxplots_units_sales(df: pd.DataFrame) -> None:
    """Box plots for Units and Sales (descriptive statistics)."""

    plt.figure(figsize=(8, 4))
    ax = sns.boxplot(data=df[["Unit", "Sales"]])
    ax.set_title("Distribution of Units and Sales (boxplots)")
    ax.set_ylabel("Value")
    plt.tight_layout()
    plt.show()


def distributions_units_sales(df: pd.DataFrame) -> None:
    """Side-by-side distributions for Units and Sales on appropriate scales."""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), sharey=False)

    # LEFT: Units distribution
    sns.histplot(
        data=df,
        x="Unit",
        kde=True,
        stat="density",
        bins=50,
        ax=ax1,
        color="steelblue",
        alpha=0.6,
        line_kws={"linewidth": 2.5},
    )
    ax1.set_xlabel("Units Sold per Transaction", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Density", fontsize=11, fontweight="bold")
    ax1.set_title("Unit Distribution per Transaction", fontsize=12, fontweight="bold")

    units_stats = (
        f"Mean: {df['Unit'].mean():.1f}\n"
        f"Median: {df['Unit'].median():.1f}\n"
        f"Std Dev: {df['Unit'].std():.1f}\n"
        f"Skew: {df['Unit'].skew():.2f}"
    )
    ax1.text(
        0.98,
        0.97,
        units_stats,
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.85),
    )
    ax1.grid(axis="y", alpha=0.3)

    # RIGHT: Sales distribution
    sns.histplot(
        data=df,
        x="Sales",
        kde=True,
        stat="density",
        bins=50,
        ax=ax2,
        color="coral",
        alpha=0.6,
        line_kws={"linewidth": 2.5},
    )
    ax2.xaxis.set_major_formatter(
        ticker.FuncFormatter(lambda x, _p: f"${x/1000:.0f}K")
    )
    ax2.set_xlabel("Sales per Transaction ($)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Density", fontsize=11, fontweight="bold")
    ax2.set_title("Sales Distribution per Transaction", fontsize=12, fontweight="bold")

    sales_stats = (
        f"Mean: ${df['Sales'].mean():,.0f}\n"
        f"Median: ${df['Sales'].median():,.0f}\n"
        f"Std Dev: ${df['Sales'].std():,.0f}\n"
        f"Skew: {df['Sales'].skew():.2f}"
    )
    ax2.text(
        0.98,
        0.97,
        sales_stats,
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.85),
    )
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Q4 2020 Distribution Analysis: Separate Scales for Meaningful Comparison\n"
        "Both distributions are right-skewed with long upper tails",
        fontsize=13,
        fontweight="bold",
        y=1.0,
    )

    plt.tight_layout()
    plt.show()


def monthly_sales_bar(df: pd.DataFrame) -> None:
    """Monthly total sales bar chart for Q4."""

    monthly = (
        df.groupby("Month")["Sales"]
        .sum()
        .reset_index()
        .sort_values("Month")
    )

    month_labels = {10: "Oct", 11: "Nov", 12: "Dec"}
    monthly["MonthLabel"] = monthly["Month"].map(month_labels)

    plt.figure(figsize=(6, 3))
    ax = sns.barplot(data=monthly, x="MonthLabel", y="Sales")
    ax.set_xlabel("Month (2020)")
    ax.set_ylabel("Total Sales")
    ax.set_title("Monthly Total Sales – Q4 2020")
    _format_axis_currency_millions(ax)
    _add_bar_labels(ax, as_millions=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.show()


__all__ = [
    "state_group_sales_heatmap",
    "time_of_day_sales_bar",
    "state_time_sales_heatmap",
    "state_sales_boxplot",
    "group_sales_boxplot",
    "group_time_of_day_sales",
    "daily_sales_trend",
    "weekly_sales_trend",
    "distributions_units_sales",
    "monthly_sales_bar",
]
