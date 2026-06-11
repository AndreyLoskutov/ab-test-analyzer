"""
visualization.py
----------------
Plotting helpers for A/B test EDA and results presentation.

All functions accept an optional `ax` parameter for composability
and return the `ax` object so callers can further customize.

Usage
-----
    import matplotlib.pyplot as plt
    from src.visualization import plot_time_distribution

    fig, ax = plt.subplots()
    plot_time_distribution(df, group_col="group", metric_col="time_spent_on_the_page", ax=ax)
    plt.show()
"""

from __future__ import annotations

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Consistent color palette across all plots
PALETTE = {"control": "#4C72B0", "treatment": "#DD8452"}
ALPHA_FILL = 0.25


# ---------------------------------------------------------------------------
# 1. Distribution comparison
# ---------------------------------------------------------------------------

def plot_time_distribution(
    data: pd.DataFrame,
    group_col: str,
    metric_col: str,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """
    Side-by-side KDE + rug plot for a continuous metric by group.

    Parameters
    ----------
    data : pd.DataFrame
    group_col : str
        Column name for the A/B group (e.g. 'group').
    metric_col : str
        Column name for the continuous metric (e.g. 'time_spent_on_the_page').
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. Created if not provided.

    Returns
    -------
    matplotlib.axes.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))

    groups = data[group_col].dropna().unique()
    for group in groups:
        subset = data.loc[data[group_col] == group, metric_col].dropna()
        color = PALETTE.get(str(group).lower(), None)
        sns.kdeplot(subset, ax=ax, label=str(group), color=color, fill=True, alpha=ALPHA_FILL)
        ax.plot(
            subset,
            np.zeros_like(subset) - 0.005,
            "|",
            color=color,
            alpha=0.4,
            markersize=8,
        )

    ax.set_xlabel(metric_col.replace("_", " ").title(), fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title(f"Distribution of {metric_col.replace('_', ' ').title()} by {group_col.title()}", fontsize=12)
    ax.legend(title=group_col.title())
    sns.despine(ax=ax)
    return ax


# ---------------------------------------------------------------------------
# 2. Conversion rates bar chart
# ---------------------------------------------------------------------------

def plot_conversion_rates(
    data: pd.DataFrame,
    group_col: str,
    conversion_col: str,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """
    Bar chart of conversion rates by group with annotated percentages.

    Parameters
    ----------
    data : pd.DataFrame
    group_col : str
        Column with group labels.
    conversion_col : str
        Binary column ('yes'/'no' or 1/0).
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    conv_map = {"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0}
    binary = data[conversion_col].astype(str).str.lower().map(conv_map)

    rates = (
        data.assign(_conv=binary)
        .groupby(group_col)["_conv"]
        .agg(["mean", "sum", "count"])
        .reset_index()
    )
    rates.columns = [group_col, "rate", "successes", "total"]

    colors = [PALETTE.get(str(g).lower(), "#999999") for g in rates[group_col]]
    bars = ax.bar(rates[group_col], rates["rate"], color=colors, edgecolor="white", width=0.5)

    for bar, row in zip(bars, rates.itertuples()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{row.rate:.1%}\n({int(row.successes)}/{int(row.total)})",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_ylim(0, rates["rate"].max() * 1.3)
    ax.set_xlabel(group_col.title(), fontsize=11)
    ax.set_ylabel("Conversion Rate", fontsize=11)
    ax.set_title(f"Conversion Rate by {group_col.title()}", fontsize=12)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    sns.despine(ax=ax)
    return ax


# ---------------------------------------------------------------------------
# 3. Language × conversion heatmap
# ---------------------------------------------------------------------------

def plot_language_heatmap(
    contingency_table: pd.DataFrame,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """
    Normalized heatmap of a contingency table (e.g. language × conversion).

    Parameters
    ----------
    contingency_table : pd.DataFrame
        Output of pd.crosstab(). Will be row-normalized before plotting.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    normalized = contingency_table.div(contingency_table.sum(axis=1), axis=0)
    sns.heatmap(
        normalized,
        annot=True,
        fmt=".1%",
        cmap="Blues",
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": "Row proportion"},
    )
    ax.set_title("Conversion Rate by Language (row-normalized)", fontsize=12)
    ax.set_xlabel("Converted", fontsize=11)
    ax.set_ylabel("Language Preferred", fontsize=11)
    return ax


# ---------------------------------------------------------------------------
# 4. Confidence interval forest plot
# ---------------------------------------------------------------------------

def plot_ci_comparison(
    results_list: list[dict],
    labels: list[str] | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """
    Forest-plot style confidence interval comparison across hypotheses.

    Parameters
    ----------
    results_list : list of dict
        Each dict must have keys: 'ci_low', 'ci_high', and optionally a point estimate
        ('cohens_d', 'absolute_lift', or computed from ci midpoint).
    labels : list of str, optional
        Y-axis labels. Defaults to 'H1', 'H2', ... if not provided.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, max(3, len(results_list) * 1.2)))

    if labels is None:
        labels = [f"H{i+1}" for i in range(len(results_list))]

    y_positions = list(range(len(results_list)))

    for i, (result, label) in enumerate(zip(results_list, labels)):
        ci_low = result.get("ci_low", 0)
        ci_high = result.get("ci_high", 0)
        point = result.get("cohens_d") or result.get("absolute_lift") or (ci_low + ci_high) / 2
        color = "#DD8452" if result.get("decision", "").startswith("reject") else "#4C72B0"

        ax.plot([ci_low, ci_high], [i, i], "-", color=color, linewidth=2.5, alpha=0.8)
        ax.plot(point, i, "o", color=color, markersize=8)
        ax.text(
            ci_high + 0.01, i,
            f"  [{ci_low:.3f}, {ci_high:.3f}]",
            va="center",
            fontsize=9,
            color="#333333",
        )

    ax.axvline(0, color="gray", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Effect / Difference", fontsize=11)
    ax.set_title("Confidence Intervals by Hypothesis", fontsize=12)

    sig_patch = mpatches.Patch(color="#DD8452", label="Reject H₀")
    ns_patch = mpatches.Patch(color="#4C72B0", label="Fail to reject H₀")
    ax.legend(handles=[sig_patch, ns_patch], loc="lower right", fontsize=9)

    sns.despine(ax=ax)
    return ax


# ---------------------------------------------------------------------------
# 5. Boxplot comparison
# ---------------------------------------------------------------------------

def plot_boxplot_comparison(
    data: pd.DataFrame,
    group_col: str,
    metric_col: str,
    hue_col: str | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """
    Boxplot of a continuous metric split by group, with optional hue.

    Parameters
    ----------
    data : pd.DataFrame
    group_col : str
    metric_col : str
    hue_col : str, optional
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))

    palette = PALETTE if hue_col is None else "Set2"
    sns.boxplot(
        data=data,
        x=group_col,
        y=metric_col,
        hue=hue_col,
        palette=palette if hue_col else [PALETTE.get(g, "#999") for g in data[group_col].unique()],
        ax=ax,
        width=0.5,
        linewidth=1.5,
    )

    ax.set_xlabel(group_col.replace("_", " ").title(), fontsize=11)
    ax.set_ylabel(metric_col.replace("_", " ").title(), fontsize=11)
    title = f"{metric_col.replace('_', ' ').title()} by {group_col.replace('_', ' ').title()}"
    if hue_col:
        title += f" (hue: {hue_col.replace('_', ' ').title()})"
    ax.set_title(title, fontsize=12)
    sns.despine(ax=ax)
    return ax
