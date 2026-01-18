"""
Plots for lemma capacity:
- Icicle (lemma → forms → counts)
- Treemap (lemma rectangles subdivided by forms)
- Information-theoretic logo (single-position logo over lemmas)
"""
import matplotlib.pyplot as plt
import pandas as pd
import pathlib
import seaborn as sns  # currently unused, but fine to keep
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import ast

# set default dpi 600
plt.rcParams['figure.dpi'] = 600


# ---------------------------
# Helper: expand lemma → forms
# ---------------------------

def expand_forms(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expand a dataframe with columns ['lemma', 'forms'] into a long
    dataframe with ['lemma', 'form', 'form_count'].

    The 'forms' column is expected to be a string representation of a list
    like: "[('огня', 335), ('огонь', 63), ...]".
    """
    rows = []
    for _, row in df.iterrows():
        lemma = row["lemma"]
        form_list = row["forms"]

        # If forms are stored as a string, parse them
        if isinstance(form_list, str):
            try:
                form_list = ast.literal_eval(form_list)
            except (SyntaxError, ValueError):
                continue

        # form_list should now be an iterable of (form, count)
        for form, c in form_list:
            rows.append(
                {
                    "lemma": lemma,
                    "form": form,
                    "form_count": int(c),
                }
            )

    forms_df = pd.DataFrame(rows)
    return forms_df


# ---------------------------
# 1. Icicle Plot
# ---------------------------

def plot_icicle(df: pd.DataFrame, save_path: str, top_n: int = 25) -> None:
    """
    Create an Icicle plot (lemma → forms → counts) and save it to `save_path`.

    Uses plotly.express.icicle for better compatibility.
    Only the top `top_n` lemmas by total count are kept (if there are more).
    Recommended: use a `.html` extension for interactive Plotly output.
    """
    forms_df = expand_forms(df)

    # Keep only top_n lemmas if necessary
    lemma_totals = forms_df.groupby("lemma")["form_count"].sum().sort_values(ascending=False)
    if top_n is not None and len(lemma_totals) > top_n:
        keep_lemmas = lemma_totals.head(top_n).index
        forms_df = forms_df[forms_df["lemma"].isin(keep_lemmas)]

    fig = px.icicle(
        forms_df,
        path=["lemma", "form"],   # lemma → form hierarchy
        values="form_count",
        title="Lemma → Form Capacity (Icicle Plot)",
    )

    fig.update_layout(margin=dict(t=40, l=10, r=10, b=10))

    fig.write_html(str(save_path))


# ---------------------------
# 2. Treemap
# ---------------------------

def plot_treemap(df: pd.DataFrame, save_path: str, top_n: int = 25) -> None:
    """
    Create a Treemap (lemma rectangles subdivided by forms) and save it
    to `save_path`.

    Only the top `top_n` lemmas by total count are kept (if there are more).
    Recommended: use a `.html` extension for interactive Plotly output.
    """
    forms_df = expand_forms(df)

    # Keep only top_n lemmas if necessary
    lemma_totals = forms_df.groupby("lemma")["form_count"].sum().sort_values(ascending=False)
    if top_n is not None and len(lemma_totals) > top_n:
        keep_lemmas = lemma_totals.head(top_n).index
        forms_df = forms_df[forms_df["lemma"].isin(keep_lemmas)]

    fig = px.treemap(
        forms_df,
        path=["lemma", "form"],      # hierarchy: lemma → form
        values="form_count",
        title="Avatar the last airbender: Treemap of Lemma and Form Capacity",
    )

    fig.update_traces(root_color="lightgrey")
    fig.update_layout(margin=dict(t=40, l=10, r=10, b=10))

    if save_path.suffix.lower() in {'.png', '.jpg', '.jpeg'}:
        fig.write_image(str(save_path), scale=5)
    else:
        fig.write_html(str(save_path))



def plot_frequency_distribution(df, save_path):
    """
    Plot the frequency distribution of lemmas.
    df: DataFrame with columns ['lemma', 'count']
    save_path: Path to save the plot (e.g., 'frequency_distribution.png')
    """
    df = df.copy()
    df = df.sort_values(by='count', ascending=False) 

    df['log_count'] = np.log10(df['count'] + 1)

    # cumulative frequency
    df['cumulative_count'] = df['count'].cumsum()
    df['cumulative_percentage'] = 100 * df['cumulative_count'] / df['count'].sum()

    fig, ax1 = plt.subplots(figsize=(6, 6))
    color = 'tab:blue'
    ax1.set_xlabel('Lemma Rank')
    ax1.set_ylabel('Log10(Frequency)', color=color)
    ax1.plot(df.index + 1, df['log_count'], color=color, label='Log10(Frequency)')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.grid(True, which="both", ls="--", linewidth=0.5)
    ax1.legend(loc='upper right')
    ax2 = ax1.twinx()
    color = 'tab:red'
    ax2.set_ylabel('Cumulative Percentage (%)', color=color)
    ax2.plot(df.index + 1, df['cumulative_percentage'], color=color, label='Cumulative Percentage')
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.legend(loc='upper left')
    plt.title('Lemma Frequency Distribution')

    plt.xlabel('Lemma Rank (log scale)')
    plt.ylabel('Log10(Frequency) and Cumulative Percentage')
    fig.tight_layout()
    plt.savefig(save_path)


def _get_words_to_reach_percentage(df: pd.DataFrame, target_percentage: float) -> int:
    """
    Calculate how many unique lemmas are needed to reach the target
    percentage of total word count.

    df: DataFrame with columns ['lemma', 'count']
    target_percentage: float, e.g., 50.0 for 50%

    Returns: int, number of unique lemmas needed
    """
    total_count = df['count'].sum()
    target_count = total_count * (target_percentage / 100.0)

    cumulative_count = 0
    unique_lemmas = 0

    for _, row in df.sort_values(by='count', ascending=False).iterrows():
        cumulative_count += row['count']
        unique_lemmas += 1
        if cumulative_count >= target_count:
            break

    return unique_lemmas

# ---------------------------
# Example usage
# ---------------------------

def main():
    script_dir = pathlib.Path(__file__).parent
    plot_dir = script_dir / "plots"
    plot_dir.mkdir(exist_ok=True)

    for dp_p in (
        script_dir / f'output/lemma_frequencies.csv',
        script_dir / f'output/lemma_frequencies_after_intro.csv',
    ):
        df = pd.read_csv(dp_p)

        # print how many words are needed to cover 50% of total count
        n_50 = _get_words_to_reach_percentage(df, 50.0)
        print(f"{dp_p.stem}: {n_50} unique lemmas cover 50% of total word count.")
        n_90 = _get_words_to_reach_percentage(df, 90.0)
        print(f"{dp_p.stem}: {n_90} unique lemmas cover 90% of total word count.")

        # Icicle (top 25 lemmas)
        plot_icicle(df, plot_dir / f'{dp_p.stem}_icicle.html', top_n=25)

        # Treemap (top 25 lemmas)
        plot_treemap(df, plot_dir / f'{dp_p.stem}_treemap.html', top_n=1000)
        plot_treemap(df, plot_dir / f'{dp_p.stem}_treemap.jpg', top_n=1000)

        # Frequency distribution
        plot_frequency_distribution(df, plot_dir / f'{dp_p.stem}_frequency_distribution.png')
    


if __name__ == "__main__":
    main()
