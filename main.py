import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def ensure_output_dir(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def savefig(path: str) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def load_items_dataframe() -> pd.DataFrame:
    # Prefer CSV present in the workspace; fall back to parquet if needed
    csv_path = 'dataset/sales_pers.item_chunk_0.csv'
    parquet_path = 'dataset/sales_pers.item_chunk_0.parquet'
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    if os.path.exists(parquet_path):
        try:
            return pd.read_parquet(parquet_path, engine='pyarrow')
        except Exception:
            return pd.read_parquet(parquet_path)
    raise FileNotFoundError('No item dataset found (CSV or Parquet).')


def plot_numeric_correlations(df: pd.DataFrame, price_col: str, out_dir: str, top_k: int = 12) -> None:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if price_col not in numeric_cols:
        return
    feature_cols = [c for c in numeric_cols if c != price_col]
    if not feature_cols:
        return

    corr_series = df[feature_cols + [price_col]].corr()[price_col].drop(labels=[price_col]).dropna()
    corr_sorted = corr_series.reindex(corr_series.abs().sort_values(ascending=False).index)

    plt.figure(figsize=(6, max(2, 0.3 * len(corr_sorted))))
    sns.barplot(x=corr_sorted.values, y=corr_sorted.index, orient='h', palette='vlag')
    plt.title('Correlation with price')
    plt.xlabel('Pearson r')
    savefig(os.path.join(out_dir, 'corr_with_price_bar.png'))

    # Heatmap for the top correlated numeric features
    top_features = corr_sorted.index[:min(top_k, len(corr_sorted))].tolist()
    if top_features:
        corr_mat = df[top_features + [price_col]].corr()
        plt.figure(figsize=(1.2 * len(top_features) + 2, 1.0 * len(top_features) + 2))
        sns.heatmap(corr_mat, annot=False, cmap='vlag', center=0)
        plt.title('Top numeric correlations (including price)')
        savefig(os.path.join(out_dir, 'corr_heatmap_top_numeric.png'))


def plot_numeric_scatter(df: pd.DataFrame, price_col: str, out_dir: str, top_k: int = 8, sample_size: int = 50000) -> None:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c != price_col]
    if not feature_cols:
        return

    corr_series = df[feature_cols + [price_col]].corr()[price_col].drop(labels=[price_col]).dropna()
    top_features = corr_series.abs().sort_values(ascending=False).index[:min(top_k, len(corr_series))]

    if len(df) > sample_size:
        plot_df = df.sample(sample_size, random_state=42)
    else:
        plot_df = df

    for feat in top_features:
        plt.figure(figsize=(6, 4))
        sns.regplot(data=plot_df, x=feat, y=price_col, scatter_kws={'alpha': 0.2, 's': 10}, line_kws={'color': 'red'})
        plt.title(f'{feat} vs {price_col}')
        savefig(os.path.join(out_dir, f'scatter_{feat}_vs_{price_col}.png'))


def plot_categorical_relations(df: pd.DataFrame, price_col: str, out_dir: str, top_per_cat: int = 20) -> None:
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    if not cat_cols:
        return

    for col in cat_cols:
        # Bar of mean price for top categories by count
        vc = df[col].value_counts(dropna=True)
        top_cats = vc.head(top_per_cat).index
        grp = (
            df[df[col].isin(top_cats)]
            .groupby(col, dropna=False)[price_col]
            .mean()
            .sort_values(ascending=False)
        )
        plt.figure(figsize=(8, 4))
        sns.barplot(x=grp.values, y=grp.index, palette='viridis')
        plt.title(f'Mean {price_col} by {col} (top {len(top_cats)})')
        plt.xlabel(f'Mean {price_col}')
        savefig(os.path.join(out_dir, f'bar_mean_price_by_{col}.png'))

        # Boxplot if the column has small cardinality
        nunique = df[col].nunique(dropna=True)
        if nunique <= 10 and nunique >= 2:
            plt.figure(figsize=(min(12, 1.2 * nunique + 3), 4))
            sns.boxplot(data=df, x=col, y=price_col)
            plt.title(f'{price_col} distribution by {col}')
            plt.xticks(rotation=30, ha='right')
            savefig(os.path.join(out_dir, f'box_{price_col}_by_{col}.png'))


def main() -> None:
    out_dir = 'outputs'
    ensure_output_dir(out_dir)

    df = load_items_dataframe()
    price_col = 'price'
    if price_col not in df.columns:
        raise KeyError('Column "price" not found in dataset.')

    # Basic cleaning: coerce price and drop rows with non-positive price
    df[price_col] = pd.to_numeric(df[price_col], errors='coerce')
    df = df[df[price_col].notna() & (df[price_col] > 0)]

    plot_numeric_correlations(df, price_col, out_dir)
    plot_numeric_scatter(df, price_col, out_dir)
    plot_categorical_relations(df, price_col, out_dir)

    print(f'Plots saved to: {os.path.abspath(out_dir)}')


if __name__ == '__main__':
    main()