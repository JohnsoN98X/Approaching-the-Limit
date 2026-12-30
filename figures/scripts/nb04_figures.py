'''
Paper versions of three figures from notebook 04 (04_descriptive_analysis.ipynb):

- nb04_mean_returns_by_distance.png: average return by distance from the previous close.
- nb04_std_returns_by_distance.png: standard deviation of returns by distance.
- nb04_model_v3_rms_deviation.png: standard deviation predicted by Model 3 (V3 in the paper).
'''

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from taiwan_magnet.analysis import group_by_distance, distance_from_limit, make_returns
from taiwan_magnet.analysis.models import two_way_clustered_regression
from style import DATA_ROOT, BLUE, ORANGE, WIDTH, save_figure


def make_interval_stats(returns: pd.DataFrame, distances: pd.DataFrame, width: float) -> pd.DataFrame:
    '''
    Returns the mean and std of the returns in each distance interval, on both sides
    of the previous close. The index is the middle of the interval.
    '''
    # The 1e-8 offset excludes distances of exactly 0 and includes the limits themselves (+-10%)
    groups = {
        **group_by_distance(returns, distances, np.arange(-0.1-1e-8, 0, width)),
        **group_by_distance(returns, distances, np.arange(1e-8, 0.1+width, width))
    }

    stats = {}
    for (lower, upper), interval in groups.items():
        values = interval.stack()
        stats[(lower + upper) / 2] = {'mean': values.mean(), 'std': values.std()}

    return pd.DataFrame.from_dict(stats, orient='index').sort_index()


def plot_intervals(stats: dict, column: str, ylabel: str, name: str) -> None:
    '''
    Plots one statistic by distance: a panel for each interval width.
    '''
    fig, ax = plt.subplots(2, 1, figsize=(WIDTH, 4), sharex=True)

    for i, (width, df) in enumerate(stats.items()):
        ax[i].bar(df.index * 100, df[column] * 100, width=width * 100 * .85, color=BLUE, zorder=2)
        ax[i].axhline(0, color='k', lw=.6, zorder=3)
        ax[i].set_title(f'{width * 100:g}% distance groups')
        ax[i].set_ylabel(ylabel)
        ax[i].grid(axis='y', ls='--', alpha=.8, zorder=0)

    ax[1].set_xticks(range(-10, 11, 2))
    ax[1].set_xlabel('Distance from the previous close (%)')
    save_figure(fig, name)


def fit_model_v3(returns: pd.DataFrame, distances: pd.DataFrame) -> dict:
    '''
    Estimates Model 3 of notebook 04: the squared deviation of the return, explained by
    the distance and the squared distance, separately above and below the previous close.
    '''
    # --- Long table: one row per stock and timestamp ---
    model_df = pd.concat([
        returns.stack().rename('return'),
        distances.stack().rename('distance_t1')
    ], axis=1, join='inner').rename_axis(['datetime', 'stock']).reset_index()

    upper_df = model_df[model_df['distance_t1'] > 0].copy()
    lower_df = model_df[model_df['distance_t1'] < 0].copy()
    lower_df['distance_t1'] = lower_df['distance_t1'].abs()

    for df in [upper_df, lower_df]:
        df['sq_dev'] = (df['return'] - df['return'].mean())**2
        df['sq_distance_t1'] = df['distance_t1']**2

    return two_way_clustered_regression(
        dataframes = [upper_df, lower_df],
        formula = 'sq_dev ~ distance_t1 + sq_distance_t1',
        names = ['Upper', 'Lower']
    )


def plot_model_v3(outputs: dict) -> None:
    '''
    Plots the square root of the predicted squared deviation, with 95% confidence intervals.
    '''
    xticks = np.linspace(1e-6, 0.1, 1000)
    prediction_df = pd.DataFrame({'distance_t1': xticks, 'sq_distance_t1': xticks**2})

    fig, ax = plt.subplots(figsize=(WIDTH, 3.2))

    for name, label, color in [('Upper', 'Above the previous close', BLUE),
                               ('Lower', 'Below the previous close', ORANGE)]:
        prediction = outputs[name].get_prediction(prediction_df)
        ci = np.sqrt(prediction.conf_int()) * 100

        ax.plot(xticks * 100, np.sqrt(prediction.predicted) * 100, lw=1.5, color=color, label=label)
        ax.fill_between(xticks * 100, ci[:, 0], ci[:, 1], color=color, alpha=.3, lw=0)

    ax.set_xlabel('Distance from the previous close (%)')
    ax.set_ylabel('Predicted standard deviation (%)')
    ax.grid(ls='--', alpha=.8)
    ax.legend(edgecolor='none', framealpha=1, loc='lower right')
    save_figure(fig, 'nb04_model_v3_rms_deviation')


def main():
    close_df = pd.read_parquet(DATA_ROOT / 'close.parquet')
    returns = make_returns(close_df)

    # --- Distance at the START of each 5-minute interval (previous bar, same day) ---
    distances = distance_from_limit(close_df)
    distances = distances.groupby(distances.index.normalize()).shift(1)

    # --- Average return and volatility by distance ---
    stats = {width: make_interval_stats(returns, distances, width) for width in [0.01, 0.005]}
    print((stats[0.01] * 100).round(3))

    plot_intervals(stats, 'mean', 'Average return (%)', 'nb04_mean_returns_by_distance')
    plot_intervals(stats, 'std', 'Standard deviation (%)', 'nb04_std_returns_by_distance')

    # --- Model V3 ---
    outputs = fit_model_v3(returns, distances)
    for name, output in outputs.items():
        print(name, int(output.nobs), output.params.to_dict())

    plot_model_v3(outputs)


if __name__ == '__main__':
    main()
