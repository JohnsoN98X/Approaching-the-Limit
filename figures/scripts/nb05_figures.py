'''
Paper version of one figure from notebook 05 (05_multivariable_models.ipynb):

- nb05_model_l2_relative_volume.png: relative volume predicted by Model 4.3.2 (L2 in the paper).
'''

import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from taiwan_magnet.analysis import distance_from_limit, make_returns
from taiwan_magnet.analysis.features import make_range, make_rstd, make_rvol
from taiwan_magnet.analysis.models import two_way_clustered_regression
from style import DATA_ROOT, BLUE, ORANGE, WIDTH, save_figure


def to_long(df: pd.DataFrame, name: str) -> pd.DataFrame:
    '''
    Converts a wide table (stocks in columns) to one row per stock and timestamp.
    '''
    return df.stack().rename(name).rename_axis(['datetime', 'stock']).reset_index()


def make_model_data() -> pd.DataFrame:
    '''
    Builds the data of Model 4.3.2: the relative volume at t-1 and the distance at t-2.
    Only observations that are complete in all the variables of notebook 05 are kept,
    so the sample is the same as in the notebook.
    '''
    close_df = pd.read_parquet(DATA_ROOT / 'close.parquet')
    returns = make_returns(close_df)
    distances = distance_from_limit(close_df)
    days = close_df.index.normalize()

    # --- Prices and volume, one row per stock and timestamp ---
    df = to_long(close_df, 'close')
    for name in ['high', 'low', 'volume']:
        df = df.merge(to_long(pd.read_parquet(DATA_ROOT / f'{name}.parquet'), name), on=['datetime', 'stock'])
    df = df.sort_values(['stock', 'datetime'], ignore_index=True)

    # --- Explanatory variables ---
    df['ln_rvol'] = np.log(make_rvol(df, log=False))
    df['range'] = make_range(df)
    df['rstd_12'] = make_rstd(df, window=12)
    df = df.drop(columns=['close', 'high', 'low', 'volume'])

    # --- Lag the features that describe the current interval, within each stock and day ---
    groups = df.groupby(['stock', df['datetime'].dt.normalize()])
    for feature in ['ln_rvol', 'range']:
        df[feature] = groups[feature].shift(1)
    df = df.dropna()

    # --- Keep complete observations only (inner merge) ---
    # VRR and I are functions of the range and the volume, so they add no missing values
    for table, name in [(returns, 'returns'),
                        (returns.groupby(days).shift(1), 'returns_t1'),
                        (distances.groupby(days).shift(1), 'distance_t1'),
                        (distances.groupby(days).shift(2), 'distance_t2')]:
        df = df.merge(to_long(table, name), on=['datetime', 'stock'])

    return df[['datetime', 'stock', 'ln_rvol', 'distance_t2']]


def fit_model_l2(model_df: pd.DataFrame) -> dict:
    '''
    Estimates Model 4.3.2 of notebook 05, separately above and below the previous close.
    '''
    upper_df = model_df[model_df['distance_t2'] > 0].copy()
    lower_df = model_df[model_df['distance_t2'] < 0].copy()
    lower_df['distance_t2'] = lower_df['distance_t2'].abs()

    return two_way_clustered_regression(
        dataframes = [upper_df, lower_df],
        formula = 'ln_rvol ~ distance_t2 + np.square(distance_t2)',
        names = ['Upper', 'Lower']
    )


def plot_model_l2(outputs: dict) -> None:
    '''
    Plots the predicted log relative volume by distance, with 95% confidence intervals.
    '''
    xticks = np.linspace(0.00001, 0.1, 1000)
    prediction_df = pd.DataFrame({'distance_t2': xticks})

    fig, ax = plt.subplots(figsize=(WIDTH, 3.2))

    for name, label, color in [('Upper', 'Above the previous close', BLUE),
                               ('Lower', 'Below the previous close', ORANGE)]:
        prediction = outputs[name].get_prediction(prediction_df)
        ci = prediction.conf_int()

        ax.plot(xticks * 100, prediction.predicted, lw=1.5, color=color, label=label)
        ax.fill_between(xticks * 100, ci[:, 0], ci[:, 1], color=color, alpha=.3, lw=0)

    ax.set_xlabel('Distance from the previous close (%)')
    ax.set_ylabel('Predicted log relative volume')
    ax.grid(ls='--', alpha=.8)
    ax.legend(edgecolor='none', framealpha=1, loc='lower right')
    save_figure(fig, 'nb05_model_l2_relative_volume')


def main():
    model_df = make_model_data()
    gc.collect()

    outputs = fit_model_l2(model_df)
    for name, output in outputs.items():
        print(name, int(output.nobs), output.params.to_dict())

    plot_model_l2(outputs)


if __name__ == '__main__':
    main()
