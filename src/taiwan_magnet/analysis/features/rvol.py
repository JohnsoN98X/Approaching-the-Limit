import pandas as pd
import numpy as np

def make_rvol(df:pd.DataFrame, log=True)->pd.Series:
    '''
    Calculates relative trading volume for each stock and intraday
    time interval, using historical observations only.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing 'stock', 'datetime', and 'volume' columns.
    log : bool, default True
        Whether to apply the natural logarithm to positive relative
        trading volume values.

    Returns
    -------
    rvol : pd.Series
        Relative trading volume, retaining the original observation
        indices.

    Notes
    -----
    The historical average is calculated separately for each stock
    and intraday time interval using an expanding window that excludes
    the current observation.

    When the historical average is zero or unavailable, relative
    trading volume is undefined and returned as NaN.

    When log=True, the logarithm is applied only to positive values.
    Zero and missing values remain unchanged.
    '''

    sorted_df = df.sort_values(['stock', 'datetime'])
    time = sorted_df['datetime'].dt.time
    expanding_mean = (
        sorted_df.groupby(['stock', time])['volume']
        .expanding().mean()
        .groupby(level=[0, 1]).shift(1)
        .reset_index(level=[0, 1], drop=True)
    )

    expanding_mean = expanding_mean.replace(0, np.nan)
    rvol = sorted_df['volume'] / expanding_mean

    if log:
        rvol[rvol > 0] = np.log(rvol[rvol > 0])

    return rvol