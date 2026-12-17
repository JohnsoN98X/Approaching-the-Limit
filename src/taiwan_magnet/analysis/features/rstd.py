import pandas as pd

def make_rstd(df:pd.DataFrame, window:int)->pd.Series:
    '''
    Calculates the rolling standard deviation of intraday returns
    for each stock, using only observations preceding the current period.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing 'stock', 'datetime', and 'close' columns.
    window : int
        Number of preceding observations in the rolling window.

    Returns
    -------
    stds : pd.Series
        Rolling standard deviations of returns, retaining the original
        observation indices.

    Notes
    -----
    The calculation is performed separately for each stock and trading day.
    A minimum of two valid returns is required.
    The current period's return is excluded from the rolling window.
    '''

    sorted_df = df.sort_values(['stock', 'datetime'])
    date = sorted_df['datetime'].dt.date
    sorted_df['return'] = sorted_df.groupby(['stock', date])['close'].pct_change()

    stds = sorted_df.groupby(['stock', date])['return'].transform(
                    lambda x: x.shift(1)
                    .rolling(window, min_periods=2).std()
                )
    return stds