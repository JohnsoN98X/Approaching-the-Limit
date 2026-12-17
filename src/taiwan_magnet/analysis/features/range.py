import pandas as pd

def make_range(df:pd.DataFrame)->pd.Series:
    '''
    Calculates the normalized high-low price range for each stock
    and intraday time interval.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing 'stock', 'datetime', 'high', 'low',
        and 'close' columns.

    Returns
    -------
    results : pd.Series
        High-low price range divided by the previous period's
        closing price, retaining the original observation indices.

    Notes
    -----
    The previous closing price is obtained separately for each
    stock and trading day, preventing overnight price comparisons.

    The first observation of each stock and trading day returns NaN.

    Normalization by the previous closing price allows comparison
    across stocks with different price levels.
    '''

    df = df.sort_values(by=['stock', 'datetime'])
    date = df['datetime'].dt.normalize()

    close_t1 = df.groupby(['stock', date])['close'].shift(1)
    numerator = df['high'] - df['low']
    results = numerator / close_t1

    return results