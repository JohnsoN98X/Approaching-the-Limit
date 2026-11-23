import pandas as pd

def distance_from_limit(df: pd.DataFrame, drop_first_day:bool=False) -> pd.DataFrame:
    '''
    Calculate the relative distance from the previous trading day's closing price.

    Parameters
    ----------
    df : pd.DataFrame
        Raw security prices.
        Columns: securities.
        Index: pd.DatetimeIndex.

    drop_first_day : bool, default False
        If True, remove all observations from the first trading day,
        since previous closing prices are unavailable.

    Returns
    -------
    distance : pd.DataFrame
        Relative distance from the previous trading day's closing price.
        Values: decimal returns (e.g., 0.05 represents 5%).
        Columns: securities.
        Index: pd.DatetimeIndex.

    Notes
    -----
    The first trading day's values are NaN unless drop_first_day=True.
    The closing price is defined as the last available price for each security on each trading day.
    '''

    if not isinstance(df, pd.DataFrame):
        raise ValueError('df must be pd.DataFrame')
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError('df index must be pd.DatetimeIndex')

    # Keep indices by date only
    trading_days = df.index.normalize()

    # for every single trading day, save the last avaliable price (closing price)
    daily_close = df.groupby(trading_days).last()

    # for every single trading day, shift the closing price to match the next day
    previous_close = daily_close.shift(1)

    # Match each intraday observation with its previous daily close
    previous_close = previous_close.reindex(trading_days)
    previous_close.index = df.index

    # calculate distance
    distance = df / previous_close - 1
    if drop_first_day:
        first_day = distance.index.normalize()[0]
        distance = distance[distance.index.normalize()!=first_day]

    return distance