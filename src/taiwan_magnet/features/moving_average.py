import pandas as pd

def moving_average(data:pd.DataFrame, window:int | list[int], overnight:bool) -> dict:
    """
    Calculate simple moving averages (SMA) for each column.

    Parameters
    ----------
    data : pd.DataFrame
        Input DataFrame with a DatetimeIndex.
    window : int | list[int]
        Window size(s) in number of observations.
    overnight : bool
        If True, calculations continue across trading days.
        If False, calculations reset at the start of each day.

    Returns
    -------
    dict[str, pd.DataFrame]
        Dictionary mapping each window ('ma_5', 'ma_10', etc.)
        to a DataFrame containing the corresponding moving averages.
        for example, if window=[5,6], the output will be:
        results = {'ma_5': [...],
                   'ma_6': [...]}
    """
    # --- verify data's type ---
    if not isinstance(data, pd.DataFrame):
        raise ValueError('data must be pd.DataFrame')

    # --- verify df index type ---
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError('data index must be pd.DatetimeIndex')

    # --- verify window's type ---
    if not isinstance(window, (int, list)):
        raise ValueError('window type must be a list or integer')

    # --- if window's type isn't a list, convert it to a list ---
    if not isinstance(window, list):
        window = [window]


    # --- create moving averages ---
    results = {}

    if overnight==False:
        for i in window:
            results[f'ma_{i}'] = data.groupby(
                data.index.date
            ).transform(lambda x: x.rolling(i).mean())
    else:
        for i in window:
            results[f'ma_{i}'] = data.rolling(i).mean()


    return results