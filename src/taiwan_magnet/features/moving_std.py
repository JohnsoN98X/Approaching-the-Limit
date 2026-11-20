import pandas as pd

def moving_std(data:pd.DataFrame, window:int | list, overnight:bool) -> dict:
    """
    Calculate moving standard deviations for each column. 
    uses 'ddof=0'.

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
        Dictionary mapping each window ('std_5', 'std_10', etc.)
        to a DataFrame containing the corresponding moving std.
        for example, if window=[5,6], the output will be:
        results = {'mstd_5': [...],
                   'mstd_6': [...]}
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
        print(window)


    # --- create moving averages ---
    results = {}
    freedom = 0
    if overnight==False:
        for i in window:
            results[f'std_{i}'] = data.groupby(
                data.index.date
            ).transform(lambda x: x.rolling(i).std(ddof=freedom))
    else:
        for i in window:
            results[f'std_{i}'] = data.rolling(i).std(ddof=freedom)


    return results