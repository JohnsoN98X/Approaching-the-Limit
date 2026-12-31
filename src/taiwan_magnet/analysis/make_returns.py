import pandas as pd
import numpy as np

def make_returns(df:pd.DataFrame, log:bool=False)->pd.DataFrame:
    """
    Calculates simple or logarithmic returns from raw prices.
    Returns are calculated only between consecutive five-minute observations.

    Parameters
    ----------
    df: pd.DataFrame
        DataFrame containing raw prices.
    log: bool, default False.
        If True, calculates logarithmic returns.

    Returns
    ----------
    returns: pd.DataFrame
        DataFrame containing simple or logarithmic returns.
    """

    returns = df.groupby(df.index.normalize()).pct_change(fill_method=None)

    invalid = df.index.to_series().diff() != pd.Timedelta(minutes=5)
    returns.loc[invalid] = np.nan    

    if log:
        return np.log(returns+1)

    return returns