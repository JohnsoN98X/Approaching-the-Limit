import pandas as pd
import numpy as np

def make_returns(df:pd.DataFrame, log:bool=False)->pd.DataFrame:
    """
    Calculates simple or logarithmic returns from raw prices.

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

    returns = returns = df.groupby(df.index.normalize()).pct_change(fill_method=None)
    if log:
        return np.log(returns+1)
    return returns