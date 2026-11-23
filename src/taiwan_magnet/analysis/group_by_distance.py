import pandas as pd
import numpy as np

def group_by_distance(df:pd.DataFrame, distances:pd.DataFrame, bins:np.ndarray)->dict:
    """
    Groups DataFrame values into intervals based on corresponding distances.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the values to group.
    distances : pd.DataFrame
        DataFrame containing the distances used for grouping.
        Must have the same index and columns as df.
    bins : np.ndarray
        Array of interval boundaries in ascending order.

    Returns
    -------
    groups : dict
        Dictionary mapping each interval (lower, upper) to a DataFrame.
        Values outside each interval are replaced with NaN.
        Intervals are left-inclusive and right-exclusive: [lower, upper).
    """

    if not df.index.equals(distances.index):
        raise ValueError('df and distances must have the same index')
    if not df.columns.equals(distances.columns):
        raise ValueError("df and distances must have the same columns")
    
    groups = {}
    for lower, upper in zip(bins[:-1], bins[1:]):
        mask = (distances>=lower) & (distances<upper)
        groups[(round(float(lower), 3),
                round(float(upper), 3))] = df[mask]
    return groups