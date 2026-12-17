import pandas as pd
import numpy as np

def make_vrr(prange: pd.Series, rvol: pd.Series) -> tuple[pd.Series, pd.Series]:
    '''
    Calculates the volume-range ratio and creates a dummy variable
    indicating observations with a zero price range.

    Parameters
    ----------
    prange : pd.Series
        Normalized high-low price range.
    rvol : pd.Series
        Relative trading volume.

    Returns
    -------
    results : pd.Series
        Volume-range ratio, calculated as relative trading volume
        divided by the normalized price range.
    dummy : pd.Series
        Binary indicator equal to 1 when the price range is zero
        and 0 otherwise.

    Notes
    -----
    When the price range is zero, the ratio is assigned a value of 0
    to avoid division by zero. The dummy variable allows the regression
    model to distinguish these observations from actual zero ratios.
    Both returned Series retain their observation indices.
    '''

    prange_clean = prange.replace(0, np.nan)
    results = rvol / prange_clean

    results[prange == 0] = 0
    dummy = (prange == 0).astype(int)

    return results, dummy