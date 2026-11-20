import pandas as pd
import numpy as np

def high_low_ratios(high: pd.Series | pd.DataFrame | np.ndarray , low: pd.Series | pd.DataFrame | np.ndarray):
    '''
    Calculates the ratio between the 'high' and 'low'.
    Ratio might be generally better than interval since it's not sensitive to the price magnitude. 

    Parameters
    ----------
    high: pd.Series | pd.DataFrame | np.ndarray
        the highesr price of every single ticker. if type=pandas.object, the index must be equal to low's index. 
    low: pd.Series | pd.DataFrame | np.ndarray
        the lowest price of every single ticker. if type=pandas.object, the index must be equal to high's index. 

    Returns
    ----------
    results: pd.Series | pd.DataFrame | np.ndarray
        the rario between the high and low.
        type: equals to the input type. 
    '''

    # --- verify type indentity ---
    if not type(high) == type(low):
        raise ValueError('high and low must be the same type')

    # --- veirfy equal shape ---
    if not high.shape == low.shape:
        raise ValueError('high and low must be the same shape')

    # --- if pandas, verify index equality ---
    if isinstance(high, (pd.Series, pd.DataFrame)):
        if not high.index.equals(low.index):
            raise ValueError('high and low indexes must be equal')

    # --- if DataFrame, verify equal columns:
    if isinstance(high, pd.DataFrame):
        if not high.columns.equals(low.columns):
            raise ValueError('high and low columns must be equal')

    # --- verify high >= low ---
    if np.asarray(high<low).any():
        raise ValueError('hig>=low must be True for every observation')

    # --- calculate ratio ---
    if np.asarray(low==0).any():
        raise ValueError('low cannot contain zero')
    results = (high / low) - 1
    return results