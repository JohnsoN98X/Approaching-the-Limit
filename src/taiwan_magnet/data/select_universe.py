import pandas as pd
from pathlib import Path
from datetime import time

ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / 'data' / 'processed'
SELECTED = ROOT / 'data' / 'selected'
MAX_MISSING_RATE = 0.1

def select_universe(max_rate:float)->dict:
    '''
    Selects observations from all datasets following a maximum allowed rate
    of missing values.

    Parameters
    ----------
    max_rate: float
        maximum allowed rate of missing values.

    Returns
    ----------
    selected_dfs: dict
        a dictionary of filtered datasets.
        keys: datasets names.
        values: pd.DataFrame
    '''

    dfs = {
    file.stem: pd.read_parquet(file)
    for file in PROCESSED.glob('*.parquet')
}
    reference = dfs['close']

    # --- Filter out observations after 13:30, which is the market closing time (see notebooks 01) ---
    last_time_allowed = time(13,30)
    print(f'Filtering out illegal observations by time. Last time allowed: {last_time_allowed}')
    time_mask = reference.index.time <= last_time_allowed |
    dfs = {key: df.iloc[time_mask] for key, df in dfs.items()}
    
    # --- Select stocks from the time-filtered dataframes, by maximum rate of legal (within market hours) missing values --- 
    print('Selecting stocks by missing values rate: maximum {MAX_MISSING_RATE}')
    reference = dfs['close'] # redefine 'refernce' to be the new filtered dataframes
    indices = list()
    for col in reference.columns:
        missing_rate = reference[col].isna().sum() / reference.shape[0]
        if missing_rate <= max_rate:
            indices.append(f'{col}')

    
    selected_dfs = {
        key: dfs[key][indices]
        for key in dfs.keys()
    }
    return selected_dfs


def main():
    selected_dfs = select_universe(MAX_MISSING_RATE)
    SELECTED.mkdir(parents=True, exist_ok=True)
    for name, df in selected_dfs.items():
        output = SELECTED / f'{name}.parquet'
        df.to_parquet(output, compression='zstd')
        print(f'saved {output.name}: {df.shape}')

if __name__ == "__main__":
    main()