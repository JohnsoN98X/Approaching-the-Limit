import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / 'data' / 'processed'
SELECTED = ROOT / 'data' / 'selected'
MAX_MISSING_RATE = 0.25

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