import pandas as pd
from pathlib import Path

print('--- Verifying data integrity ---')

# --- Extract raw data files ---
ROOT = Path(__file__).resolve().parents[3] / 'data'/ 'processed'

dfs = {
    file.stem: pd.read_parquet(file)
    for file in ROOT.glob('*.parquet')
}
print(f'DataFrames detected: {dfs.keys()}')

# ------------------------------------------------------------------

def validate_indices_and_columns(dfs):
    reference = dfs['close']
    results = {
        'identical_indices': all(df.index.equals(reference.index) for df in dfs.values()),
        'index_chronological_order': all(df.index.is_monotonic_increasing for df in dfs.values()),
        'index_uniqueness': all(df.index.is_unique for df in dfs.values()),
        'identical_columns': all(df.columns.equals(reference.columns) for df in dfs.values())
    }
    return results


def validate_missing_value(dfs):
    reference = dfs['close']
    results = {
        'identical_missing_values': all(
            df.isna().sum().equals(reference.isna().sum()) and
            df.isna().index.equals(reference.isna().index) and
            df.isna().equals(reference.isna())
            for df in dfs.values()
        )
    }
    return results


def validate_values_integrity(dfs):
    results = {
        'values_positivity': all(((df > 0) | df.isna()).all().all() for df in dfs.values()),
        'high_low': ((dfs['high'] >= dfs['low']) | dfs['high'].isna() | dfs['low'].isna()).all().all()
    }
    return results


def main():
    results = {}
    results.update(validate_indices_and_columns(dfs))
    results.update(validate_missing_value(dfs))
    results.update(validate_values_integrity(dfs))


    for test, passed in results.items():
        print(f"{test}: {'PASS' if passed==True else 'FAILED'}")

    if not all(results.values()):
        raise SystemExit(1)

if __name__ == '__main__':
    main()