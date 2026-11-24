import pandas as pd
from pathlib import Path
from taiwan_magnet.analysis import distance_from_limit


ROOT = Path(__file__).resolve().parents[3]
SELECTED = ROOT / 'data' / 'selected'
FILTERED = ROOT / 'data' / 'filtered'

LOWER = -0.1
UPPER = 0.1
TOLERANCE = 1e-6


def filter_abnormal_days(
    dfs: dict,
    lower: float = LOWER,
    upper: float = UPPER,
    tolerance: float = TOLERANCE
) -> dict:
    """
    Filters security-days containing abnormal price changes.

    Parameters
    ----------
    dfs : dict
        Dictionary of OHLCV DataFrames.
        All DataFrames must have identical indices and columns.

    lower : float, default -0.1
        Lower permitted distance from the previous day's close.

    upper : float, default 0.1
        Upper permitted distance from the previous day's close.

    tolerance : float, default 1e-6
        Numerical tolerance around the boundaries.

    Returns
    -------
    filtered_dfs : dict
        Dictionary of filtered DataFrames.
        All observations belonging to an affected security-day
        are replaced with NaN across all datasets.

    Notes
    -----
    A security-day is considered abnormal if at least one
    observation exceeds the specified boundaries.

    Original DataFrames are not modified.
    """

    reference = dfs['close']

    # --- Validate DataFrame alignment ---
    if not isinstance(reference.index, pd.DatetimeIndex):
        raise ValueError("Expected a DatetimeIndex")

    for name, df in dfs.items():
        if not df.index.equals(reference.index):
            raise ValueError(f"Index mismatch: {name}")

        if not df.columns.equals(reference.columns):
            raise ValueError(f"Column mismatch: {name}")

    # --- Calculate distances from previous closing prices ---
    distances = distance_from_limit(reference)

    # --- Detect abnormal observations ---
    abnormal = (
        (distances < lower - tolerance) |
        (distances > upper + tolerance)
    )

    # --- Identify affected security-days ---
    abnormal_days = abnormal.groupby(
        abnormal.index.normalize()
    ).transform('any')

    # --- Apply filtering to all datasets ---
    filtered_dfs = {
        name: df.mask(abnormal_days)
        for name, df in dfs.items()
    }

    return filtered_dfs


def main():

    # --- Read selected datasets ---
    dfs = {
        file.stem: pd.read_parquet(file)
        for file in SELECTED.glob('*.parquet')
    }

    required = {'open', 'high', 'low', 'close', 'volume'}
    if not required.issubset(dfs):
        raise ValueError(f"Missing datasets: {required - set(dfs)}")

    # --- Filter abnormal security-days ---
    filtered_dfs = filter_abnormal_days(dfs)

    # --- Assess filtering impact ---
    excluded_mask = (
        dfs['close'].notna() &
        filtered_dfs['close'].isna()
    )

    count_security_days = int(
        excluded_mask.groupby(
            excluded_mask.index.normalize()
        ).any().sum().sum()
    )

    excluded = int(excluded_mask.sum().sum())
    total = int(dfs['close'].notna().sum().sum())

    excluded_pct = 100 * excluded / total if total else 0

    print(f'Affected security-days: {count_security_days}')
    print(f'Excluded observations: {excluded}')
    print(f'Excluded percentage: {excluded_pct:.6f}%')

    # --- Save filtered datasets ---
    FILTERED.mkdir(parents=True, exist_ok=True)

    for name, df in filtered_dfs.items():
        output = FILTERED / f'{name}.parquet'
        df.to_parquet(output, compression='zstd')
        print(f'Saved {output.name}: {df.shape}')


if __name__ == '__main__':
    main()