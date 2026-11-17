import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] # find the project directory
SOURCE = ROOT / 'data' / 'raw'
PROCESSED = ROOT / 'data' / 'processed'

def main():
    PROCESSED.mkdir(parents=True, exist_ok=True) # create directory 'data/processed'
    files = sorted(SOURCE.glob('*_ohlc.parquet')) # find the existing files in 'RAW'
    if not files:
        raise SystemExit('no raw stocks prices were found')

    for field in ['open', 'high', 'low', 'close', 'volume']: # gather one feqture every time
        columns = []
        for path in files:
            ticker = path.name.removesuffix('_ohlc.parquet') # remove the suffix
            df = pd.read_parquet(path, columns=['date', field]) # create df
            series = df.set_index('date')[field] # transform to pandas Series
            series.name = ticker
            columns.append(series)
        dataset = pd.concat(columns, axis=1).sort_index()
        output = PROCESSED / f'{field}.parquet'
        dataset.to_parquet(output, compression='zstd')
        print(f'saved {output.name}: {dataset.shape}')

if __name__ == "__main__":
    main()