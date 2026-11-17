import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests


# ----------------------

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / 'data' / 'raw'
MANIFEST = OUTPUT / '_fugle_run.json'
ERROR_FILE = OUTPUT / '_fugle_errors.json'
BASE_URL = "https://api.fugle.tw/marketdata/v1.0/stock"
API_KEY = os.environ.get('FUGLE_API_KEY', '').strip()

WORKERS = 3
WINDOW_DAYS = 364
REQUEST_INTERVAL = 1.1
MAX_ATTEMPTS = 6

TAIPEI = ZoneInfo('Asia/Taipei')
STOP = threading.Event()
LOCAL = threading.local()
PRINT_LOCK = threading.Lock()
META_KEY = b'fugle_download'

COLUMNS = ['date', 'open', 'high', 'low', 'close','volume']
SCHEMA = pa.schema(
    [pa.field("date", pa.timestamp("us", tz="Asia/Taipei"))]
    + [pa.field(column, pa.float64()) for column in COLUMNS[1:]]
)

class Cancelled(Exception):
    pass


class FatalAPIError(Exception):
    pass


class RequestGate:
    def __init__(self):
        self.lock = threading.Lock()
        self.next_request = 0.0
        self.cooldown_until = 0.0

    def acquire(self):
        while not STOP.is_set():
            with self.lock:
                now = time.monotonic()
                delay = max(
                    self.next_request,
                    self.cooldown_until,
                ) - now

                if delay <= 0:
                    self.next_request = now + REQUEST_INTERVAL
                    return

            STOP.wait(min(delay, 1.0))

        raise Cancelled()

    def cooldown(self, seconds):
        with self.lock:
            self.cooldown_until = max(
                self.cooldown_until,
                time.monotonic() + seconds,
            )


GATE = RequestGate()


def log(message):
    with PRINT_LOCK:
        print(message, flush=True)


def get_session():
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        LOCAL.session.headers.update({
            "X-API-KEY": API_KEY,
            "Accept": "application/json",
        })
    return LOCAL.session


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    temporary.replace(path)


def api_get(endpoint, params, allow_no_data=False):
    last_error = "Unknown error"

    for attempt in range(MAX_ATTEMPTS):
        GATE.acquire()

        try:
            with get_session().get(
                f"{BASE_URL}/{endpoint}",
                params=params,
                timeout=(30, 60),
            ) as response:
                status = response.status_code

                if status in (401, 403):
                    STOP.set()
                    raise FatalAPIError(
                        f"HTTP {status}: check API key and account permissions."
                    )

                if status == 404 and allow_no_data:
                    return None

                if status == 429:
                    try:
                        delay = float(
                            response.headers.get("Retry-After", "60")
                        )
                    except ValueError:
                        delay = 60.0

                    GATE.cooldown(max(60.0, delay))
                    last_error = "HTTP 429: rate limit"

                elif status >= 500:
                    last_error = f"HTTP {status}: server error"

                elif status != 200:
                    raise RuntimeError(
                        f"HTTP {status}: {endpoint}; parameters: {params}"
                    )

                else:
                    payload = response.json()
                    if not isinstance(payload, dict):
                        raise RuntimeError("Unexpected API response structure.")
                    return payload

        except requests.RequestException as exc:
            last_error = type(exc).__name__

        log(
            f"Retry {attempt + 1}/{MAX_ATTEMPTS}: "
            f"{endpoint}: {last_error}"
        )

        if attempt + 1 < MAX_ATTEMPTS:
            if STOP.wait(min(2 ** attempt, 30)):
                raise Cancelled()

    raise RuntimeError(
        f"{endpoint}: failed after {MAX_ATTEMPTS} attempts: {last_error}"
    )


def load_manifest():
    if MANIFEST.exists():
        result = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if result.get("version") != 1:
            raise RuntimeError("Unsupported download manifest.")
        return result

    log("Fetching the stock list from Fugle...")

    payload = api_get(
        "intraday/tickers",
        {"type": "EQUITY", "exchange": "TWSE"},
    )
    records = payload.get("data")

    if not isinstance(records, list):
        raise RuntimeError("Fugle returned an invalid stock list.")

    symbols = set()

    for row in records:
        if not isinstance(row, dict):
            continue

        symbol = str(row.get("symbol", "")).strip()
        industry = str(row.get("industry", "")).strip()

        if (
            len(symbol) == 4
            and symbol.isascii()
            and symbol.isdigit()
            and not symbol.startswith("0")
            and industry != "00"
        ):
            symbols.add(symbol)

    if not symbols:
        raise RuntimeError("Fugle returned no eligible stocks.")

    result = {
        "version": 1,
        "source": "Fugle",
        "universe_source": f"{BASE_URL}/intraday/tickers",
        "universe_definition": (
            "Current TWSE four-digit company stocks; "
            "exclude leading-zero codes and industry 00"
        ),
        "timeframe": "5",
        "start": "2023-05-23",
        "end_exclusive": datetime.now(TAIPEI).date().isoformat(),
        "symbols": sorted(symbols),
    }

    write_json(MANIFEST, result)
    return result


def make_windows(start, end):
    windows = []

    while start < end:
        boundary = min(start + timedelta(days=WINDOW_DAYS), end)
        windows.append((
            start.isoformat(),
            (boundary - timedelta(days=1)).isoformat(),
        ))
        start = boundary

    return windows


def normalize(rows, start, end):
    frame = pd.DataFrame(rows)

    if not set(COLUMNS).issubset(frame.columns):
        raise RuntimeError("Response is missing required OHLCV columns.")

    frame = frame[COLUMNS].copy()
    frame["date"] = pd.to_datetime(
        frame["date"], utc=True, errors="raise"
    ).dt.tz_convert("Asia/Taipei")

    for column in COLUMNS[1:]:
        frame[column] = pd.to_numeric(
            frame[column], errors="raise"
        ).astype("float64")

    if frame.isna().any().any():
        raise RuntimeError("Response contains missing OHLCV values.")

    lower = pd.Timestamp(start, tz="Asia/Taipei")
    upper = pd.Timestamp(
        date.fromisoformat(end) + timedelta(days=1),
        tz="Asia/Taipei",
    )

    valid_dates = (frame["date"] >= lower) & (frame["date"] < upper)
    if not valid_dates.all():
        raise RuntimeError("Response contains out-of-range candle dates.")

    if (frame["volume"] < 0).any():
        raise RuntimeError("Response contains negative volume.")

    return (
        frame.sort_values("date")
        .drop_duplicates("date", keep="last")
        .reset_index(drop=True)
    )


def save_checkpoint(path, frame, state):
    table = pa.Table.from_pandas(
        frame,
        schema=SCHEMA,
        preserve_index=False,
        safe=True,
    )

    metadata = dict(table.schema.metadata or {})
    metadata[META_KEY] = json.dumps(state).encode("utf-8")
    table = table.replace_schema_metadata(metadata)

    temporary = path.with_suffix(".parquet.tmp")
    pq.write_table(
        table,
        temporary,
        compression="zstd",
        compression_level=3,
    )
    temporary.replace(path)


def download_stock(symbol, manifest, windows):
    if STOP.is_set():
        raise Cancelled()

    path = OUTPUT / f"{symbol}_ohlc.parquet"

    identity = {
        "source": "Fugle",
        "symbol": symbol,
        "timeframe": "5",
        "start": manifest["start"],
        "end_exclusive": manifest["end_exclusive"],
        "volume_unit": "lots_of_1000_shares",
        "price_unit": "TWD",
        "timezone": "Asia/Taipei",
    }

    if path.exists():
        table = pq.read_table(path)
        metadata = table.schema.metadata or {}

        if META_KEY not in metadata:
            raise RuntimeError("Existing file has no download metadata.")

        state = json.loads(metadata[META_KEY].decode("utf-8"))

        if any(state.get(key) != value for key, value in identity.items()):
            raise RuntimeError("Existing file does not match this download.")

        frame = table.to_pandas()

    else:
        frame = pa.Table.from_batches([], schema=SCHEMA).to_pandas()
        state = {
            **identity,
            "completed_windows": [],
            "empty_windows": [],
        }

    completed = {
        tuple(window) for window in state["completed_windows"]
    }
    new_windows = 0

    for start, end in windows:
        if STOP.is_set():
            raise Cancelled()

        if (start, end) in completed:
            continue

        payload = api_get(
            f"historical/candles/{symbol}",
            {
                "from": start,
                "to": end,
                "timeframe": "5",
                "fields": "open,high,low,close,volume",
                "sort": "asc",
            },
            allow_no_data=True,
        )

        if payload is None:
            state["empty_windows"].append([start, end])

        else:
            if str(payload.get("symbol")) != symbol:
                raise RuntimeError("Response symbol mismatch.")

            if str(payload.get("timeframe")) != "5":
                raise RuntimeError("Response timeframe mismatch.")

            rows = payload.get("data")
            if not isinstance(rows, list) or not rows:
                raise RuntimeError("Unexpected empty or invalid candle data.")

            incoming = normalize(rows, start, end)
            frame = (
                pd.concat([frame, incoming], ignore_index=True)
                .sort_values("date")
                .drop_duplicates("date", keep="last")
                .reset_index(drop=True)
            )

        state["completed_windows"].append([start, end])
        state["rows"] = len(frame)
        save_checkpoint(path, frame, state)
        new_windows += 1

    return len(frame), new_windows, len(state["empty_windows"])


def main():
    if not API_KEY:
        raise SystemExit(
            "FUGLE_API_KEY is missing. Set it in this PowerShell session."
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    try:
        manifest = load_manifest()
    except KeyboardInterrupt:
        raise SystemExit("Stopped.")
    except Exception as exc:
        raise SystemExit(f"Startup failed: {exc}")

    windows = make_windows(
        date.fromisoformat(manifest["start"]),
        date.fromisoformat(manifest["end_exclusive"]),
    )

    symbols = manifest["symbols"]
    total = len(symbols)
    errors = {}
    finished = 0
    interrupted = False
    started = time.monotonic()

    log(f"Stocks: {total}; workers: {WORKERS}; timeframe: 5 minutes")
    log(
        f"Start: {manifest['start']}; "
        f"end, exclusive: {manifest['end_exclusive']}"
    )
    log(f"Output: {OUTPUT}")
    log("Volume unit: lots of 1000 shares.")
    log("Existing checkpoints will be resumed.")

    executor = ThreadPoolExecutor(max_workers=WORKERS)
    futures = {}

    try:
        futures = {
            executor.submit(
                download_stock, symbol, manifest, windows
            ): symbol
            for symbol in symbols
        }

        for future in as_completed(futures):
            symbol = futures[future]

            try:
                rows, new_windows, empty = future.result()
                finished += 1
                elapsed = (time.monotonic() - started) / 60

                log(
                    f"[{finished}/{total}] {symbol}: {rows:,} rows; "
                    f"{new_windows} new windows; "
                    f"{empty} no-data windows; "
                    f"elapsed {elapsed:.1f} min"
                )

            except Cancelled:
                continue

            except Exception as exc:
                errors[symbol] = str(exc)
                log(f"FAILED {symbol}: {exc}")

                if isinstance(exc, FatalAPIError):
                    STOP.set()
                    break

    except KeyboardInterrupt:
        interrupted = True
        STOP.set()
        log("Stopping. Waiting for active requests; checkpoints are preserved.")

    finally:
        executor.shutdown(
            wait=True,
            cancel_futures=STOP.is_set(),
        )
        write_json(ERROR_FILE, errors)

    elapsed = (time.monotonic() - started) / 60
    log(
        f"Reported completed stocks: {finished}/{total}; "
        f"errors: {len(errors)}; elapsed: {elapsed:.1f} minutes."
    )

    if interrupted or STOP.is_set() or errors:
        log("Run the same command again to resume unfinished downloads.")
        raise SystemExit(130 if interrupted else 1)

    log("Download completed.")


if __name__ == "__main__":
    main()