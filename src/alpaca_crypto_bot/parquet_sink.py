# src/alpaca_crypto_bot/parquet_sink.py
from __future__ import annotations

import atexit
import io
import os
import threading
import time
import uuid
import decimal
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, DefaultDict
from collections import defaultdict

import pandas as pd

# Optional: integrate with your JSON logger if present
try:
    from .logging_setup import LOG
except Exception:  # pragma: no cover
    import logging
    LOG = logging.getLogger(__name__)
    if not LOG.handlers:
        logging.basicConfig(level=logging.INFO)

# Optional pyarrow imports (required for S3; recommended for local parquet for best compatibility)
try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pyarrow.fs as _fs
    HAVE_PA = True
except Exception as e:  # pragma: no cover
    LOG.debug("pyarrow import failed", exc_info=e)
    pa = None
    pq = None
    _fs = None
    HAVE_PA = False


# --------------------------------------------------------------------------------------
# Schema definitions for query engine parity & type safety
# --------------------------------------------------------------------------------------
if HAVE_PA:
    DATASET_SCHEMAS = {
        "trades": pa.schema([
            ("timestamp", pa.timestamp("us", tz="UTC")),
            ("action", pa.string()),
            ("symbol", pa.string()),
            ("price", pa.decimal128(18, 8)),      # Preserves exact price representation
            ("quantity", pa.decimal128(18, 8)),   # Preserves exact size representation
            ("stop_loss", pa.decimal128(18, 8)),
        ]),
        "equity": pa.schema([
            ("timestamp", pa.timestamp("us", tz="UTC")),
            ("equity_change", pa.decimal128(18, 8)),
            ("total_equity", pa.decimal128(18, 8)),
        ]),
        "stop_updates": pa.schema([
            ("timestamp", pa.timestamp("us", tz="UTC")),
            ("stop_loss", pa.decimal128(18, 8)),
            ("symbol", pa.string()),
            ("quantity", pa.decimal128(18, 8)),
            ("cost", pa.decimal128(18, 8)),
            ("new_price", pa.decimal128(18, 8)),
        ]),
        "bt_trades": pa.schema([
            ("timestamp", pa.timestamp("us", tz="UTC")),
            ("action", pa.string()),
            ("price", pa.decimal128(18, 8)),
            ("quantity", pa.decimal128(18, 8)),
            ("stop", pa.decimal128(18, 8)),
            ("realized_equity", pa.decimal128(18, 8)),
            ("available_equity", pa.decimal128(18, 8)),
        ]),
        "bt_equity": pa.schema([
            ("timestamp", pa.timestamp("us", tz="UTC")),
            ("equity", pa.decimal128(18, 8)),
            ("dupe", pa.bool_()),  # Strictly typed boolean (nullable)
        ])
    }
else:
    DATASET_SCHEMAS = {}


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------

@dataclass
class BufferedParquetSinkConfig:
    """Configuration for :class:`SafeBufferedParquetSink`.

    This dataclass encapsulates all tunables for buffering, partitioning, and output
    behavior. It supports both local filesystems and Amazon S3 via `pyarrow`.
    """

    base_uri: str = os.getenv("LOCAL_ANALYTICS_URI")
    make_dirs: bool = True
    partition_by_hour: bool = False
    compression: str = os.getenv("PARQUET_COMPRESSION")

    flush_every_n: int = os.getenv("PARQUET_FLUSH_EVERY_N")
    flush_every_seconds: int = os.getenv("PARQUET_FLUSH_EVERY_SECONDS")
    max_buffer_bytes: int = os.getenv("PARQUET_MAX_BUFFER_BYTES")

    retries: int = os.getenv("PARQUET_RETRIES")
    backoff_seconds: float = os.getenv("PARQUET_BACKOFF_SECONDS")
    start_background_flusher: bool = True

    enforce_schema: Optional[Dict[str, str]] = None
    file_naming: Optional[str] = None  # "uuid" | "counter" | "timestamp" | "timestamp_counter"

    def __post_init__(self) -> None:
        # Cast environment or config values to correct types safely
        if self.base_uri is None:
            self.base_uri = "./analytics"
        if self.compression is None:
            self.compression = "zstd"
        if self.flush_every_n is None:
            self.flush_every_n = 500
        else:
            self.flush_every_n = int(self.flush_every_n)
        if self.flush_every_seconds is None:
            self.flush_every_seconds = 3600
        else:
            self.flush_every_seconds = int(self.flush_every_seconds)
        if self.max_buffer_bytes is None:
            self.max_buffer_bytes = 8 * 1024 * 1024
        else:
            self.max_buffer_bytes = int(self.max_buffer_bytes)
        if self.retries is None:
            self.retries = 3
        else:
            self.retries = int(self.retries)
        if self.backoff_seconds is None:
            self.backoff_seconds = 0.75
        else:
            self.backoff_seconds = float(self.backoff_seconds)
        if self.file_naming is None:
            self.file_naming = os.getenv("PARQUET_FILE_NAMING", "timestamp_counter")


# --------------------------------------------------------------------------------------
# Buffered sink
# --------------------------------------------------------------------------------------

class SafeBufferedParquetSink:
    """Buffered Parquet writer with date/hour/symbol partitioning and transactional safety.

    This sink accumulates records in memory and flushes to Parquet when one of
    the following thresholds is met per partition (dataset + date + symbol):

    - Count: flush_every_n records
    - Size: max_buffer_bytes approximate serialized size
    - Time: flush_every_seconds elapsed since last flush
    """

    def __init__(self, config: Optional[BufferedParquetSinkConfig] = None) -> None:
        self.cfg = config or BufferedParquetSinkConfig()

        # Guard: S3 requires pyarrow
        if self._is_s3() and not HAVE_PA:
            LOG.error("pyarrow is required for S3 Parquet writes. `pip install pyarrow`")
            raise RuntimeError("pyarrow is required for S3 Parquet writes. `pip install pyarrow`")

        # (dataset, dt, hour?, symbol) → list of row dicts
        self._buffers: DefaultDict[Tuple[str, str, Optional[str], str], List[Dict[str, Any]]] = defaultdict(list)

        # Monotonic counters for per-partition naming if file_naming == "counter"
        self._counters: DefaultDict[Tuple[str, str, Optional[str], str], int] = defaultdict(int)

        # Synchronization
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._last_flush_ts: float = time.time()
        self._flusher_thread: Optional[threading.Thread] = None
        self._in_atexit: bool = False

        # Start background flusher if configured
        if self.cfg.start_background_flusher and self.cfg.flush_every_seconds > 0:
            self._flusher_thread = threading.Thread(
                target=self._flush_daemon, name="parquet-flusher", daemon=True
            )
            self._flusher_thread.start()

        # Always flush at process exit as a safety net
        atexit.register(self._atexit_flush)

        # Check write permissions for local URI early
        if not self._is_s3():
            self._check_write_permission(self.cfg.base_uri)

        LOG.info("parquet_sink_initialized", extra={
            "base_uri": self.cfg.base_uri,
            "partition_by_hour": self.cfg.partition_by_hour,
            "compression": self.cfg.compression,
            "flush_every_n": self.cfg.flush_every_n,
            "flush_every_seconds": self.cfg.flush_every_seconds,
            "max_buffer_bytes": self.cfg.max_buffer_bytes,
            "file_naming": self.cfg.file_naming,
        })

    def write(self, dataset: str, record: Dict[str, Any], ts: datetime, symbol: str = "UNKNOWN") -> None:
        """Append a single record to the in-memory buffer for its partition.

        Args:
            dataset: Logical dataset name (e.g. "trades", "equity").
            record: Row payload as a dict.
            ts: Event timestamp.
            symbol: Trading pair symbol (e.g. "XRP/USD").
        """
        if not isinstance(ts, datetime):
            LOG.error(f"TypeError: ts: {ts} must be a datetime before parquet can write")
            raise TypeError("ts must be a datetime")
        ts = ts.astimezone(timezone.utc)

        dt_str = ts.strftime("%Y-%m-%d")
        hour_str = ts.strftime("%H") if self.cfg.partition_by_hour else None
        key = (dataset, dt_str, hour_str, symbol)

        # Attach UTC timestamp in a pandas-friendly dtype
        row = dict(record)
        row["timestamp"] = pd.Timestamp(ts)

        # Validate and coerce columns using strict schemas
        schema = DATASET_SCHEMAS.get(dataset)
        if schema:
            # Ensure all schema fields are present
            for field in schema:
                if field.name not in row:
                    row[field.name] = None
            # Convert any pandas/numpy NaNs to None for clean PyArrow validation
            cleaned_row = {}
            for k, v in row.items():
                if pd.isna(v) or v is pd.NA:
                    cleaned_row[k] = None
                else:
                    cleaned_row[k] = v
            row = cleaned_row

        with self._lock:
            self._buffers[key].append(row)

            # Flush on count threshold
            if len(self._buffers[key]) >= self.cfg.flush_every_n:
                self._flush_key(key)
                return

            # Flush on size threshold (approximate)
            approx_bytes = self._approx_buffer_size_bytes(self._buffers[key], dataset)
            if approx_bytes >= self.cfg.max_buffer_bytes:
                self._flush_key(key)
                return

            # Opportunistic time-based flush if no background thread
            if not self._flusher_thread and self.cfg.flush_every_seconds > 0:
                if (time.time() - self._last_flush_ts) >= self.cfg.flush_every_seconds:
                    self._flush_all_locked()

    def flush(self) -> None:
        """Flush all partitions to Parquet immediately."""
        with self._lock:
            self._flush_all_locked()

    def close(self) -> None:
        """Stop background flusher and flush remaining buffers."""
        self._stop_event.set()
        if self._flusher_thread and self._flusher_thread.is_alive():
            self._flusher_thread.join(timeout=5.0)
        with self._lock:
            self._flush_all_locked()
        if not self._in_atexit:
            LOG.info("parquet_sink_closed")

    # ----------------------------- internals ------------------------------------

    def _is_s3(self) -> bool:
        return self.cfg.base_uri.strip().lower().startswith("s3://")

    def _check_write_permission(self, path: str) -> None:
        """Verify that the active process has write permissions on the target path.
        
        Walks up the directory tree to find the first ancestor that exists and checks
        write permissions on it. Raises PermissionError if write permission is missing.
        """
        curr = os.path.abspath(path)
        while curr:
            if os.path.exists(curr):
                if not os.access(curr, os.W_OK):
                    raise PermissionError(
                        f"Active process does not have write permissions for target path: '{path}' "
                        f"(nearest existing ancestor: '{curr}')."
                    )
                return
            parent = os.path.dirname(curr)
            if parent == curr:  # reached root
                break
            curr = parent
        raise PermissionError(f"No existing ancestor found for path: '{path}' to check write permissions.")

    def _folder_for(self, dataset: str, dt: str, hour: Optional[str], symbol: str) -> str:
        base = self.cfg.base_uri.rstrip("/")
        sanitized_symbol = symbol.replace("/", "_")
        if hour is not None:
            return os.path.join(base, dataset, f"symbol={sanitized_symbol}", f"dt={dt}", f"hour={hour}")
        return os.path.join(base, dataset, f"symbol={sanitized_symbol}", f"dt={dt}")

    def _next_filename(self, key: Tuple[str, str, Optional[str], str]) -> str:
        naming = self.cfg.file_naming
        if naming == "counter":
            self._counters[key] += 1
            return f"{self._counters[key]:06d}.parquet"
        elif naming == "timestamp":
            now = datetime.now(timezone.utc)
            ts_str = now.strftime("%Y%m%d_%H%M%S_%f")
            return f"{ts_str}.parquet"
        elif naming == "timestamp_counter":
            self._counters[key] += 1
            now = datetime.now(timezone.utc)
            ts_str = now.strftime("%Y%m%d_%H%M%S_%f")
            return f"{ts_str}_{self._counters[key]:06d}.parquet"
        else:
            return f"{uuid.uuid4().hex}.parquet"

    def _rel_path_for(self, dataset: str, dt: str, hour: Optional[str], symbol: str, key: Tuple[str, str, Optional[str], str]) -> str:
        sanitized_symbol = symbol.replace("/", "_")
        if hour is not None:
            return f"{dataset}/symbol={sanitized_symbol}/dt={dt}/hour={hour}/{self._next_filename(key)}"
        return f"{dataset}/symbol={sanitized_symbol}/dt={dt}/{self._next_filename(key)}"

    def _enforce_dataframe_types(self, df: pd.DataFrame, dataset: str) -> pd.DataFrame:
        schema = DATASET_SCHEMAS.get(dataset)
        if not schema:
            return df
        
        df = df.copy()
        for field in schema:
            col = field.name
            if col not in df.columns:
                df[col] = None
            
            # 1. Decimal type conversion
            if pa.types.is_decimal(field.type):
                df[col] = df[col].apply(
                    lambda x: decimal.Decimal(f"{x:.8f}") if pd.notna(x) and x is not None else None
                )
            # 2. Boolean type conversion
            elif pa.types.is_boolean(field.type):
                df[col] = df[col].apply(
                    lambda x: bool(x) if pd.notna(x) and x is not None else None
                )
            # 3. Timestamp type conversion
            elif pa.types.is_timestamp(field.type):
                df[col] = pd.to_datetime(df[col], utc=True)
                
        # Reorder columns to match schema exactly
        cols = [field.name for field in schema]
        return df[cols]

    def _approx_buffer_size_bytes(self, rows: List[Dict[str, Any]], dataset: str) -> int:
        if not rows:
            return 0
        try:
            df = pd.DataFrame(rows)
            df = self._enforce_dataframe_types(df, dataset)
            bio = io.BytesIO()
            if HAVE_PA:
                schema = DATASET_SCHEMAS.get(dataset)
                table = pa.Table.from_pandas(df, schema=schema)
                pq.write_table(table, bio, compression=self.cfg.compression)
            else:
                bio.write(df.to_csv(index=False).encode("utf-8"))
            return bio.tell()
        except Exception:
            return self.cfg.max_buffer_bytes + 1

    def _flush_daemon(self) -> None:  # pragma: no cover
        while not self._stop_event.is_set():
            time.sleep(max(0.25, min(5.0, self.cfg.flush_every_seconds)))
            try:
                with self._lock:
                    if self.cfg.flush_every_seconds > 0 and (time.time() - self._last_flush_ts) >= self.cfg.flush_every_seconds:
                        self._flush_all_locked()
            except Exception as e:
                if not self._in_atexit:
                    LOG.error("parquet_background_flush_error", extra={"error_log": str(e)})

    def _flush_all_locked(self) -> None:
        keys = list(self._buffers.keys())
        for key in keys:
            self._flush_key(key)
        self._last_flush_ts = time.time()

    def _flush_key(self, key: Tuple[str, str, Optional[str], str]) -> None:
        rows = self._buffers.get(key)
        if not rows:
            return

        # Build dataframe and enforce types/schemas
        df = pd.DataFrame(rows)
        dataset, dt_str, hour_str, symbol = key
        df = self._enforce_dataframe_types(df, dataset)

        # Determine path and write (atomic swap or S3 stream)
        if self._is_s3():
            rel_path = self._rel_path_for(dataset, dt_str, hour_str, symbol, key)
            out_path = f"{self.cfg.base_uri.rstrip('/')}/{rel_path}"
            self._write_parquet_s3(df, out_path, dataset)
        else:
            folder = self._folder_for(dataset, dt_str, hour_str, symbol)
            self._check_write_permission(folder)
            if self.cfg.make_dirs:
                os.makedirs(folder, exist_ok=True)
            out_path = os.path.join(folder, self._next_filename(key))
            self._write_parquet_local_atomic(df, out_path, dataset)

        # Clear buffer ONLY after successful write operation completes cleanly
        with self._lock:
            self._buffers[key] = []

        if not self._in_atexit:
            LOG.info("parquet_flush", extra={"dataset": dataset, "rows": len(df), "path": out_path})

    def _write_parquet_local_atomic(self, df: pd.DataFrame, path: str, dataset: str) -> None:
        folder = os.path.dirname(path)
        tmp_filename = f".tmp.{os.path.basename(path)}"
        tmp_path = os.path.join(folder, tmp_filename)

        for attempt in range(self.cfg.retries + 1):
            try:
                if HAVE_PA:
                    schema = DATASET_SCHEMAS.get(dataset)
                    table = pa.Table.from_pandas(df, schema=schema)
                    pq.write_table(table, tmp_path, compression=self.cfg.compression)
                else:
                    df.to_parquet(tmp_path, index=False)

                # Hardware flush
                if os.path.exists(tmp_path):
                    fd = os.open(tmp_path, os.O_RDWR)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)

                # Atomic replace
                os.replace(tmp_path, path)
                return
            except Exception as e:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except Exception:
                        pass
                if attempt >= self.cfg.retries:
                    if not self._in_atexit:
                        LOG.error("parquet_write_error", extra={"target": "local", "path": path, "error_log": str(e)})
                    raise
                delay = (self.cfg.backoff_seconds * (2 ** attempt)) + 0.1 * attempt
                if not self._in_atexit:
                    LOG.warning("parquet_retry_local", extra={"attempt": attempt + 1, "sleep": delay, "path": path})
                time.sleep(delay)

    def _write_parquet_s3(self, df: pd.DataFrame, s3_uri: str, dataset: str) -> None:
        if not HAVE_PA:
            raise RuntimeError("pyarrow is required for S3 Parquet writes. `pip install pyarrow`")
        fs = _fs.S3FileSystem()
        for attempt in range(self.cfg.retries + 1):
            try:
                with fs.open_output_stream(s3_uri) as out:
                    schema = DATASET_SCHEMAS.get(dataset)
                    table = pa.Table.from_pandas(df, schema=schema)
                    pq.write_table(table, out, compression=self.cfg.compression)
                return
            except Exception as e:
                if attempt >= self.cfg.retries:
                    if not self._in_atexit:
                        LOG.error("parquet_write_error", extra={"target": "s3", "path": s3_uri, "error_log": str(e)})
                    raise
                delay = (self.cfg.backoff_seconds * (2 ** attempt)) + 0.1 * attempt
                if not self._in_atexit:
                    LOG.warning("parquet_retry_s3", extra={"attempt": attempt + 1, "sleep": delay, "path": s3_uri})
                time.sleep(delay)

    def _atexit_flush(self) -> None:  # pragma: no cover
        try:
            self._in_atexit = True
            self.close()
        except Exception:
            pass


# For backward compatibility with existing codebase imports
BufferedParquetSink = SafeBufferedParquetSink
