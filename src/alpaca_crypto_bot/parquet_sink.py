# src/alpaca_crypto_bot/parquet_sink.py
from __future__ import annotations

import atexit
import io
import os
import threading
import time
import uuid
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
# Configuration
# --------------------------------------------------------------------------------------

@dataclass
class BufferedParquetSinkConfig:
    """Configuration for :class:`BufferedParquetSink`.

    This dataclass encapsulates all tunables for buffering, partitioning, and output
    behavior. It supports both local filesystems and Amazon S3 via `pyarrow`.

    Attributes:
        base_uri (str):
            Root destination for outputs. Examples:
            - Local: ``"./analytics"``
            - S3: ``"s3://my-bucket/crypto-bot"``
        make_dirs (bool):
            When writing locally, create directories on demand.
        partition_by_hour (bool):
            If ``True``, adds an hour partition in addition to date partition, producing
            paths like ``.../dataset/dt=YYYY-MM-DD/hour=HH/*.parquet``.
        compression (str):
            Parquet compression codec. Common choices: ``"zstd"`` (smaller),
            ``"snappy"`` (faster), ``"gzip"`` (compatible).
        flush_every_n (int):
            Flush threshold by **buffered record count** per (dataset, date[, hour]).
        flush_every_seconds (int):
            Flush threshold by **elapsed time** (seconds). Checked by a background
            thread if enabled, or opportunistically on write if not.
            Use ``0`` to disable time-based flushing.
        max_buffer_bytes (int):
            Flush threshold by **approximate in-memory size** (bytes) per partition.
        retries (int):
            Max write retries for local/S3 IO before surfacing an error.
        backoff_seconds (float):
            Base backoff for retries. Combined as ``base * (2**attempt) + jitter``.
        start_background_flusher (bool):
            If ``True`` and ``flush_every_seconds > 0``, spawns a background thread
            that periodically flushes all partitions.
        enforce_schema (Optional[Dict[str, str]]):
            Optional **schema enforcement** by column name → pandas dtype string
            (e.g., ``{"symbol": "string", "price": "float64", "timestamp": "datetime64[ns, UTC]"}``).
            Columns not listed pass through. Missing columns are created as NA.
        file_naming (str):
            Output filename strategy: ``"uuid"`` (default) creates a UUID per flush,
            or ``"counter"`` to create monotonic names per partition (e.g. 0001.parquet).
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
    file_naming: str = "uuid"  # "uuid" | "counter"


# --------------------------------------------------------------------------------------
# Buffered sink
# --------------------------------------------------------------------------------------

class BufferedParquetSink:
    """Buffered Parquet writer with date/hour partitioning and S3 support.

    This sink accumulates records **in memory** and flushes to Parquet when one of
    the following thresholds is met **per partition** (dataset + date [+ hour]):

    - **Count**: ``flush_every_n`` records
    - **Size**: ``max_buffer_bytes`` approximate serialized size
    - **Time**: ``flush_every_seconds`` elapsed since last flush

    It also supports:

    - **Background flusher**: periodic flush check in a daemon thread
    - **Retries with backoff**: for both local and S3 writes
    - **Schema enforcement**: optional casting/creation of required columns
    - **Compression choice**: e.g., ``zstd`` or ``snappy``
    - **Local or S3 outputs**: using ``pyarrow.fs`` for S3

    The output layout is:

    ``<base_uri>/<dataset>/dt=YYYY-MM-DD[/hour=HH]/<file>.parquet``

    Example:
        >>> sink = BufferedParquetSink(
        ...     BufferedParquetSinkConfig(
        ...         base_uri="s3://my-bucket/crypto-bot",
        ...         partition_by_hour=False,
        ...         compression="zstd",
        ...         flush_every_n=500,
        ...         flush_every_seconds=60,
        ...     )
        ... )
        >>> sink.write("trades", {"symbol": "XRP/USD", "price": 2.5}, datetime.now(timezone.utc))
        >>> sink.flush()   # flush all partitions immediately
        >>> sink.close()   # stop background thread and flush any remaining

    Thread-safety:
        - :meth:`write` is thread-safe.
        - The background flusher (if enabled) runs as a daemon and uses the same lock.
        - :meth:`flush` and :meth:`close` are safe to call from any thread.

    Notes:
        - S3 support requires ``pyarrow``. If missing, a ``RuntimeError`` is raised.
        - Approximate size uses a temporary in-memory Parquet/CSV to estimate bytes.

    """

    # ----------------------------- ctor / lifecycle -----------------------------

    def __init__(self, config: Optional[BufferedParquetSinkConfig] = None) -> None:
        """Initialize the sink and, if configured, start the background flusher.

        Args:
            config: Optional configuration. If not provided, :class:`BufferedParquetSinkConfig`
                defaults are used.

        Raises:
            RuntimeError: If writing to S3 without ``pyarrow`` available.
        """
        self.cfg = config or BufferedParquetSinkConfig()

        # Guard: S3 requires pyarrow
        if self._is_s3() and not HAVE_PA:
            LOG.error("pyarrow is required for S3 Parquet writes. `pip install pyarrow`")
            raise RuntimeError("pyarrow is required for S3 Parquet writes. `pip install pyarrow`")

        # (dataset, dt, hour?) → list of row dicts
        self._buffers: DefaultDict[Tuple[str, str, Optional[str]], List[Dict[str, Any]]] = defaultdict(list)

        # Monotonic counters for per-partition naming if file_naming == "counter"
        self._counters: DefaultDict[Tuple[str, str, Optional[str]], int] = defaultdict(int)

        # Synchronization
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._last_flush_ts: float = time.time()
        self._flusher_thread: Optional[threading.Thread] = None

        # Start background flusher if configured
        if self.cfg.start_background_flusher and self.cfg.flush_every_seconds > 0:
            self._flusher_thread = threading.Thread(
                target=self._flush_daemon, name="parquet-flusher", daemon=True
            )
            self._flusher_thread.start()

        # Always flush at process exit as a safety net
        atexit.register(self._atexit_flush)

        LOG.info("parquet_sink_initialized", extra={
            "base_uri": self.cfg.base_uri,
            "partition_by_hour": self.cfg.partition_by_hour,
            "compression": self.cfg.compression,
            "flush_every_n": self.cfg.flush_every_n,
            "flush_every_seconds": self.cfg.flush_every_seconds,
            "max_buffer_bytes": self.cfg.max_buffer_bytes,
            "file_naming": self.cfg.file_naming,
            "enforce_schema": bool(self.cfg.enforce_schema),
        })

    # ----------------------------- public api -----------------------------------

    def write(self, dataset: str, record: Dict[str, Any], ts: datetime) -> None:
        """Append a single record to the in-memory buffer for its partition.

        Args:
            dataset:
                Logical dataset name (e.g., ``"trades"``, ``"equity"``, ``"stop_updates"``).
            record:
                Row payload as a dict. A UTC ``timestamp`` column is added (or overwritten).
            ts:
                Event timestamp; converted to UTC and used for partitioning (date/hour).

        Raises:
            TypeError: If ``ts`` is not a :class:`datetime.datetime` instance.
        """
        if not isinstance(ts, datetime):
            LOG.error(f"TpyeError: ts: {ts} must be a datetime before parquet can write")
            raise TypeError("ts must be a datetime")
        ts = ts.astimezone(timezone.utc)

        dt_str = ts.strftime("%Y-%m-%d")
        hour_str = ts.strftime("%H") if self.cfg.partition_by_hour else None
        key = (dataset, dt_str, hour_str)

        # Attach UTC timestamp in a pandas-friendly dtype
        row = dict(record)
        row["timestamp"] = pd.Timestamp(ts)

        with self._lock:
            # Optionally apply schema enforcement (add missing columns / cast dtypes)
            if self.cfg.enforce_schema:
                row = self._coerce_row_to_schema(row, self.cfg.enforce_schema)

            self._buffers[key].append(row)

            # Flush on count threshold
            if len(self._buffers[key]) >= self.cfg.flush_every_n:
                self._flush_key(key)
                return

            # Flush on size threshold (approximate)
            approx_bytes = self._approx_buffer_size_bytes(self._buffers[key])
            if approx_bytes >= self.cfg.max_buffer_bytes:
                self._flush_key(key)
                return

            # Opportunistic time-based flush if no background thread
            if not self._flusher_thread and self.cfg.flush_every_seconds > 0:
                if (time.time() - self._last_flush_ts) >= self.cfg.flush_every_seconds:
                    self._flush_all_locked()

    def flush(self) -> None:
        """Flush **all** partitions to Parquet immediately.

        This is useful during controlled shutdown or test assertions.
        """
        with self._lock:
            self._flush_all_locked()

    def close(self) -> None:
        """Stop the background flusher (if any) and flush remaining buffers.

        Safe to call multiple times. Intended for graceful shutdown paths.
        """
        self._stop_event.set()
        if self._flusher_thread and self._flusher_thread.is_alive():
            self._flusher_thread.join(timeout=5.0)
        with self._lock:
            self._flush_all_locked()
        LOG.info("parquet_sink_closed")

    # ----------------------------- internals ------------------------------------

    def _is_s3(self) -> bool:
        """Return ``True`` if ``base_uri`` is an S3 URI, otherwise ``False``."""
        return self.cfg.base_uri.strip().lower().startswith("s3://")

    def _date_parts(self, ts_utc: datetime) -> Tuple[str, Optional[str]]:
        """Return (date_str, hour_str_or_None) for a UTC timestamp."""
        dt_str = ts_utc.strftime("%Y-%m-%d")
        hour_str = ts_utc.strftime("%H") if self.cfg.partition_by_hour else None
        return dt_str, hour_str

    def _folder_for(self, dataset: str, dt: str, hour: Optional[str]) -> str:
        """Return the output folder path for a partition."""
        base = self.cfg.base_uri.rstrip("/")
        if hour is not None:
            return os.path.join(base, dataset, f"dt={dt}", f"hour={hour}")
        return os.path.join(base, dataset, f"dt={dt}")

    def _next_filename(self, key: Tuple[str, str, Optional[str]]) -> str:
        """Return a filename for the next flush, using the configured naming mode."""
        if self.cfg.file_naming == "counter":
            self._counters[key] += 1
            return f"{self._counters[key]:06d}.parquet"
        # default: UUID
        return f"{uuid.uuid4().hex}.parquet"

    def _rel_path_for(self, dataset: str, dt: str, hour: Optional[str], key: Tuple[str, str, Optional[str]]) -> str:
        """Return the relative parquet path (for S3) using partition folders and a file name."""
        if hour is not None:
            return f"{dataset}/dt={dt}/hour={hour}/{self._next_filename(key)}"
        return f"{dataset}/dt={dt}/{self._next_filename(key)}"

    def _coerce_row_to_schema(self, row: Dict[str, Any], schema: Dict[str, str]) -> Dict[str, Any]:
        """Ensure row has required columns and approximate pandas dtypes.

        Notes:
            - Missing columns are created with ``pd.NA``.
            - Very light casting is performed; complex tz-aware casting should be
              handled upstream when possible.
        """
        coerced = dict(row)
        for col, dtype in schema.items():
            if col not in coerced:
                coerced[col] = pd.NA
            # lightweight casting for common cases
            try:
                if dtype.startswith("datetime64"):
                    coerced[col] = pd.to_datetime(coerced[col], utc=True)
                elif dtype.startswith("float"):
                    coerced[col] = float(coerced[col]) if coerced[col] is not pd.NA else pd.NA
                elif dtype.startswith("int"):
                    coerced[col] = int(coerced[col]) if coerced[col] is not pd.NA else pd.NA
                elif dtype == "string":
                    coerced[col] = (None if coerced[col] is pd.NA else str(coerced[col]))
            except Exception:
                # If casting fails, leave as-is; parquet writer will still handle it,
                # but downstream consumers should validate schema.
                pass
        return coerced

    def _approx_buffer_size_bytes(self, rows: List[Dict[str, Any]]) -> int:
        """Return an approximate serialized size (bytes) for a set of rows.

        Implementation detail:
            - Prefers in-memory Parquet via ``pyarrow`` when available (more accurate).
            - Falls back to CSV in-memory approximation when ``pyarrow`` is missing.
            - On error, returns a value *above* the configured threshold to force a flush.
        """
        if not rows:
            return 0
        try:
            df = pd.DataFrame(rows)
            bio = io.BytesIO()
            if HAVE_PA:
                table = pa.Table.from_pandas(df)
                pq.write_table(table, bio, compression=self.cfg.compression)
            else:
                bio.write(df.to_csv(index=False).encode("utf-8"))
            return bio.tell()
        except Exception:
            # Force flush if estimation fails
            return self.cfg.max_buffer_bytes + 1

    def _flush_daemon(self) -> None:  # pragma: no cover
        """Background flusher that periodically checks the time threshold."""
        while not self._stop_event.is_set():
            time.sleep(max(0.25, min(5.0, self.cfg.flush_every_seconds)))
            try:
                with self._lock:
                    if self.cfg.flush_every_seconds > 0 and (time.time() - self._last_flush_ts) >= self.cfg.flush_every_seconds:
                        self._flush_all_locked()
            except Exception as e:
                LOG.error("parquet_background_flush_error", extra={"message": str(e)})

    def _flush_all_locked(self) -> None:
        """Flush all partitions under the current lock."""
        keys = list(self._buffers.keys())
        for key in keys:
            self._flush_key(key)
        self._last_flush_ts = time.time()

    def _flush_key(self, key: Tuple[str, str, Optional[str]]) -> None:
        """Flush a single partition to a Parquet file.

        Behavior:
            - Creates a DataFrame from the buffered rows
            - Clears the buffer **before** attempting IO to reduce duplicate writes on retry
            - Writes to local or S3 based on ``base_uri``
            - Emits a JSON log on success/failure
        """
        rows = self._buffers.get(key)
        if not rows:
            return

        # Snapshot & clear buffer first to minimize duplicates on retry
        df = pd.DataFrame(rows)
        self._buffers[key] = []

        dataset, dt_str, hour_str = key

        # Determine final path
        if self._is_s3():
            rel_path = self._rel_path_for(dataset, dt_str, hour_str, key)
            out_path = f"{self.cfg.base_uri.rstrip('/')}/{rel_path}"
            self._write_parquet_s3(df, out_path)
        else:
            folder = self._folder_for(dataset, dt_str, hour_str)
            if self.cfg.make_dirs:
                os.makedirs(folder, exist_ok=True)
            out_path = os.path.join(folder, self._next_filename(key))
            self._write_parquet_local(df, out_path)

        LOG.info("parquet_flush", extra={"dataset": dataset, "rows": len(df), "path": out_path})

    def _write_parquet_local(self, df: pd.DataFrame, path: str) -> None:
        """Write a Parquet file to local filesystem with retries and backoff."""
        for attempt in range(self.cfg.retries + 1):
            try:
                if HAVE_PA:
                    table = pa.Table.from_pandas(df)
                    pq.write_table(table, path, compression=self.cfg.compression)
                else:
                    # pandas.to_parquet will still require a parquet engine; we assume pyarrow is available in prod.
                    df.to_parquet(path, index=False)
                return
            except Exception as e:
                if attempt >= self.cfg.retries:
                    LOG.error("parquet_write_error", extra={"target": "local", "path": path, "message": str(e)})
                    raise
                delay = (self.cfg.backoff_seconds * (2 ** attempt)) + 0.1 * attempt
                LOG.warning("parquet_retry_local", extra={"attempt": attempt + 1, "sleep": delay, "path": path})
                time.sleep(delay)

    def _write_parquet_s3(self, df: pd.DataFrame, s3_uri: str) -> None:
        """Write a Parquet file to S3 using pyarrow's filesystem with retries and backoff."""
        if not HAVE_PA:
            raise RuntimeError("pyarrow is required for S3 Parquet writes. `pip install pyarrow`")
        fs = _fs.S3FileSystem()  # Relies on environment/role credentials
        for attempt in range(self.cfg.retries + 1):
            try:
                with fs.open_output_stream(s3_uri) as out:
                    table = pa.Table.from_pandas(df)
                    pq.write_table(table, out, compression=self.cfg.compression)
                return
            except Exception as e:
                if attempt >= self.cfg.retries:
                    LOG.error("parquet_write_error", extra={"target": "s3", "path": s3_uri, "message": str(e)})
                    raise
                delay = (self.cfg.backoff_seconds * (2 ** attempt)) + 0.1 * attempt
                LOG.warning("parquet_retry_s3", extra={"attempt": attempt + 1, "sleep": delay, "path": s3_uri})
                time.sleep(delay)

    def _atexit_flush(self) -> None:  # pragma: no cover
        """Flush at interpreter exit as a last resort (errors are only logged)."""
        try:
            self.close()
        except Exception as e:
            LOG.error("parquet_atexit_flush_error", extra={"message": str(e)})

