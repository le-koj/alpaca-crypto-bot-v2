from __future__ import annotations
import os, uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Any
import pandas as pd

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pyarrow import fs as _fs
    HAVE_PA = True
except Exception:
    HAVE_PA = False

@dataclass
class ParquetSink:
    """
    Utility class for persisting trading events and analytics into partitioned
    Parquet files.

    This class writes each record (trade, equity snapshot, stop-loss update, etc.)
    into a unique Parquet file organized by dataset name and date. The directory
    layout follows the pattern:

        <base_uri>/<dataset>/dt=YYYY-MM-DD/<uuid>.parquet

    where:
        * ``base_uri`` – Root storage location (local path or S3 URI).
        * ``dataset`` – Logical grouping name for the data (e.g., ``"trades"``).
        * ``dt=YYYY-MM-DD`` – Partitioned subfolder by UTC calendar date.
        * ``uuid`` – Random UUID4 string ensuring unique file names.

    This structure makes it easy to query with big-data frameworks (Spark, Dask,
    DuckDB, etc.), since Parquet partitioning by date is widely supported.

    Attributes
    ----------
    base_uri : str
        Root path or URI where Parquet data should be written.  
        Examples: ``"./analytics"`` for local storage,
        ``"s3://my-bucket/crypto-backtests"`` for S3.
    make_dirs : bool, default=True
        If True, missing local directories will be created automatically.  
        Ignored when writing to S3 (the S3 client handles bucket/prefix creation).
    """

    base_uri: str = "./analytics"
    make_dirs: bool = True

    def _is_s3(self) -> bool:
        """Check whether the configured base URI points to an S3 location.

        Returns
        -------
        bool
            True if ``base_uri`` starts with ``"s3://"`` (indicating remote
            S3 storage), False if it is a local filesystem path.

        Example
        -------
        >>> ParquetSink("s3://my-bucket/backtests")._is_s3()
        True
        >>> ParquetSink("./analytics")._is_s3()
        False
        """
        # S3 URIs always start with "s3://"
        return self.base_uri.startswith("s3://")

    def _date_part(self, ts: datetime) -> str:
        """Format the UTC date partition string from a timestamp.

        Args
        ----
        ts : datetime
            A datetime object (naive or timezone-aware). Will be converted to UTC.

        Returns
        -------
        str
            A string representing the UTC date in ``YYYY-MM-DD`` format,
            used to create date-partitioned Parquet folder paths.

        Example
        -------
        >>> from datetime import datetime, timezone
        >>> ParquetSink()._date_part(datetime(2025, 8, 31, 13, 0, tzinfo=timezone.utc))
        '2025-08-31'
        """
        # Normalize timestamp to UTC and format as YYYY-MM-DD
        return ts.astimezone(timezone.utc).strftime("%Y-%m-%d")

    def write(self, dataset: str, record: Dict[str, Any], ts: datetime) -> str:
        """Persist a single record as a Parquet file in a partitioned folder.

        This method converts a dictionary record into a one-row pandas DataFrame,
        appends a UTC timestamp column, and writes it to disk/cloud in
        date-partitioned Parquet format. Each record is written to a unique
        file (UUID-named) for append-only, streaming-friendly storage.

        File Layout
        -----------
        - Local filesystem:
          ``<base_uri>/<dataset>/dt=YYYY-MM-DD/<uuid>.parquet``

        - Amazon S3 (requires ``pyarrow`` and AWS credentials):
          ``s3://<bucket>/<prefix>/<dataset>/dt=YYYY-MM-DD/<uuid>.parquet``

        Args
        ----
        dataset : str
            Logical dataset name (e.g., ``"trades"``, ``"equity"``, ``"stop_changes"``).
        record : Dict[str, Any]
            Dictionary of values to store in the Parquet file. Keys must match
            column names for the dataset.
        ts : datetime
            Timestamp associated with the record. Converted to UTC for
            partition naming and stored as a column ``timestamp``.

        Returns
        -------
        str
            The full path (local file path or S3 URI) where the Parquet file
            was written.

        Raises
        ------
        RuntimeError
            If writing to S3 is requested but ``pyarrow`` or an appropriate
            filesystem connector is not available.
        Exception
            If any I/O error occurs during file writing.

        Notes
        -----
        - Uses :mod:`uuid` to generate unique filenames and avoid collisions.
        - Uses :mod:`pandas.DataFrame.to_parquet` for local storage and
          :mod:`pyarrow.parquet` with :class:`pyarrow.fs.S3FileSystem` for S3.
        - When ``make_dirs`` is True and using local storage, missing folders
          will be created automatically.
        """
        # Normalize timestamp to UTC
        ts = ts.astimezone(timezone.utc)

        # Create a one-row DataFrame from the record dictionary.
        df = pd.DataFrame([{**record, "timestamp": pd.Timestamp(ts)}])

        # Partition by date (in UTC).
        date_part = self._date_part(ts)
        rel = f"{dataset}/dt={date_part}/{uuid.uuid4().hex}.parquet"

        if self._is_s3():
            # Writing to S3 requires pyarrow + filesystem API
            if not HAVE_PA:
                raise RuntimeError("pyarrow is required for S3 Parquet writes. pip install pyarrow")
            path = f"{self.base_uri.rstrip('/')}/{rel}"
            # Use pyarrow's S3FileSystem to open a writable stream
            s3 = _fs.S3FileSystem()  # Will use IAM role or AWS credentials from env
            with s3.open_output_stream(path) as out:
                pq.write_table(pa.Table.from_pandas(df), out)
            return path
        else:
            # Local file system path: <base_uri>/<dataset>/dt=YYYY-MM-DD/<uuid>.parquet
            base = self.base_uri.rstrip("/")
            folder = os.path.join(base, dataset, f"dt={date_part}")

            # Ensure directories exist if requested
            if self.make_dirs:
                os.makedirs(folder, exist_ok=True)

            # Generate unique Parquet filename under the date partition
            path = os.path.join(folder, f"{uuid.uuid4().hex}.parquet")

            # Write the DataFrame to Parquet (no index column stored)
            df.to_parquet(path, index=False)
            return path
