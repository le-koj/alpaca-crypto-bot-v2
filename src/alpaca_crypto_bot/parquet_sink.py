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
    Write one Parquet file per event:
      <base_uri>/<dataset>/dt=YYYY-MM-DD/<uuid>.parquet
    base_uri may be local path (./analytics) or S3 URI (s3://bucket/prefix).
    """
    base_uri: str = "./analytics"
    make_dirs: bool = True

    def _is_s3(self) -> bool:
        return self.base_uri.startswith("s3://")

    def _date_part(self, ts: datetime) -> str:
        return ts.astimezone(timezone.utc).strftime("%Y-%m-%d")

    def write(self, dataset: str, record: Dict[str, Any], ts: datetime) -> str:
        ts = ts.astimezone(timezone.utc)
        df = pd.DataFrame([{**record, "timestamp": pd.Timestamp(ts)}])
        date_part = self._date_part(ts)
        rel = f"{dataset}/dt={date_part}/{uuid.uuid4().hex}.parquet"

        if self._is_s3():
            if not HAVE_PA:
                raise RuntimeError("pyarrow is required for S3 Parquet writes. pip install pyarrow")
            path = f"{self.base_uri.rstrip('/')}/{rel}"
            s3 = _fs.S3FileSystem()  # uses env/role creds
            with s3.open_output_stream(path) as out:
                pq.write_table(pa.Table.from_pandas(df), out)
            return path
        else:
            base = self.base_uri.rstrip("/")
            folder = os.path.join(base, dataset, f"dt={date_part}")
            if self.make_dirs:
                os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, f"{uuid.uuid4().hex}.parquet")
            df.to_parquet(path, index=False)
            return path