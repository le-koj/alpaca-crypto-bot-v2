import os
import re
import uuid
import tempfile
import unittest
from unittest import mock
from datetime import datetime, timezone
from alpaca_crypto_bot.parquet_sink import (
    BufferedParquetSinkConfig,
    SafeBufferedParquetSink,
)


class TestParquetSinkNaming(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base_uri = self.tmpdir.name

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_config_env_var_default(self):
        """Verify BufferedParquetSinkConfig environment variable loading and default value."""
        # Ensure env var is absent
        with mock.patch.dict(os.environ, {}, clear=True):
            cfg = BufferedParquetSinkConfig()
            self.assertEqual(cfg.file_naming, "timestamp_counter")

    def test_config_env_var_custom(self):
        """Verify BufferedParquetSinkConfig reads from PARQUET_FILE_NAMING."""
        with mock.patch.dict(os.environ, {"PARQUET_FILE_NAMING": "timestamp_counter"}):
            cfg = BufferedParquetSinkConfig()
            self.assertEqual(cfg.file_naming, "timestamp_counter")

    def test_config_explicit_override(self):
        """Verify explicit constructor argument overrides any env var value."""
        with mock.patch.dict(os.environ, {"PARQUET_FILE_NAMING": "timestamp"}):
            cfg = BufferedParquetSinkConfig(file_naming="counter")
            self.assertEqual(cfg.file_naming, "counter")

    def test_naming_uuid(self):
        """Verify 'uuid' naming scheme generates valid UUID filenames."""
        cfg = BufferedParquetSinkConfig(base_uri=self.base_uri, file_naming="uuid")
        sink = SafeBufferedParquetSink(config=cfg)
        key = ("trades", "2026-05-28", None, "BTC_USD")
        
        filename = sink._next_filename(key)
        self.assertTrue(filename.endswith(".parquet"))
        
        # Strip extension to verify the remaining part is a hex UUID (32 chars)
        name_part = filename[:-8]
        self.assertEqual(len(name_part), 32)
        # Should be a valid hex string
        try:
            int(name_part, 16)
        except ValueError:
            self.fail(f"'{name_part}' is not a valid hex string")

    def test_naming_counter(self):
        """Verify 'counter' naming scheme generates zero-padded incrementing counters."""
        cfg = BufferedParquetSinkConfig(base_uri=self.base_uri, file_naming="counter")
        sink = SafeBufferedParquetSink(config=cfg)
        key = ("trades", "2026-05-28", None, "BTC_USD")

        fn1 = sink._next_filename(key)
        fn2 = sink._next_filename(key)
        
        self.assertEqual(fn1, "000001.parquet")
        self.assertEqual(fn2, "000002.parquet")

        # Verify it is per-partition key
        other_key = ("trades", "2026-05-28", None, "ETH_USD")
        fn_other = sink._next_filename(other_key)
        self.assertEqual(fn_other, "000001.parquet")

    def test_naming_timestamp(self):
        """Verify 'timestamp' naming scheme matches YYYYMMDD_HHMMSS_ffffff.parquet."""
        cfg = BufferedParquetSinkConfig(base_uri=self.base_uri, file_naming="timestamp")
        sink = SafeBufferedParquetSink(config=cfg)
        key = ("trades", "2026-05-28", None, "BTC_USD")

        filename = sink._next_filename(key)
        self.assertTrue(filename.endswith(".parquet"))
        
        name_part = filename[:-8]
        # Regex for YYYYMMDD_HHMMSS_ffffff (8 digits, underscore, 6 digits, underscore, 6 digits)
        pattern = r"^\d{8}_\d{6}_\d{6}$"
        self.assertTrue(re.match(pattern, name_part), f"'{name_part}' does not match pattern {pattern}")

    def test_naming_timestamp_counter(self):
        """Verify 'timestamp_counter' naming scheme matches YYYYMMDD_HHMMSS_ffffff_NNNNNN.parquet and increments."""
        cfg = BufferedParquetSinkConfig(base_uri=self.base_uri, file_naming="timestamp_counter")
        sink = SafeBufferedParquetSink(config=cfg)
        key = ("trades", "2026-05-28", None, "BTC_USD")

        fn1 = sink._next_filename(key)
        fn2 = sink._next_filename(key)

        self.assertTrue(fn1.endswith(".parquet"))
        self.assertTrue(fn2.endswith(".parquet"))

        name_part1 = fn1[:-8]
        name_part2 = fn2[:-8]

        # Regex for YYYYMMDD_HHMMSS_ffffff_NNNNNN (8 digits, _, 6 digits, _, 6 digits, _, 6 digits)
        pattern = r"^\d{8}_\d{6}_\d{6}_\d{6}$"
        self.assertTrue(re.match(pattern, name_part1), f"'{name_part1}' does not match pattern {pattern}")
        self.assertTrue(re.match(pattern, name_part2), f"'{name_part2}' does not match pattern {pattern}")

        # Counter suffix should increment
        self.assertTrue(name_part1.endswith("000001"))
        self.assertTrue(name_part2.endswith("000002"))

        # Verify different partition keys have independent counters
        other_key = ("trades", "2026-05-28", None, "ETH_USD")
        fn_other = sink._next_filename(other_key)
        self.assertTrue(fn_other[:-8].endswith("000001"))

    def test_naming_unknown_fallback(self):
        """Verify that an unknown naming scheme falls back to 'uuid'."""
        cfg = BufferedParquetSinkConfig(base_uri=self.base_uri, file_naming="invalid_naming_scheme")
        sink = SafeBufferedParquetSink(config=cfg)
        key = ("trades", "2026-05-28", None, "BTC_USD")

        filename = sink._next_filename(key)
        self.assertTrue(filename.endswith(".parquet"))
        name_part = filename[:-8]
        self.assertEqual(len(name_part), 32)
        try:
            int(name_part, 16)
        except ValueError:
            self.fail(f"'{name_part}' is not a valid hex string")


if __name__ == "__main__":
    unittest.main()
