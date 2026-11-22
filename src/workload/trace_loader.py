"""
Real-Trace Loader
==================
Loads and parses real-world disk I/O traces for cache simulation.

Supported formats:
  1. UMass I/O Trace format (.lis)   — space-separated: timestamp lba size rw
  2. FIU Traces (.csv)               — csv: timestamp, offset, size, r/w, ...
  3. Generic CSV                     — with configurable page_id column
  4. JSON traces                     — [{page_id, timestamp, ...}, ...]

Page ID mapping:
  Disk traces use Logical Block Addresses (LBAs). We map LBAs to synthetic
  page IDs by: page_id = lba // page_size_sectors.

The loader also creates synthetic data when no real traces are available.
"""

import os
import csv
import json
import math
from typing import Iterator, List, Tuple, Optional


AccessEvent = Tuple[int, str, str]  # (page_id, table_name, access_type)


class TraceLoader:
    """Loads real-world access traces from various formats."""

    PAGE_SIZE_SECTORS = 8   # 4096-byte page = 8 × 512-byte sectors

    def __init__(self, trace_dir: str = "data/traces",
                 page_size_sectors: int = 8):
        self.trace_dir = trace_dir
        self.page_size_sectors = page_size_sectors

    def load(self, filename: str, fmt: str = "auto",
             max_requests: int = 100000) -> List[AccessEvent]:
        """
        Load a trace file and return a list of AccessEvents.

        Parameters
        ----------
        filename : str
            Path to the trace file (relative to trace_dir or absolute).
        fmt : str
            Format: "umass", "fiu", "csv", "json", or "auto".
        max_requests : int
            Truncate after this many events.
        """
        path = filename if os.path.isabs(filename) else \
               os.path.join(self.trace_dir, filename)

        if not os.path.exists(path):
            raise FileNotFoundError(f"Trace file not found: {path}")

        if fmt == "auto":
            fmt = self._detect_format(path)

        parsers = {
            "umass": self._parse_umass,
            "fiu":   self._parse_fiu,
            "csv":   self._parse_csv_generic,
            "json":  self._parse_json,
        }
        if fmt not in parsers:
            raise ValueError(f"Unknown trace format: {fmt}")

        events = []
        for event in parsers[fmt](path):
            events.append(event)
            if len(events) >= max_requests:
                break
        return events

    def _detect_format(self, path: str) -> str:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".lis":
            return "umass"
        if ext == ".json":
            return "json"
        # Peek at first line
        try:
            with open(path, "r", errors="ignore") as f:
                first = f.readline()
            if "," in first:
                return "csv"
        except Exception:
            pass
        return "umass"

    def _parse_umass(self, path: str) -> Iterator[AccessEvent]:
        """UMass format: timestamp(ms) lba size(bytes) r/w extra..."""
        with open(path, "r", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 4:
                    continue
                try:
                    lba = int(parts[1])
                    rw = parts[3].strip().upper()
                    page_id = lba // self.page_size_sectors
                    access_type = "read" if "R" in rw else "write"
                    yield (page_id, "disk", access_type)
                except (ValueError, IndexError):
                    continue

    def _parse_fiu(self, path: str) -> Iterator[AccessEvent]:
        """FIU format: timestamp,pid,process,offset,size,r/w,..  (CSV)"""
        with open(path, "r", errors="ignore") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or row[0].startswith("#"):
                    continue
                try:
                    offset = int(row[3])
                    rw = row[5].strip().upper()
                    page_id = offset // (self.page_size_sectors * 512)
                    access_type = "read" if "R" in rw else "write"
                    yield (page_id, "disk", access_type)
                except (ValueError, IndexError):
                    continue

    def _parse_csv_generic(self, path: str,
                           page_col: int = 0, rw_col: int = -1
                           ) -> Iterator[AccessEvent]:
        """Generic CSV: first column is page_id, optional rw column."""
        with open(path, "r", errors="ignore") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or row[0].startswith("#"):
                    continue
                try:
                    page_id = int(row[page_col])
                    access_type = "read"
                    if rw_col >= 0 and len(row) > rw_col:
                        access_type = "write" if "W" in row[rw_col].upper() else "read"
                    yield (page_id, "file", access_type)
                except (ValueError, IndexError):
                    continue

    def _parse_json(self, path: str) -> Iterator[AccessEvent]:
        """JSON: list of {page_id, table_name?, access_type?}."""
        with open(path, "r", errors="ignore") as f:
            data = json.load(f)
        for item in data:
            try:
                page_id = int(item["page_id"])
                table = item.get("table_name", "default")
                access_type = item.get("access_type", "read")
                yield (page_id, table, access_type)
            except (KeyError, ValueError):
                continue

    def list_traces(self) -> List[str]:
        """List available trace files in trace_dir."""
        if not os.path.isdir(self.trace_dir):
            return []
        return [f for f in os.listdir(self.trace_dir)
                if os.path.isfile(os.path.join(self.trace_dir, f))]

    def save_json_trace(self, events: List[AccessEvent],
                        filename: str) -> str:
        """Save events as a JSON trace file for NoSQL storage."""
        os.makedirs(self.trace_dir, exist_ok=True)
        path = os.path.join(self.trace_dir, filename)
        data = [
            {"page_id": pid, "table_name": tbl, "access_type": atype}
            for pid, tbl, atype in events
        ]
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        return path
