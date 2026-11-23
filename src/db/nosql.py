"""
NoSQL Trace Store
==================
Stores semi-structured access traces as JSON documents.
Mimics a MongoDB-compatible document store using the filesystem +
a JSON index file — no external server required.

Each trace is stored as a separate JSON file; the index file
maps trace_id → metadata.  Supports:
  - insert_trace(trace_id, events, metadata)
  - get_trace(trace_id) → List[AccessEvent]
  - list_traces()
  - delete_trace(trace_id)
  - query_traces(filter_fn) — filter by metadata

If pymongo is available and a connection URI is provided, it will
use MongoDB instead of the filesystem store.
"""

import os
import json
import time
import re
from typing import Any, Callable, Dict, List, Optional, Tuple
from datetime import datetime, timezone

try:
    import pymongo
    PYMONGO_AVAILABLE = True
except ImportError:
    PYMONGO_AVAILABLE = False


AccessEvent = Tuple[int, str, str]


class _FilesystemStore:
    """Filesystem-backed document store (no server needed)."""

    def __init__(self, store_dir: str):
        self.store_dir = os.path.abspath(store_dir)
        self.index_path = os.path.join(self.store_dir, "_index.json")
        os.makedirs(self.store_dir, exist_ok=True)
        if os.path.exists(self.index_path):
            with open(self.index_path) as f:
                self._index: Dict = json.load(f)
        else:
            self._index = {}

    def _save_index(self):
        with open(self.index_path, "w") as f:
            json.dump(self._index, f, indent=2)

    def _safe_path(self, trace_id: str) -> str:
        """Validate trace_id and verify canonical directory containment (anti path-traversal)."""
        if not trace_id or not isinstance(trace_id, str):
            raise ValueError("trace_id must be a non-empty string")
        if not re.match(r"^[a-zA-Z0-9_\-\.]+$", trace_id) or ".." in trace_id:
            raise ValueError(f"Security error: invalid trace_id '{trace_id}' (path traversal or illegal character)")
        path = os.path.abspath(os.path.join(self.store_dir, f"{trace_id}.json"))
        if os.path.commonpath([self.store_dir, path]) != self.store_dir:
            raise ValueError(f"Security error: path traversal escape detected for trace_id '{trace_id}'")
        return path

    def insert(self, trace_id: str, events: List[AccessEvent],
               metadata: Dict) -> None:
        path = self._safe_path(trace_id)
        valid_events = []
        for e in events:
            if not isinstance(e, (tuple, list)) or len(e) < 3:
                raise ValueError(f"Invalid access event structure: {e}")
            pid = e[0]
            if not isinstance(pid, int) or pid < 0:
                raise ValueError(f"Invalid page_id in trace: {pid}")
            valid_events.append({"page_id": pid, "table_name": str(e[1]), "access_type": str(e[2])})

        doc = {
            "trace_id": trace_id,
            "metadata": metadata,
            "event_count": len(valid_events),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "events": valid_events
        }
        with open(path, "w") as f:
            json.dump(doc, f)
        self._index[trace_id] = {
            "path": path,
            "metadata": metadata,
            "event_count": len(valid_events),
            "created_at": doc["created_at"],
        }
        self._save_index()

    def get(self, trace_id: str) -> Optional[Dict]:
        path = self._safe_path(trace_id)
        if trace_id not in self._index or not os.path.exists(path):
            return None
        with open(path) as f:
            return json.load(f)

    def get_events(self, trace_id: str) -> List[AccessEvent]:
        doc = self.get(trace_id)
        if doc is None:
            return []
        return [(e["page_id"], e["table_name"], e["access_type"])
                for e in doc.get("events", [])]

    def list(self) -> List[Dict]:
        return [
            {"trace_id": tid, **meta}
            for tid, meta in self._index.items()
        ]

    def delete(self, trace_id: str) -> bool:
        path = self._safe_path(trace_id)
        if trace_id not in self._index:
            return False
        if os.path.exists(path):
            os.remove(path)
        del self._index[trace_id]
        self._save_index()
        return True

    def query(self, filter_fn: Callable[[Dict], bool]) -> List[Dict]:
        return [item for item in self.list() if filter_fn(item)]


class _MongoStore:
    """MongoDB-backed document store."""

    def __init__(self, uri: str, db_name: str = "buffer_cache_db"):
        client = pymongo.MongoClient(uri)
        db = client[db_name]
        self._traces = db["traces"]
        self._traces.create_index("trace_id", unique=True)

    def insert(self, trace_id: str, events: List[AccessEvent],
               metadata: Dict) -> None:
        doc = {
            "trace_id": trace_id,
            "metadata": metadata,
            "event_count": len(events),
            "created_at": datetime.utcnow(),
            "events": [
                {"page_id": e[0], "table_name": e[1], "access_type": e[2]}
                for e in events
            ]
        }
        self._traces.replace_one({"trace_id": trace_id}, doc, upsert=True)

    def get(self, trace_id: str) -> Optional[Dict]:
        return self._traces.find_one({"trace_id": trace_id}, {"_id": 0})

    def get_events(self, trace_id: str) -> List[AccessEvent]:
        doc = self.get(trace_id)
        if doc is None:
            return []
        return [(e["page_id"], e["table_name"], e["access_type"])
                for e in doc.get("events", [])]

    def list(self) -> List[Dict]:
        return list(self._traces.find(
            {}, {"_id": 0, "events": 0}
        ))

    def delete(self, trace_id: str) -> bool:
        result = self._traces.delete_one({"trace_id": trace_id})
        return result.deleted_count > 0

    def query(self, filter_fn: Callable[[Dict], bool]) -> List[Dict]:
        return [d for d in self.list() if filter_fn(d)]


class NoSQLTraceStore:
    """
    Unified NoSQL trace store.
    Uses MongoDB if uri is provided and pymongo is available;
    falls back to filesystem JSON store.
    """

    def __init__(self, store_dir: str = "data/traces/nosql",
                 mongo_uri: str = None,
                 mongo_db: str = "buffer_cache_db"):
        if mongo_uri and PYMONGO_AVAILABLE:
            try:
                self._backend = _MongoStore(mongo_uri, mongo_db)
                self.backend_type = "mongodb"
                return
            except Exception as e:
                print(f"[NoSQLStore] MongoDB connection failed ({e}), "
                      f"using filesystem store")
        self._backend = _FilesystemStore(store_dir)
        self.backend_type = "filesystem"

    def insert_trace(self, trace_id: str, events: List[AccessEvent],
                     metadata: Dict = None) -> None:
        """Store a full access trace document."""
        self._backend.insert(trace_id, events, metadata or {})

    def get_trace(self, trace_id: str) -> List[AccessEvent]:
        """Retrieve events for a stored trace."""
        return self._backend.get_events(trace_id)

    def get_trace_doc(self, trace_id: str) -> Optional[Dict]:
        """Retrieve the full trace document including metadata."""
        return self._backend.get(trace_id)

    def list_traces(self) -> List[Dict]:
        """List all stored traces (without event data)."""
        return self._backend.list()

    def delete_trace(self, trace_id: str) -> bool:
        return self._backend.delete(trace_id)

    def query_traces(self, filter_fn: Callable[[Dict], bool]) -> List[Dict]:
        """Filter traces by metadata predicate."""
        return self._backend.query(filter_fn)

    def replay_trace(self, trace_id: str) -> List[AccessEvent]:
        """Alias for get_trace; semantically 'replay for cache simulation'."""
        return self.get_trace(trace_id)
