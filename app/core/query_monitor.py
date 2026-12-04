"""Bounded request history for the single-worker query service."""

from collections import OrderedDict
from threading import Lock
from time import time
from uuid import uuid4

from app.utils.task_utils import get_done_task_list, get_running_task_list


class QueryMonitor:
    def __init__(self, capacity: int = 200):
        self.capacity = capacity
        self._records = OrderedDict()
        self._active = set()
        self._lock = Lock()

    def start(self, session_id: str, query: str) -> str | None:
        with self._lock:
            if session_id in self._active:
                return None
            self._active.add(session_id)
            request_id = str(uuid4())
            self._records[request_id] = {
                "request_id": request_id, "session_id": session_id, "query": query,
                "status": "processing", "started_at": time(), "updated_at": time(),
                "latency_ms": None, "answer_len": 0, "error": "",
                "done_list": [], "running_list": [],
            }
            self._trim()
            return request_id

    def _trim(self):
        while len(self._records) > self.capacity:
            expired = next((key for key, item in self._records.items()
                            if item["status"] != "processing"), None)
            if expired is None:
                break
            del self._records[expired]

    def finish(self, request_id: str, *, answer: str = "", error: str = ""):
        with self._lock:
            item = self._records[request_id]
            item.update(
                status="failed" if error else "completed", updated_at=time(),
                latency_ms=round((time() - item["started_at"]) * 1000),
                answer_len=len(answer), error=error,
                done_list=get_done_task_list(item["session_id"]),
                running_list=get_running_task_list(item["session_id"]),
            )
            self._active.discard(item["session_id"])
            self._trim()

    def _snapshot(self, item):
        result = dict(item)
        if result["status"] == "processing":
            result.update(done_list=get_done_task_list(result["session_id"]),
                          running_list=get_running_task_list(result["session_id"]))
        result["done_count"] = len(result["done_list"])
        result["running_count"] = len(result["running_list"])
        return result

    def recent(self, limit: int = 200):
        with self._lock:
            records = [self._snapshot(item) for item in reversed(self._records.values())]
        completed = sum(item["status"] == "completed" for item in records)
        failed = sum(item["status"] == "failed" for item in records)
        latencies = sorted(item["latency_ms"] for item in records if item["latency_ms"] is not None)
        return {
            "items": records[:limit],
            "summary": {
                "total": len(records), "completed": completed, "failed": failed,
                "processing": len(records) - completed - failed,
                "success_rate": round(completed / (completed + failed) * 100, 1) if completed + failed else None,
                "p95_latency_ms": latencies[max(0, (len(latencies) * 95 + 99) // 100 - 1)] if latencies else None,
            },
        }

    def get(self, request_id: str):
        with self._lock:
            item = self._records.get(request_id)
            if item is None:
                item = next((value for value in reversed(self._records.values())
                             if value["session_id"] == request_id), None)
            return self._snapshot(item) if item else None


query_monitor = QueryMonitor()
