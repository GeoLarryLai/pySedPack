# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Background job runner with Stage k/K · n / N (xx%) progress and Cancel support."""

from __future__ import annotations

import gc
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from ..timeline import TimelineCancelled


@dataclass
class Job:
    id: str
    title: str
    state: str = "running"  # running | done | error | cancelled
    stage_k: int = 1
    stage_K: int = 1
    n: int = 0
    N: int = 1
    message: str = ""
    result: Any = None
    error: str | None = None
    t0: float = field(default_factory=time.time)
    t1: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def update(self, stage_k: int, stage_K: int, n: int, N: int, message: str = "") -> None:
        self.stage_k = max(1, int(stage_k))
        self.stage_K = max(1, int(stage_K))
        self.n = max(0, int(n))
        self.N = max(1, int(N))
        self.message = str(message)

    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def cancel(self) -> None:
        self.cancel_event.set()

    def as_dict(self) -> dict[str, Any]:
        end = self.t1 if self.t1 is not None else time.time()
        return {
            "id": self.id,
            "title": self.title,
            "state": self.state,
            "stage_k": self.stage_k,
            "stage_K": self.stage_K,
            "n": self.n,
            "N": self.N,
            "message": self.message,
            "result": self.result,
            "error": self.error,
            "seconds": round(max(0.0, end - self.t0), 2),
        }


class JobRunner:
    def __init__(self, keep: int = 20):
        self._lock = threading.Lock()
        self.jobs: dict[str, Job] = {}
        self.keep = keep

    def start(self, title: str, fn: Callable[[Job], Any], *, sync: bool = False) -> Job:
        job = Job(id=uuid.uuid4().hex[:10], title=title)
        with self._lock:
            self.jobs[job.id] = job
            for k in list(self.jobs)[: -self.keep]:
                if self.jobs[k].state != "running":
                    self.jobs.pop(k, None)

        def body() -> None:
            try:
                job.result = fn(job)
                if job.is_cancelled():
                    job.state = "cancelled"
                    job.message = "Cancelled"
                else:
                    job.n = job.N
                    job.stage_k = job.stage_K
                    job.state = "done"
            except TimelineCancelled:
                job.state = "cancelled"
                job.message = "Cancelled"
            except Exception as ex:
                job.error = f"{type(ex).__name__}: {ex}"
                job.state = "error"
                traceback.print_exc()
            finally:
                job.t1 = time.time()
                gc.collect()

        if sync:
            body()
        else:
            threading.Thread(target=body, daemon=True, name=f"pysedpack-job-{job.id}").start()
        return job

    def get(self, jid: str) -> Job | None:
        return self.jobs.get(jid)

    def cancel(self, jid: str) -> Job | None:
        job = self.jobs.get(jid)
        if job is not None and job.state == "running":
            job.cancel()
        return job

    def wait(self, jid: str, timeout: float = 300.0) -> Job:
        t0 = time.time()
        while self.jobs[jid].state == "running":
            if time.time() - t0 > timeout:
                raise TimeoutError(jid)
            time.sleep(0.02)
        return self.jobs[jid]
