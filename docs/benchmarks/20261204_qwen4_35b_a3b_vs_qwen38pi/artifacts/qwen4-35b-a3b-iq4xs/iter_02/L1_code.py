import queue
import threading
import uuid
from typing import Any, Callable, Dict, Optional


class Job:
    def __init__(self, job_id: str, data: dict):
        self.job_id = job_id
        self.data = data


class JobQueue:
    def __init__(self, worker_fn: Optional[Callable[[dict], dict]] = None):
        self._queue = queue.Queue()
        self._jobs: Dict[str, Job] = {}
        self._results: Dict[str, dict] = {}
        self._lock = threading.Lock()
        self._worker_fn = worker_fn
        self._workers: list[threading.Thread] = []
        self._running = False

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"Duplicate job_id: {job_id}")
            self._jobs[job_id] = Job(job_id, data)
        self._queue.put(job_id)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            return self._results.get(job_id)

    def start_workers(self, num_workers: int = 1) -> None:
        self._running = True
        for _ in range(num_workers):
            t = threading.Thread(target=self._worker_loop, daemon=True)
            t.start()
            self._workers.append(t)

    def stop_workers(self) -> None:
        self._running = False
        self._queue.put(None)  # sentinel to wake workers
        for t in self._workers:
            t.join()
        self._workers.clear()

    def process_next(self) -> Optional[str]:
        """Process a single job synchronously (FIFO). Returns job_id or None."""
        try:
            job_id = self._queue.get_nowait()
        except queue.Empty:
            return None
        self._process(job_id)
        return job_id

    def _worker_loop(self) -> None:
        while self._running:
            job_id = self._queue.get()
            if job_id is None:
                break
            self._process(job_id)

    def _process(self, job_id: str) -> None:
        job = self._jobs.get(job_id)
        if job is None:
            return
        if self._worker_fn is not None:
            result = self._worker_fn(job.data)
        else:
            result = {"job_id": job_id, "data": job.data, "status": "completed"}
        with self._lock:
            self._results[job_id] = result