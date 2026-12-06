import threading
import queue
import time
import uuid
from collections import deque
from typing import Any, Callable, Dict, Optional


class JobQueue:
    """A simple FIFO job queue with background processing."""

    def __init__(
        self,
        processor: Optional[Callable[[dict], dict]] = None,
        num_workers: int = 1,
        max_queue_size: int = 0,
    ) -> None:
        self._jobs: Dict[str, dict] = {}          # job_id -> job record
        self._results: Dict[str, dict] = {}      # job_id -> result envelope
        self._order: deque = deque()             # FIFO ordering of job_ids
        self._lock = threading.Lock()
        self._pending: "queue.Queue[str]" = queue.Queue(maxsize=max_queue_size)
        self._done = threading.Event()
        self._closed = False
        self._processor = processor or self._default_processor
        self._workers = [
            threading.Thread(target=self._worker, name=f"job-queue-worker-{i}", daemon=True)
            for i in range(num_workers)
        ]
        for worker in self._workers:
            worker.start()

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        if job_id in self._jobs:
            raise ValueError(f"Duplicate job_id: {job_id}")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        with self._lock:
            self._jobs[job_id] = {
                "job_id": job_id,
                "data": data,
                "status": "queued",
                "created_at": time.time(),
            }
            self._order.append(job_id)

        self._pending.put(job_id)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result of a completed job, or None if not ready."""
        with self._lock:
            if job_id not in self._jobs:
                return None
            return self._results.get(job_id)

    def get_status(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job["status"] if job else None

    def is_finished(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._results

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until every queued job has a result. True if all done."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                pending = [j for j in self._order if j not in self._results]
            if not pending:
                return True
            if deadline is None:
                # Sleep briefly and re-check; keeps shutdown responsive.
                time.sleep(0.01)
            elif time.monotonic() >= deadline:
                return False

    def shutdown(self, timeout: Optional[float] = None) -> None:
        """Stop accepting new jobs and drain the queue, then stop workers."""
        self._closed = True
        for _ in range(len(self._workers)):
            try:
                self._pending.put_nowait(None)
            except queue.Full:
                self._pending.put(None)
        deadline = None if timeout is None else time.monotonic() + timeout
        for worker in self._workers:
            if deadline is None:
                worker.join()
            else:
                worker.join(max(0.0, deadline - time.monotonic()))

    # ------------------------------------------------------------ Internals

    def _default_processor(self, data: dict) -> dict:
        task = data.get("task")
        if task is None:
            return {"status": "ok", "echo": data}
        return {"status": "ok", "task": task, "result": data}

    def _worker(self) -> None:
        while True:
            job_id = self._pending.get()
            try:
                if job_id is None:
                    continue
                self._process(job_id)
            finally:
                self._pending.task_done()

    def _process(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            data = dict(job["data"])
            job["status"] = "running"

        try:
            output = self._processor(data)
            envelope = {
                "job_id": job_id,
                "status": "success",
                "result": output if isinstance(output, dict) else {"value": output},
                "finished_at": time.time(),
            }
        except Exception as exc:  # noqa: BLE001 - job errors are reported, not raised
            envelope = {
                "job_id": job_id,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "finished_at": time.time(),
            }

        with self._lock:
            self._jobs[job_id]["status"] = envelope["status"]
            self._results[job_id] = envelope

    # ------------------------------------------------------ Context manager

    def __enter__(self) -> "JobQueue":
        return self

    def __exit__(self, *exc_info) -> None:
        self.shutdown()


if __name__ == "__main__":
    def handle(data: dict) -> dict:
        if data.get("task") == "add":
            return {"sum": data["a"] + data["b"]}
        time.sleep(0.05)
        return {"echo": data}

    with JobQueue(processor=handle, num_workers=2) as jq:
        id1 = jq.add_job("job1", {"task": "add", "a": 2, "b": 3})
        id2 = jq.add_job("job2", {"task": "process_data"})
        jq.wait(timeout=5)
        print(id1, jq.get_result(id1))
        print(id2, jq.get_result(id2))
        print("missing:", jq.get_result("nope"))