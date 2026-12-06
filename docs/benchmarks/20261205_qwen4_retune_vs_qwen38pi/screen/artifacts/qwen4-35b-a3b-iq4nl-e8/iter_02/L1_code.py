import threading
import queue
import time
import uuid
from typing import Callable, Any, Optional


class JobQueue:
    """Basic FIFO job queue with background worker processing."""

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None,
                 max_size: int = 0, num_workers: int = 1):
        """
        :param handler: callable(data) -> result dict. Defaults to a pass-through.
        :param max_size: max pending jobs (0 = unlimited)
        :param num_workers: number of worker threads
        """
        self._jobs: "queue.Queue[tuple[str, dict]]" = queue.Queue(maxsize=max_size)
        self._results: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._handler = handler or (lambda data: {"status": "success", "data": data})
        self._shutdown = threading.Event()
        self._pending_ids: set[str] = set()
        self._done = threading.Semaphore(0)

        self._workers = [
            threading.Thread(target=self._worker, daemon=True,
                             name=f"job-worker-{i}")
            for i in range(num_workers)
        ]
        for w in self._workers:
            w.start()

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        with self._lock:
            if job_id in self._results or job_id in self._pending_ids:
                raise ValueError(f"job_id already exists: {job_id}")
            self._pending_ids.add(job_id)

        self._jobs.put((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result dict if the job is complete, else None."""
        with self._lock:
            return self._results.get(job_id)

    def wait_for(self, job_id: str, timeout: Optional[float] = None) -> Optional[dict]:
        """Block until the job finishes; return its result or None on timeout."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            result = self.get_result(job_id)
            if result is not None:
                return result
            if deadline is not None and time.monotonic() >= deadline:
                return None
            time.sleep(0.01)

    def _worker(self) -> None:
        while True:
            item = self._jobs.get()
            try:
                job_id, data = item
                try:
                    result = self._handler(data)
                    if not isinstance(result, dict):
                        result = {"status": "success", "result": result}
                    result.setdefault("job_id", job_id)
                    result.setdefault("status", "success")
                except Exception as exc:  # noqa: BLE001
                    result = {"job_id": job_id, "status": "failed", "error": str(exc)}

                with self._lock:
                    self._results[job_id] = result
                    self._pending_ids.discard(job_id)
                self._done.release()
            finally:
                self._jobs.task_done()

    def join(self) -> None:
        """Wait for all currently queued jobs to be processed."""
        self._jobs.join()

    def shutdown(self, wait: bool = True) -> None:
        """Stop worker threads."""
        self._shutdown.set()
        if wait:
            self.join()

    def __len__(self) -> int:
        with self._lock:
            return len(self._results)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.shutdown()


if __name__ == "__main__":
    def example_handler(data: dict) -> dict:
        return {"computed": sum(data.get("values", []))}

    with JobQueue(handler=example_handler) as q:
        jid = q.add_job("job1", {"values": [1, 2, 3]})
        q.add_job("job2", {"values": [4, 5]})
        print(jid)
        print(q.wait_for("job1", timeout=2))
        print(q.wait_for("job2", timeout=2))