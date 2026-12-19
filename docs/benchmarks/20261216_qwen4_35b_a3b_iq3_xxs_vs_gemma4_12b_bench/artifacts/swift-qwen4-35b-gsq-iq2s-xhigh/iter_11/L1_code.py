import threading
from collections import deque


class JobQueue:
    def __init__(self, handler=None, workers: int = 1, maxsize: int | None = None):
        self._handler = handler or (lambda data: {"status": "completed", "result": data})
        self._pending = deque()          # FIFO order
        self._seen = set()
        self._results = {}
        self._maxsize = maxsize
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._running = True
        self._threads = []
        for i in range(max(workers, 0)):
            t = threading.Thread(target=self._worker, name=f"job-queue-worker-{i}", daemon=True)
            t.start()
            self._threads.append(t)

    # ---------------------------------------------------------------- public

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._seen:
                raise ValueError(f"duplicate job_id: {job_id}")
            if self._maxsize is not None and len(self._pending) >= self._maxsize:
                raise OverflowError("queue is full")
            self._seen.add(job_id)
            self._pending.append((job_id, dict(data)))
            self._condition.notify()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def process_next(self):
        """Process the oldest pending job synchronously. Returns job_id or None."""
        with self._lock:
            if not self._pending:
                return None
            job_id, data = self._pending.popleft()
        self._execute(job_id, data)
        return job_id

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def wait_all(self, timeout: float | None = None) -> bool:
        with self._condition:
            deadline = None if timeout is None else _now() + timeout
            while any(job_id not in self._results for job_id, _ in self._pending):
                if deadline is None:
                    self._condition.wait(0.05)
                else:
                    remaining = deadline - _now()
                    if remaining <= 0:
                        return False
                    self._condition.wait(remaining)
            return True

    def shutdown(self):
        with self._lock:
            self._running = False
            self._condition.notify_all()
        for t in self._threads:
            t.join(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.shutdown()

    # -------------------------------------------------------------- internal

    def _worker(self):
        while True:
            with self._lock:
                while not self._pending and self._running:
                    self._condition.wait(0.05)
                if not self._pending and not self._running:
                    return
                job_id, data = self._pending.popleft()
            self._execute(job_id, data)

    def _execute(self, job_id, data):
        try:
            result = self._handler(data)
            result = result if isinstance(result, dict) else {"result": result}
        except Exception as exc:
            result = {"status": "failed", "error": str(exc)}
        with self._condition:
            self._results[job_id] = result
            self._condition.notify_all()


def _now():
    import time
    return time.monotonic()