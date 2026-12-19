import queue
import threading
import time


class JobQueue:
    """Basic in-memory FIFO job queue with a background worker."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

    def __init__(self, handler=None, auto_start=True):
        self._handler = handler if handler else self._default_handler
        self._jobs = {}
        self._lock = threading.Lock()
        self._work = queue.Queue()
        self._running = False
        self._worker = None
        if auto_start:
            self.start()

    # ------------------------------------------------------------------ API
    def add_job(self, job_id: str, data: dict) -> str:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id}")
            self._jobs[job_id] = {
                "job_id": job_id,
                "data": dict(data),
                "status": self.PENDING,
                "result": None,
                "error": None,
                "created_at": time.time(),
            }
        self._work.put(job_id)
        return job_id

    def get_result(self, job_id: str):
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] != self.COMPLETED:
                return None
            return job["result"]

    def get_status(self, job_id: str):
        with self._lock:
            job = self._jobs.get(job_id)
            return job["status"] if job else None

    def wait(self, job_id: str, timeout: float | None = None, poll: float = 0.01) -> bool:
        deadline = None if timeout is None else time.time() + timeout
        while True:
            if self.get_status(job_id) in (self.COMPLETED, self.FAILED):
                return True
            if deadline is not None and time.time() >= deadline:
                return False
            time.sleep(poll)

    def pending_count(self) -> int:
        with self._lock:
            return sum(1 for j in self._jobs.values() if j["status"] == self.PENDING)

    # ------------------------------------------------------------- worker
    def start(self):
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._running = True
            self._worker = threading.Thread(target=self._worker_loop, daemon=True)
            self._worker.start()

    def stop(self, timeout: float = 5.0):
        self._running = False
        if self._worker is not None:
            self._worker.join(timeout)
            self._worker = None

    def process_next(self, timeout: float = 0.1):
        """Run the next queued job synchronously (useful for tests)."""
        try:
            job_id = self._work.get(timeout=timeout)
        except queue.Empty:
            return None
        self._run(job_id)
        return job_id

    def _worker_loop(self):
        while self._running:
            try:
                job_id = self._work.get(timeout=0.1)
            except queue.Empty:
                continue
            self._run(job_id)

    def _run(self, job_id: str):
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job["status"] = self.PROCESSING
        try:
            result = self._handler(job_id, job["data"])
            if not isinstance(result, dict):
                result = {"result": result}
            with self._lock:
                job["result"] = result
                job["status"] = self.COMPLETED
        except Exception as exc:
            with self._lock:
                job["error"] = str(exc)
                job["status"] = self.FAILED

    @staticmethod
    def _default_handler(job_id: str, data: dict) -> dict:
        return {"job_id": job_id, "status": "ok", "data": data}

    def __len__(self) -> int:
        return self.pending_count()