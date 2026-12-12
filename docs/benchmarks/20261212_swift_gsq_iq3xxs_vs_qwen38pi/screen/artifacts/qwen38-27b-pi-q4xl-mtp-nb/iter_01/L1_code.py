import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._results:
                raise ValueError(f"Job ID '{job_id}' already exists")
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _process_jobs(self):
        while True:
            with self._lock:
                if not self._queue:
                    break
                job_id, data = self._queue.popleft()

            # Process the job (simulate processing)
            result = {"status": "completed", "data": data}

            with self._lock:
                self._results[job_id] = result

    def start_processing(self):
        """Start a background thread to process jobs."""
        thread = threading.Thread(target=self._process_jobs, daemon=True)
        thread.start()
        return thread

    def wait_for_completion(self, timeout: float | None = None) -> bool:
        """Wait until all current jobs are processed. Returns True if completed, False on timeout."""
        import time
        start = time.time()
        while True:
            with self._lock:
                if not self._queue:
                    return True
            if timeout is not None:
                elapsed = time.time() - start
                if elapsed >= timeout:
                    return False
            time.sleep(0.01)

    def __len__(self):
        with self._lock:
            return len(self._queue)

    @property
    def pending_jobs(self) -> int:
        with self._lock:
            return len(self._queue)

    @property
    def completed_jobs(self) -> int:
        with self._lock:
            return len(self._results)