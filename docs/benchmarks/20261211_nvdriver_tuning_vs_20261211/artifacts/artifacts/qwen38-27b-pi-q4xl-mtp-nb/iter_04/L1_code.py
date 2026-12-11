from collections import deque
import threading


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
            self._condition.notify_all()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _process_next_job(self):
        """Process the next job in the queue. Called by worker threads."""
        while True:
            with self._condition:
                if not self._queue:
                    self._condition.wait()
                    continue
                job_id, data = self._queue.popleft()

            # Simulate processing the job
            result = {"job_id": job_id, "status": "completed", "data": data}

            with self._lock:
                self._results[job_id] = result

    def start_processing(self):
        """Start a background thread to process jobs."""
        thread = threading.Thread(target=self._process_next_job, daemon=True)
        thread.start()
        return thread