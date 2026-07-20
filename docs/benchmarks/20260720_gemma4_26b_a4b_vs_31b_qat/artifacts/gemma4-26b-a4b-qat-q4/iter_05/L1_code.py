import threading
from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._jobs = {}
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._worker_thread = threading.Thread(target=self._process_loop, daemon=True)
        self._worker_thread.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._condition:
            self._jobs[job_id] = data
            self._queue.append(job_id)
            self._condition.notify()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _process_loop(self):
        while True:
            with self._condition:
                while not self._queue:
                    self._condition.wait()
                job_id = self._queue.popleft()

            # Retrieve the job data
            with self._lock:
                data = self._jobs.pop(job_id, None)

            # Simulate job processing logic
            if data is not None:
                # For demonstration, we return a dict containing the original data
                result = {"status": "completed", "data": data}

                with self._lock:
                    self._results[job_id] = result