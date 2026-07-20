import threading
import queue

class JobQueue:
    def __init__(self):
        self._queue = queue.Queue()
        self._results = {}
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._process_jobs, daemon=True)
        self._worker.start()

    def _process_jobs(self):
        """Internal worker to process jobs in FIFO order."""
        while True:
            job_id, data = self._queue.get()
            # Simulate job processing logic
            result = {"status": "completed", "output": data}

            with self._lock:
                self._results[job_id] = result

            self._queue.task_done()

    def add_job(self, job_id: str, data: dict) -> str:
        """Adds a job to the queue and returns the job_id."""
        self._queue.put((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Returns the result of a completed job or None if not completed."""
        with self._lock:
            return self._results.get(job_id)