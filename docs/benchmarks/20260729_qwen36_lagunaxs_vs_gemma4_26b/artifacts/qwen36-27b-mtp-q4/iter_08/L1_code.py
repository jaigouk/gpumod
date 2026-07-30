import queue
import threading

class JobQueue:
    def __init__(self):
        self._job_queue = queue.Queue()
        self._results = {}
        self._lock = threading.Lock()
        self._start_worker()

    def _start_worker(self):
        def worker():
            while True:
                job_id, data = self._job_queue.get()
                # Simulate processing the job
                # In a real scenario, this would execute the task defined in data
                result = data

                with self._lock:
                    self._results[job_id] = result

                self._job_queue.task_done()

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

    def add_job(self, job_id: str, data: dict) -> str:
        self._job_queue.put((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)