import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._thread = None
        self._running = False

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._results:
                raise ValueError(f"Job ID '{job_id}' already exists")
            self._queue.append((job_id, data))
        if not self._running:
            self._start_worker()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _start_worker(self):
        self._running = True
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def _worker_loop(self):
        while True:
            with self._lock:
                if not self._queue:
                    # Wait for new job or stop signal
                    pass
                else:
                    job_id, data = self._queue.popleft()
            # Process the job (simulate processing)
            result = self._process_job(job_id, data)
            with self._lock:
                self._results[job_id] = result
            if not self._running:
                break

    def _process_job(self, job_id: str, data: dict) -> dict:
        # Simulate some processing; return a result based on input data
        return {"job_id": job_id, "status": "completed", "data": data}

    def stop(self):
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join()

    def __del__(self):
        self.stop()