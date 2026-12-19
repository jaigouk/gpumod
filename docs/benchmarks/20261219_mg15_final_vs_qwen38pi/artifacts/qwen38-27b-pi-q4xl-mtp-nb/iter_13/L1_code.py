import threading
from collections import deque
from typing import Optional


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._process_jobs, daemon=True)
        self._stop_event = threading.Event()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if not self._thread.is_alive():
                self._start_processing()
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            return self._results.get(job_id)

    def _start_processing(self):
        self._thread = threading.Thread(target=self._process_jobs, daemon=True)
        self._stop_event.clear()
        self._thread.start()

    def _process_jobs(self):
        while not self._stop_event.is_set():
            try:
                with self._lock:
                    if not self._queue:
                        break
                    job_id, data = self._queue.popleft()

                # Simulate processing the job
                result = self._process_job(job_id, data)

                with self._lock:
                    self._results[job_id] = result

            except Exception as e:
                break

    def _process_job(self, job_id: str, data: dict) -> dict:
        # Simulate some processing and return a result
        return {
            "job_id": job_id,
            "status": "completed",
            "data": data,
            "result": f"Processed {job_id}"
        }

    def stop(self):
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join()