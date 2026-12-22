from collections import deque
import threading

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._next_job_id = 0

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._next_job_id += 1
            job = {
                'job_id': job_id,
                'data': data,
                'result': None,
                'completed': False
            }
            self._queue.append(job)
        return job_id

    def process_next(self) -> dict | None:
        with self._lock:
            if not self._queue:
                return None
            job = self._queue.popleft()

        result = {
            'job_id': job['job_id'],
            'data': job['data'],
            'status': 'completed'
        }

        with self._lock:
            self._results[job['job_id']] = result
            job['result'] = result
            job['completed'] = True

        return result

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)