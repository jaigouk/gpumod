import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._workers = []
        self._running = True

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
            self._condition.notify()
        return job_id

    def get_result(self, job_id: str):
        with self._lock:
            return self._results.get(job_id)

    def _process_job(self, job_id: str, data: dict):
        # Simulate processing by storing the data as result
        result = {"job_id": job_id, "data": data}
        with self._lock:
            self._results[job_id] = result

    def start_processing(self, num_workers: int = 1):
        for _ in range(num_workers):
            worker = threading.Thread(target=self._worker_loop)
            worker.daemon = True
            worker.start()
            self._workers.append(worker)

    def _worker_loop(self):
        while self._running:
            with self._condition:
                while not self._queue and self._running:
                    self._condition.wait()
                if not self._running:
                    break
                job_id, data = self._queue.popleft()
            self._process_job(job_id, data)

    def stop(self):
        with self._lock:
            self._running = False
            self._condition.notify_all()
        for worker in self._workers:
            worker.join()