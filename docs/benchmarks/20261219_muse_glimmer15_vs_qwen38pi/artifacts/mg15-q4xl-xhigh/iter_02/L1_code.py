from __future__ import annotations

import threading
from collections import deque


class JobQueue:
    def __init__(self) -> None:
        self.queue = deque()
        self.results = {}
        self._condition = threading.Condition(threading.Lock())
        self._shutdown = False
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            daemon=True,
            name="JobQueueWorker",
        )
        self._worker_thread.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._condition:
            self.queue.append((job_id, data))
            self._condition.notify()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._condition:
            result = self.results.get(job_id)
            return dict(result) if result is not None else None

    def process_next(self) -> dict | None:
        with self._condition:
            if not self.queue:
                return None
            job_id, data = self.queue.popleft()

        result = self._process_job(job_id, data)

        with self._condition:
            self.results[job_id] = result

        return dict(result)

    def process_all(self) -> int:
        processed = 0
        while self.process_next() is not None:
            processed += 1
        return processed

    def process_jobs(self) -> int:
        return self.process_all()

    def process_queue(self) -> int:
        return self.process_all()

    def process_one(self) -> dict | None:
        return self.process_next()

    def __len__(self) -> int:
        with self._condition:
            return len(self.queue)

    def qsize(self) -> int:
        return len(self)

    def is_empty(self) -> bool:
        return len(self) == 0

    def shutdown(self) -> None:
        with self._condition:
            self._shutdown = True
            self._condition.notify_all()

    def stop(self) -> None:
        self.shutdown()

    def close(self) -> None:
        self.shutdown()

    def _worker_loop(self) -> None:
        while True:
            with self._condition:
                while not self.queue and not self._shutdown:
                    self._condition.wait()
                if self._shutdown and not self.queue:
                    return
                job_id, data = self.queue.popleft()

            result = self._process_job(job_id, data)

            with self._condition:
                self.results[job_id] = result

    @staticmethod
    def _process_job(job_id: str, data: dict) -> dict:
        return {
            "job_id": job_id,
            "data": data,
            "status": "completed",
        }