import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1) Atomically claim the job: check + remove under the lock.
        #    This guarantees only one thread processes a given job.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # 2) Run the processor WITHOUT holding the lock.
        #    Holding it here would serialize all processing and could
        #    deadlock if the processor calls back into the queue.
        try:
            result = processor(data)
        except Exception:
            # Processor failed: re-queue the job so it can be retried.
            with self._lock:
                self.jobs[job_id] = data
            raise

        # 3) Atomically store the result.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)