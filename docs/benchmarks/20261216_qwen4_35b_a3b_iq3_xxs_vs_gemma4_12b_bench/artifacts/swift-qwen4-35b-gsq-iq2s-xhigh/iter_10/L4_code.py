import threading


class JobQueue:
    def __init__(self):
        self._lock = threading.Lock()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomic claim: only one thread can pop this job.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # Processor runs unlocked -> exactly-once execution, no lock held
        # during user code, no deadlock on re-entrant calls.
        try:
            result = processor(data)
        except Exception:
            # Don't silently drop the job on failure; restore it for retry.
            with self._lock:
                self._jobs[job_id] = data
            raise

        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def pending_count(self):
        with self._lock:
            return len(self._jobs)