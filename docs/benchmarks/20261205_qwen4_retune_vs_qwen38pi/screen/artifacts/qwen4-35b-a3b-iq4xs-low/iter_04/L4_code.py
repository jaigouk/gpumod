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
        # Atomic "check-and-claim": only the thread that successfully pops
        # the job gets to process it. Others get False immediately.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)   # claim it, removing it in one step

        # Run the (potentially slow) work WITHOUT holding the lock.
        try:
            result = processor(data)
        except Exception:
            # Job was consumed but failed; don't silently lose it.
            # Re-queue it so a retry is possible.
            with self._lock:
                self._jobs[job_id] = data
            raise

        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    # --- Optional helpers, useful for testing / shutdown ---
    def pending_count(self):
        with self._lock:
            return len(self._jobs)

    def has_result(self, job_id):
        with self._lock:
            return job_id in self._results