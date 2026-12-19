import threading


class JobQueue:
    """Thread-safe job queue.

    Invariants:
      * Every access to self.jobs / self.results happens while holding self._lock.
      * The user-supplied processor is NEVER called while the lock is held, so
        processing stays concurrent and re-entrant calls into the queue are safe.
      * A job is claimed (removed) under the lock, so exactly one thread
        can process any given job_id.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # --- 1. CLAIM: atomic check-and-remove ---------------------------
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)   # pop() = test + read + delete in one step

        # --- 2. PROCESS: outside the lock --------------------------------
        try:
            result = processor(data)
        except Exception:
            # Don't silently drop the job if the processor blows up.
            with self._lock:
                self.jobs[job_id] = data
            raise

        # --- 3. PUBLISH: back under the lock -----------------------------
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)