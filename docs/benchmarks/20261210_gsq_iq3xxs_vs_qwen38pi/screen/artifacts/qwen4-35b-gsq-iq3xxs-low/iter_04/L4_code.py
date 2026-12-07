import threading


class JobQueue:
    """Thread-safe single-shot job queue.

    A job is *claimed* by exactly one thread: claiming pops it from the pending
    set under the lock, so a second caller sees the job as gone and returns
    False without doing any work.
    """

    def __init__(self):
        self._jobs = {}
        self._results = {}
        # RLock: reentrant, so helpers that call other public methods are safe.
        self._lock = threading.RLock()

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # --- Claim phase: atomic check-and-remove ---
        with self._lock:
            if job_id not in self._jobs:
                return False          # already claimed, or never existed
            data = self._jobs.pop(job_id)

        # --- Work phase: no lock held, so other jobs proceed concurrently ---
        try:
            result = processor(data)
        except BaseException:
            # Don't silently drop the job on failure. setdefault() avoids
            # clobbering a fresher value if the id was resubmitted meanwhile.
            with self._lock:
                self._jobs.setdefault(job_id, data)
            raise

        # --- Publish phase ---
        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    # Convenience helpers, also lock-protected so snapshots are consistent.
    def has_job(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def pending_count(self):
        with self._lock:
            return len(self._jobs)

    def snapshot(self):
        with self._lock:
            return dict(self._jobs), dict(self._results)