import threading


class JobQueue:
    """Thread-safe job queue.

    Invariants:
      * Every job_id has at most one claimer: the thread whose pop succeeded.
      * _jobs / _results are only mutated while holding _lock.
      * The user-supplied processor is never invoked under the lock, so slow
        processors don't block producers/readers, and processors may safely
        call back into this queue.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._jobs = {}     # job_id -> pending data
        self._results = {}  # job_id -> processed result

    # ---------------- producers ----------------
    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    # ---------------- consumers ----------------
    def process_job(self, job_id, processor):
        # Atomic claim: only one thread ever gets True for a given job_id.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # Outside the lock: processor may be slow, may call queue methods.
        # If it raises, the job was already consumed and the exception
        # propagates to the caller (no duplicate processing on retry).
        result = processor(data)

        with self._lock:
            self._results[job_id] = result
        return True

    # ---------------- readers ----------------
    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def has_result(self, job_id):
        with self._lock:
            return job_id in self._results

    def snapshot(self):
        """Consistent copy of all results taken under the lock."""
        with self._lock:
            return dict(self._results)

    def pending_count(self):
        with self._lock:
            return len(self._jobs)