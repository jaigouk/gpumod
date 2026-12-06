import threading


class JobQueue:
    """A thread-safe job queue.

    All public methods may be called concurrently from multiple threads.
    A single lock guards both internal dicts, so they can never be observed
    in an inconsistent state relative to each other.
    """

    def __init__(self):
        # RLock rather than Lock so internal helpers can safely compose
        # without risking self-deadlock. Swap for Lock if you want stricter
        # re-entrancy guarantees.
        self._lock = threading.RLock()
        self._jobs = {}      # job_id -> pending data
        self._results = {}   # job_id -> completed result

    def add_job(self, job_id, data):
        """Enqueue a job. Returns the job_id."""
        with self._lock:
            self._jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        """Claim and run a job.

        Returns True if this call claimed and processed the job,
        False if the job was unknown or already claimed by another thread.
        """
        # --- Critical section 1: atomically claim the job ---
        # pop() is the claim. Only one thread can ever successfully remove a
        # given job_id, which guarantees exactly-once processing and makes the
        # membership check and the read a single indivisible operation.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # --- Processor runs OUTSIDE the lock ---
        # This is the important part: long-running work does not block other
        # threads from adding or processing jobs.
        result = processor(data)

        # --- Critical section 2: publish the result ---
        with self._lock:
            self._results[job_id] = result

        return True

    def get_result(self, job_id):
        """Return the result for a completed job, or None if not available."""
        with self._lock:
            return self._results.get(job_id)

    # --- Convenience helpers (also thread-safe) ---

    def pending_count(self):
        with self._lock:
            return len(self._jobs)

    def has_pending(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def clear(self):
        with self._lock:
            self._jobs.clear()
            self._results.clear()