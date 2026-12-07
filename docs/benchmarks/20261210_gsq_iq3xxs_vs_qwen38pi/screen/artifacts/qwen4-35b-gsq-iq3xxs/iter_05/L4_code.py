"""A thread-safe job queue.

The invariant: a job is *claimed* exactly once.  The membership test and the
removal happen in a single critical section, so exactly one thread can ever
win a given job_id.  The (potentially slow) processor runs outside the lock.
"""

import threading


class JobQueue:
    def __init__(self) -> None:
        self.jobs = {}        # queued jobs:  job_id -> data
        self.results = {}     # finished jobs: job_id -> result
        # RLock (re-entrant) so a public method may safely call another one
        # that acquires the same lock without deadlocking.
        self._lock = threading.RLock()
        self._in_flight = set()  # job_ids currently being processed

    # ------------------------------------------------------------------
    # Producer side
    # ------------------------------------------------------------------
    def add_job(self, job_id, data):
        """Queue a job. Thread-safe."""
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    # ------------------------------------------------------------------
    # Worker side
    # ------------------------------------------------------------------
    def process_job(self, job_id, processor):
        """Claim and process `job_id`.

        Returns True if this thread claimed and completed the job,
        False if the job was not in the queue (or was already claimed).
        """
        # ---- CRITICAL SECTION 1: atomically claim the job -------------
        with self._lock:
            if job_id not in self.jobs:
                return False                      # missing, or already claimed
            data = self.jobs.pop(job_id)          # check + remove, atomically
            self._in_flight.add(job_id)

        # ---- Outside the lock: never hold the lock during user code ----
        try:
            result = processor(data)
        except BaseException:
            # Preserve the original semantics: a job whose processor raised
            # stays in the queue so it can be retried by another thread.
            with self._lock:
                self._in_flight.discard(job_id)
                self.jobs.setdefault(job_id, data)   # don't clobber a newer add
            raise

        # ---- CRITICAL SECTION 2: publish the result --------------------
        with self._lock:
            self._in_flight.discard(job_id)
            self.results[job_id] = result
        return True

    # ------------------------------------------------------------------
    # Reader side
    # ------------------------------------------------------------------
    def get_result(self, job_id):
        """Return the result for `job_id`, or None. Thread-safe."""
        with self._lock:
            return self.results.get(job_id)

    def get_job(self, job_id):
        with self._lock:
            return self.jobs.get(job_id)

    def is_processing(self, job_id):
        with self._lock:
            return job_id in self._in_flight

    def pending_count(self):
        with self._lock:
            return len(self.jobs)