import threading


class JobQueue:
    """A thread-safe job queue.

    All mutable state (``_jobs``, ``_results``, ``_in_flight``) is guarded by
    ``_lock``.  A job is *claimed* atomically before being processed, so it can
    never be executed twice, and the (potentially slow) processor is invoked
    without holding the lock.
    """

    def __init__(self):
        self._lock = threading.RLock()   # RLock: safe for re-entrant use
        self._jobs = {}                 # job_id -> pending data
        self._results = {}              # job_id -> result
        self._in_flight = set()         # job_ids currently being processed

    # ------------------------------------------------------------------ API

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
            self._in_flight.discard(job_id)   # re-adding clears a stale claim
            return job_id

    def process_job(self, job_id, processor):
        """Process `job_id` if it is pending and unclaimed.

        Returns True if this call processed the job, False if the job was
        unknown, already completed, or already claimed by another thread.
        """
        # 1. Atomically claim the job: check + read + remove happen as one step,
        #    so exactly one thread can win.
        with self._lock:
            if job_id not in self._jobs or job_id in self._in_flight:
                return False
            data = self._jobs.pop(job_id)
            self._in_flight.add(job_id)

        # 2. Run user code *without* the lock (no other thread is blocked).
        try:
            result = processor(data)
        except BaseException:
            # 3. Release the claim and make the job retryable.
            with self._lock:
                self._in_flight.discard(job_id)
                self._jobs[job_id] = data
            raise

        # 4. Publish the result and drop the claim atomically, so a reader can
        #    never see "job gone" without "result present".
        with self._lock:
            self._results[job_id] = result
            self._in_flight.discard(job_id)
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    # -- convenience helpers (all return snapshots / copies) -----------

    def has_job(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def pending_job_ids(self):
        with self._lock:
            return list(self._jobs)

    def all_results(self):
        with self._lock:
            return dict(self._results)


# Kept for backwards compatibility with the original attribute names.
@property
def _jobs_alias(self):
    with self._lock:
        return dict(self._jobs)