import threading


class JobQueue:
    """A thread-safe job queue.

    All mutations of ``jobs`` and ``results`` are guarded by one lock, and a job
    is atomically *claimed* (removed) before its processor runs, so concurrent
    workers can never process the same job twice.
    """

    def __init__(self):
        # A single lock for both structures: it keeps every read/write
        # mutually consistent and eliminates lock-ordering deadlocks.
        # RLock, so a processor that calls back into the queue from the
        # same thread cannot self-deadlock.
        self._lock = threading.RLock()
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        # Phase 1: claim the job atomically. pop() is the check-and-remove
        # as one indivisible step, so exactly one caller can win.
        with self._lock:
            try:
                data = self.jobs.pop(job_id)
            except KeyError:
                return False

        # Phase 2: run user code with the lock RELEASED. Holding it here would
        # serialize all jobs and risk deadlock if `processor` re-enters the queue.
        try:
            result = processor(data)
        except Exception:
            # The job was already claimed; put it back so it can be retried
            # instead of being silently lost.
            with self._lock:
                self.jobs[job_id] = data
            raise

        # Phase 3: publish the result under the lock.
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    # --- Introspection helpers (all consistent snapshots) ---

    def pending(self):
        with self._lock:
            return list(self.jobs)

    def has_result(self, job_id):
        with self._lock:
            return job_id in self.results

    def clear(self):
        with self._lock:
            self.jobs.clear()
            self.results.clear()