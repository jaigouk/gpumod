import threading


class JobQueue:
    """Thread-safe job queue.

    Guarantees:
      * each job is claimed (and therefore processed) by at most one thread
      * all reads/writes of `jobs` and `results` are mutually exclusive
      * user-supplied `processor` code runs outside the lock, so a slow
        processor never blocks other threads
    """

    _MISSING = object()  # private sentinel: can never collide with real data

    def __init__(self):
        self.jobs = {}
        self.results = {}
        # One lock guards both dicts. RLock so locked helpers can call
        # other locked helpers without deadlocking.
        self._lock = threading.RLock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1) Atomically claim the job. Only one thread gets a non-sentinel.
        with self._lock:
            data = self.jobs.pop(job_id, self._MISSING)
            if data is self._MISSING:
                return False

        # 2) Run user code outside the lock (see note below).
        try:
            result = processor(data)
        except BaseException:
            # A failing processor must not silently destroy the job.
            with self._lock:
                self.jobs[job_id] = data
            raise

        # 3) Publish the result under the lock.
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    def pending(self):
        with self._lock:
            return list(self.jobs)