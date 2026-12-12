import threading

_MISSING = object()


class JobQueue:
    """A thread-safe job queue.

    All access to internal state is guarded by a single mutex. The lock is
    held only for short state mutations -- the user-supplied ``processor``
    callback is never invoked while the lock is held, so jobs are processed
    concurrently while the queue state stays consistent.
    """

    def __init__(self):
        self.jobs = {}
        self.results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically *claim* the job. `pop` under the lock means exactly one
        # thread can ever win a given job_id, so the processor runs at most
        # once per job and no one can hit a missing key on removal.
        with self._lock:
            data = self.jobs.pop(job_id, _MISSING)
            if data is _MISSING:
                return False

        try:
            result = processor(data)   # no lock held here
        except BaseException:
            # Don't silently lose the job if processing fails; restore it so
            # it can be retried (matches the original behavior).
            with self._lock:
                self.jobs[job_id] = data
            raise

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)