import threading


class JobQueue:
    """Thread-safe job queue.

    All shared state (``jobs``, ``results``) is guarded by ``self._lock``.
    A job is *claimed* atomically with ``dict.pop()``, which guarantees that
    exactly one thread can ever process a given ``job_id``.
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
        # Atomic claim: read + remove in a single locked operation.
        # Only one thread gets the data; every other racer sees KeyError -> False.
        with self._lock:
            try:
                data = self.jobs.pop(job_id)
            except KeyError:
                return False

        # Process outside the lock so long-running work doesn't block add_job /
        # get_result. This is safe: ownership of `job_id` was already transferred.
        result = processor(data)

        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)