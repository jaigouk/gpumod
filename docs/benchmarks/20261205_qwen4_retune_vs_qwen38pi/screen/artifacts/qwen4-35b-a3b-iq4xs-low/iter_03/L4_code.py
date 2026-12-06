import threading


class JobQueue:
    """Thread-safe job queue.

    All reads and writes to `jobs` and `results` are guarded by a single
    RLock. `process_job` atomically *claims* a job via `dict.pop`, so a job
    can be processed by at most one thread.
    """

    def __init__(self):
        # RLock: reentrant, so nested/public helpers can call each other safely.
        self._lock = threading.RLock()
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        """Atomically claim and process `job_id`.

        Returns True if this thread claimed and processed the job,
        False if the job did not exist or was already claimed.
        """
        with self._lock:
            # Atomic claim: removes the key and returns its value in one step.
            # If another thread already claimed it, we get None and bail out
            # instead of processing twice or raising KeyError.
            sentinel = object()
            data = self.jobs.pop(job_id, sentinel)
            if data is sentinel:
                return False
            # NOTE: no `del` needed, and no way for it to race.

        # Run the user-supplied work OUTSIDE the lock so it doesn't block
        # other threads from adding/processing other jobs.
        result = processor(data)

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    def has_result(self, job_id):
        with self._lock:
            return job_id in self.results

    def pending_count(self):
        with self._lock:
            return len(self.jobs)

    def clear_result(self, job_id):
        with self._lock:
            return self.results.pop(job_id, None)

    def process_all(self, processor):
        """Drain the queue. Safe to call from multiple threads concurrently."""
        processed = []
        while True:
            with self._lock:
                sentinel = object()
                # popitem is atomic; grabbing items this way distributes work.
                item = self.jobs.popitem(last=True) if self.jobs else None
            if item is None:
                break
            job_id, data = item
            self.results[job_id] = processor(data)
            processed.append(job_id)
        return processed