import threading


class JobQueue:
    """A thread-safe job queue.

    All shared state is guarded by `self._lock`. The caller-supplied
    `processor` is always invoked with the lock *released*, so jobs can
    execute concurrently and a processor that calls back into the queue
    cannot deadlock.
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
        # Phase 1: atomically claim the job. Only the thread whose pop()
        # succeeds is allowed to process it, which removes the TOCTOU race,
        # the double-del KeyError, and the lost-update on results.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Phase 2: run the processor with no lock held.
        result = processor(data)

        # Phase 3: publish the result.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)