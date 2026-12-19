import threading


class JobQueue:
    """Thread-safe job queue.

    Each job is claimed by exactly one thread: the claim is an atomic
    `dict.pop`, so duplicate processing is impossible even when several
    threads call `process_job` with the same id concurrently.
    """

    def __init__(self):
        self.jobs = {}
        self.results = {}
        self._lock = threading.Lock()  # guards jobs + results

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1. Atomically claim the job. Only one thread gets the data;
        #    the rest see it already gone and bail out.
        with self._lock:
            data = self.jobs.pop(job_id, None)
            if data is None:
                return False

        # 2. Run the processor WITHOUT holding the lock, so other jobs can
        #    proceed concurrently and callers aren't blocked for long.
        try:
            result = processor(data)
        except Exception:
            # Restore the job so it can be retried; don't record a result.
            with self._lock:
                self.jobs[job_id] = data
            raise

        # 3. Publish the result under the lock.
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    def pending_count(self):
        with self._lock:
            return len(self.jobs)

    def __len__(self):
        with self._lock:
            return len(self.jobs) + len(self.results)