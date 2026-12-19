import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Single lock protecting both dictionaries.
        # A plain Lock is sufficient; no re-entrant calls are made while held.
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job: check existence and remove it
        # while holding the lock. This prevents two threads from
        # processing the same job, and prevents a KeyError on `del`.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock so other threads are not blocked
        # during potentially long-running work, and so `processor`
        # cannot deadlock by calling back into the queue.
        try:
            result = processor(data)
        except Exception:
            # On failure, restore the job so it can be retried,
            # then propagate the error.
            with self._lock:
                # Only restore if it hasn't been re-added meanwhile
                self.jobs.setdefault(job_id, data)
            raise

        # Write the result atomically.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)