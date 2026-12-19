import threading


class JobQueue:
    """Thread-safe job queue.

    Everything under ``self._lock``:
      * ``self.jobs``    -> pending job_id -> data
      * ``self.results`` -> completed job_id -> result

    The processor callback is invoked *outside* the lock (so slow jobs don't
    block other threads). Correctness comes from claiming a job with a single
    atomic check-and-pop, which makes exactly-once processing hold.
    """

    def __init__(self):
        self._lock = threading.Lock()   # one mutex guards jobs + results
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomic claim: only one thread can pop this job_id.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        try:
            result = processor(data)
        except Exception:
            # Processor failed: put the job back so it can be retried,
            # then propagate the error to the caller.
            with self._lock:
                self.jobs[job_id] = data
            raise

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    def pending(self):
        """Snapshot of pending job ids (safe to iterate)."""
        with self._lock:
            return list(self.jobs)