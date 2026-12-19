import threading


class JobQueue:
    """Thread-safe job queue.

    Guarantees:
      * each job_id is processed at most once (claiming is atomic),
      * job removal / result publishing are always mutually exclusive,
      * the user-supplied processor runs OUTSIDE the lock, so distinct
        jobs can still be processed concurrently.
    """

    def __init__(self):
        self._jobs = {}      # job_id -> pending data
        self._results = {}   # job_id -> result
        self._errors = {}    # job_id -> exception from processor
        self._lock = threading.Lock()

    # --- producers ---------------------------------------------------

    def add_job(self, job_id, data):
        # Re-adding the same id replaces the payload (last write wins).
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    # --- workers -----------------------------------------------------

    def process_job(self, job_id, processor):
        # Critical section 1: atomically claim the job.
        # Only the thread that actually pops it will process it.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # Lock released -> safe (and desirable) to run user code here.
        # Never call the processor while holding the lock: that would
        # serialize all processing and risks deadlock on reentrancy.
        try:
            result = processor(data)
        except Exception as exc:
            with self._lock:
                self._errors[job_id] = exc
            return False

        # Critical section 2: publish result and drop the job.
        with self._lock:
            self._results[job_id] = result
            self._errors.pop(job_id, None)
        return True

    # --- readers -----------------------------------------------------

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def has_result(self, job_id):
        """Disambiguates 'no result yet' from a result that is None."""
        with self._lock:
            return job_id in self._results

    def get_error(self, job_id):
        with self._lock:
            return self._errors.get(job_id)

    def pending_count(self):
        with self._lock:
            return len(self._jobs)