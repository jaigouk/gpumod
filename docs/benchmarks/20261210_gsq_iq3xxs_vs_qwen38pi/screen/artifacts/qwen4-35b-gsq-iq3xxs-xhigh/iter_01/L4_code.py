import threading


class JobQueue:
    """Thread-safe job queue.

    A single mutex guards ``_jobs`` and ``_results``. Crucially, the lock is
    *never* held while the caller's ``processor`` runs, so one slow job cannot
    block the rest of the queue (and a processor that calls back into the
    queue cannot deadlock).
    """

    def __init__(self):
        self._jobs = {}        # job_id -> data
        self._results = {}     # job_id -> result
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # Producer
    # ------------------------------------------------------------------ #
    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    # ------------------------------------------------------------------ #
    # Consumer
    # ------------------------------------------------------------------ #
    def process_job(self, job_id, processor):
        # STEP 1: claim the job atomically. pop() inside the lock means
        # exactly one thread can ever own a given job_id -- this is what
        # removes the check-then-act race and the KeyError on `del`.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # STEP 2: run user code OUTSIDE the lock.
        try:
            result = processor(data)
        except BaseException:
            # Don't silently drop the job if the processor failed.
            with self._lock:
                self._jobs.setdefault(job_id, data)
            raise

        # STEP 3: publish the result.
        with self._lock:
            self._results[job_id] = result
        return True

    # ------------------------------------------------------------------ #
    # Readers
    # ------------------------------------------------------------------ #
    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def is_pending(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def pending_count(self):
        with self._lock:
            return len(self._jobs)