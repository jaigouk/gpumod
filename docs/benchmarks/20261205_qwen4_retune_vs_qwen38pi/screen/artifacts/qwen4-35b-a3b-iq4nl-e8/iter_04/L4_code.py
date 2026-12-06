import threading


class JobQueue:
    """Thread-safe job queue.

    All mutable state is guarded by ``self._lock``.  The lock is never held
    while user code runs, so a ``processor`` callback may safely call back
    into the queue without deadlocking.
    """

    def __init__(self):
        # RLock rather than Lock: tolerates re-entrant calls from processor
        # callbacks that touch the queue from the same thread.
        self._lock = threading.RLock()
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        # --- 1. Atomically claim the job --------------------------------
        # The membership check and the removal are one critical section, so
        # exactly one thread can ever win a given job_id.  This is the fix
        # for the race: previously the check, the slow work, and the delete
        # were three separate unlocked steps.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)   # pop == "I have claimed this"

        # --- 2. Run the slow work OUTSIDE the lock -----------------------
        # Holding the lock here would serialize every processor behind it,
        # and would deadlock any processor that touches the queue.
        try:
            result = processor(data)
        except Exception:
            # Don't silently drop the job when the processor fails; return it
            # to the queue so it can be retried.  Swap this for a
            # self.failed[job_id] = exc entry if you'd rather not retry.
            with self._lock:
                self.jobs[job_id] = data
            raise

        # --- 3. Publish the result under the lock -------------------------
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)