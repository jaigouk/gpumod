import threading


class JobQueue:
    """Thread-safe job queue.

    All access to shared state goes through ``self._lock``.  The user-supplied
    ``processor`` callable is *never* invoked while holding the lock, so jobs
    can run concurrently and a processor that calls back into the queue cannot
    deadlock.
    """

    def __init__(self):
        # Use an RLock instead if subclasses/processors re-enter these methods.
        self._lock = threading.Lock()
        self._jobs = {}      # job_id -> data      (queued, not yet claimed)
        self._results = {}   # job_id -> result    (completed successfully)
        self._errors = {}    # job_id -> exception (completed with failure)

    # ------------------------------------------------------------------ writes

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        """Claim and run ``job_id``.

        Returns True if this thread claimed and ran the job, False if the job
        was unknown or had already been claimed by another thread.
        """
        # --- atomic claim: exactly one thread can remove a given key ---
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # --- run the processor WITHOUT the lock ---
        try:
            result = processor(data)
        except BaseException as exc:
            with self._lock:
                self._errors[job_id] = exc
            raise

        # --- publish the result ---
        with self._lock:
            self._results[job_id] = result
        return True

    # ------------------------------------------------------------------ reads

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def get_error(self, job_id):
        """The exception raised by the processor, if the job failed."""
        with self._lock:
            return self._errors.get(job_id)

    def is_pending(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def is_done(self, job_id):
        with self._lock:
            return job_id in self._results or job_id in self._errors

    def pending_count(self):
        with self._lock:
            return len(self._jobs)


# ------------------------------------------------------------- convenience

    def drain(self, processor, max_workers=4):
        """Process every pending job using a small worker pool."""
        with self._lock:
            job_ids = list(self._jobs)

        sem = threading.Semaphore(max_workers)

        def run(jid):
            with sem:
                self.process_job(jid, processor)

        threads = [threading.Thread(target=run, args=(jid,)) for jid in job_ids]
        for t in threads:
            t.start()
        for t in threads:
            t.join()