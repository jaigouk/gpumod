import threading


class JobQueue:
    """Thread-safe single-pass job queue.

    A job can be claimed by exactly one thread; claiming is atomic.
    """

    def __init__(self):
        # Guard both dicts. Use RLock so public methods can compose safely.
        self._lock = threading.RLock()
        self._jobs = {}
        self._results = {}

    # --- Producer API -------------------------------------------------

    def add_job(self, job_id, data):
        """Enqueue a job. Re-adding an id overwrites pending data."""
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    # --- Worker API ---------------------------------------------------

    def process_job(self, job_id, processor):
        """Claim and process `job_id`. Returns True if this thread got the job.

        Returns False if the job is absent or was already claimed/processed
        by another thread.
        """
        with self._lock:
            # Atomic check-and-claim: pop removes the job so no other
            # thread can claim it. Equivalent to the old check+del, but
            # not interleavable.
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # Run user code OUTSIDE the lock so slow/long jobs don't block
        # add_job/get_result or other workers.
        try:
            result = processor(data)
        except BaseException:
            # Put the job back so it isn't silently lost, then propagate.
            with self._lock:
                self._jobs[job_id] = data
            raise

        with self._lock:
            self._results[job_id] = result
        return True

    def process_all(self, processor):
        """Drain every pending job. Safe to call from multiple threads."""
        processed = 0
        while True:
            with self._lock:
                job_id, data = self._jobs.popitem() if self._jobs else (None, None)
            if job_id is None:
                break
            try:
                result = processor(data)
            except BaseException:
                with self._lock:
                    self._jobs[job_id] = data
                raise
            with self._lock:
                self._results[job_id] = result
            processed += 1
        return processed

    # --- Consumer API -------------------------------------------------

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def has_result(self, job_id):
        with self._lock:
            return job_id in self._results

    def pending_count(self):
        with self._lock:
            return len(self._jobs)


# --- Demo: the old code processed jobs twice; this one doesn't ---------

if __name__ == "__main__":
    q = JobQueue()
    q.add_job("a", 21)

    calls = []
    lock = threading.Lock()

    def double(x):
        with lock:
            calls.append(x)
        return x * 2

    threads = [threading.Thread(target=q.process_job, args=("a", double))
               for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    print("processor invocations:", len(calls))  # 1
    print("result:", q.get_result("a"))          # 42
    print("pending:", q.pending_count())         # 0