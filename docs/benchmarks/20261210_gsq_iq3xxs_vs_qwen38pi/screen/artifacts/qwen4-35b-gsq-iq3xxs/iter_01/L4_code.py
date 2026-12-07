import threading

_MISSING = object()  # sentinel: avoids a second dict lookup and keeps claim atomic


class JobQueue:
    """Thread-safe job queue.

    Guarantees:
      * Each job is claimed and processed by exactly one thread.
      * No thread ever observes a torn/inconsistent view of `jobs`/`results`.
      * A processor that raises leaves the job queued for retry.
    """

    def __init__(self):
        self._jobs = {}
        self._results = {}
        # A single lock suffices: critical sections are tiny and never nest.
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        """Claim and process a job. Returns False if no such job is pending."""
        # 1) Atomic claim. `pop` makes "check + remove" a single step, so two
        #    threads can never win the same job.
        with self._lock:
            data = self._jobs.pop(job_id, _MISSING)
            if data is _MISSING:
                return False

        # 2) Run user code *without* holding the lock: it may be slow, and it
        #    may re-enter the queue without deadlocking.
        try:
            result = processor(data)
        except Exception:
            # Return the job so it can be retried, then propagate.
            with self._lock:
                self._jobs[job_id] = data
            raise

        # 3) Publish the result under the lock.
        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    # ------------------------------------------------------------------ #
    # Convenience / observability (all synchronized)
    # ------------------------------------------------------------------ #

    def pending_count(self):
        with self._lock:
            return len(self._jobs)

    def snapshot(self):
        with self._lock:
            return dict(self._jobs), dict(self._results)


if __name__ == "__main__":
    q = JobQueue()
    q.add_job("job-1", 21)

    results, winners = [], []

    def worker():
        won = q.process_job("job-1", lambda d: d * 2)
        if won:
            winners.append(threading.current_thread().name)

    threads = [threading.Thread(target=worker) for _ in range(64)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(winners) == 1, f"job processed {len(winners)} times"
    assert q.get_result("job-1") == 42
    print("OK:", winners[0], "->", q.get_result("job-1"))