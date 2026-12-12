import threading

_MISSING = object()  # sentinel, distinct from a legitimate None result/data


class JobQueue:
    """Thread-safe job queue.

    Concurrency model
    -----------------
    One lock (`_lock`) guards both `self.jobs` (pending) and `self.results`
    (completed). The lock is held *only* for bookkeeping and is NEVER held
    across a user-supplied `processor` call, because:
      1. a processor may call back into this queue (add_job/get_result/cancel),
         which would deadlock if the lock were held during the call;
      2. holding it would serialize all processing, defeating multithreading.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._jobs = {}     # pending:  job_id -> data
        self._results = {}  # done:     job_id -> result

    # ---- producer side ----

    def add_job(self, job_id, data):
        """Enqueue `data` under `job_id`; replaces any pending job with that id."""
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def cancel(self, job_id):
        """Drop a pending job.

        Returns True if it was still pending, False if it was already claimed
        (in-flight jobs can no longer be cancelled through this queue).
        """
        with self._lock:
            return self._jobs.pop(job_id, _MISSING) is not _MISSING

    # ---- worker side ----

    def process_job(self, job_id, processor):
        """Run `processor` on the data for `job_id`. Returns True on success.

        Returns False if no pending job with that id exists. Exactly one caller
        wins the claim, so the processor runs at most once per job_id.
        """
        # Phase 1 (locked): atomically claim. `pop` both tests and removes,
        # so there is no window between the check and the mutation.
        with self._lock:
            data = self._jobs.pop(job_id, _MISSING)
            if data is _MISSING:
                return False

        # Phase 2 (unlocked): user code, no lock held.
        try:
            result = processor(data)
        except Exception:
            # Don't silently lose the job on failure; requeue for retry
            # (setdefault keeps newer data if the producer re-added it).
            with self._lock:
                self._jobs.setdefault(job_id, data)
            raise

        # Phase 3 (locked): publish atomically.
        with self._lock:
            self._results[job_id] = result
        return True

    # ---- consumer side ----

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def has_result(self, job_id):
        """Disambiguates 'no result yet' from 'result is None'."""
        with self._lock:
            return job_id in self._results


# ---- sanity check: 50 threads racing for one job ----
if __name__ == "__main__":
    q = JobQueue()
    q.add_job("a", 21)
    calls = []
    call_lock = threading.Lock()

    def processor(data):
        with call_lock:
            calls.append(data)
        return data * 2

    threads = [threading.Thread(target=q.process_job, args=("a", processor))
               for _ in range(50)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert q.get_result("a") == 42
    assert len(calls) == 1                      # exactly-once, no KeyError
    print(q.get_result("a"), len(calls))