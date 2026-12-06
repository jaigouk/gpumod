import threading


class JobQueue:
    """Thread-safe job queue.

    All access to the internal state is serialized by ``self._lock``.
    A job is *claimed* (atomically removed from the queue) before its
    processor runs, so exactly one thread can ever process a given job,
    and the long-running ``processor`` call never blocks other threads.
    """

    def __init__(self):
        # RLock (re-entrant) so a processor may safely call back into the
        # queue from the same thread without deadlocking.
        self._lock = threading.RLock()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1) Atomically CLAIM the job. Only the thread that successfully
        #    removes it from the dict gets to run it. This kills both the
        #    check-then-act race (no double processing) and the `del`
        #    KeyError race.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # 2) Run the processor OUTSIDE the lock so other threads can keep
        #    adding and processing jobs while this one is working.
        try:
            result = processor(data)
        except Exception:
            # Processor failed: return the job to the queue instead of
            # silently losing it, then let the caller see the failure.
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

    # --- convenience helpers (also thread-safe) -------------------------

    def pending_count(self):
        with self._lock:
            return len(self._jobs)

    def process_pending(self, processor, limit=None):
        """Drain up to `limit` queued jobs. Safe to call from many threads."""
        with self._lock:
            job_ids = list(self._jobs)[:limit]
        return sum(1 for jid in job_ids if self.process_job(jid, processor))


# Quick stress test: 200 jobs, 16 threads, each job must run exactly once.
if __name__ == "__main__":
    q = JobQueue()
    calls = []
    calls_lock = threading.Lock()

    def processor(data):
        with calls_lock:
            calls.append(data)
        return data * 2

    for i in range(200):
        q.add_job(i, i)

    def worker():
        while True:
            with q._lock:
                nxt = next(iter(q._jobs), None)
            if nxt is None:
                break
            q.process_job(nxt, processor)

    threads = [threading.Thread(target=worker) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sorted(calls) == list(range(200)), "a job was lost or processed twice"
    assert all(q.get_result(i) == i * 2 for i in range(200))
    assert q.pending_count() == 0
    print("OK: no lost jobs, no duplicate processing")