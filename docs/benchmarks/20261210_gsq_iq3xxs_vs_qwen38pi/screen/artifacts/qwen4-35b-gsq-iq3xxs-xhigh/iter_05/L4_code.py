import threading


class JobQueue:
    """Thread-safe job queue.

    Invariants guarded by ``_lock``:
      * ``self.jobs``    -> jobs currently pending (not yet claimed)
      * ``self.results`` -> results of jobs that completed successfully

    A job_id is owned by exactly one thread at a time: whoever pops it
    from ``jobs`` first owns it, and every other caller gets ``False``.
    """

    def __init__(self):
        # RLock so public methods can safely call other public methods
        # while already holding the lock.
        self._lock = threading.RLock()
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # --- Phase 1: atomically claim the job ---------------------------
        # pop() merges the check, the read and the delete into one
        # atomic step, so two threads can never both claim the same job.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # --- Phase 2: run user code WITHOUT the lock ---------------------
        # Locking here would serialize all processing and let a slow or
        # blocking processor stall every other worker.
        try:
            result = processor(data)
        except BaseException:
            # Don't silently lose the job: return it to the queue so it can
            # be retried. setdefault() avoids clobbering a newer submission
            # of the same id that arrived while we were running.
            with self._lock:
                self.jobs.setdefault(job_id, data)
            raise

        # --- Phase 3: publish the result ---------------------------------
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    def is_pending(self, job_id):
        with self._lock:
            return job_id in self.jobs


# ----------------------------------------------------------------------
# Verification
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # 1) Only one of many concurrent threads may process a given job.
    q = JobQueue()
    q.add_job("j1", 21)
    outcomes = []
    barrier = threading.Barrier(8)  # maximize contention

    def racer():
        barrier.wait()
        outcomes.append(q.process_job("j1", lambda d: d * 2))

    ts = [threading.Thread(target=racer) for _ in range(8)]
    for t in ts: t.start()
    for t in ts: t.join()

    assert outcomes.count(True) == 1, outcomes      # exactly one winner
    assert outcomes.count(False) == 7
    assert q.get_result("j1") == 42
    assert q.is_pending("j1") is False
    print("claim race fixed:", outcomes)

    # 2) Stress test: many jobs, many workers, no duplicates or losses.
    q2 = JobQueue()
    N, W = 500, 16
    for i in range(N):
        q2.add_job(i, i)
    processed = []
    guard = threading.Lock()

    def drain():
        while True:
            with q2._lock:
                nxt = next(iter(q2.jobs), None)
            if nxt is None:
                return
            if q2.process_job(nxt, lambda d: d * 10):
                with guard:
                    processed.append(nxt)

    ts = [threading.Thread(target=drain) for _ in range(W)]
    for t in ts: t.start()
    for t in ts: t.join()

    assert sorted(processed) == list(range(N))      # each job exactly once
    assert len(q2.results) == N
    assert q2.get_result(499) == 4990
    print("stress test OK: %d jobs, each processed exactly once" % len(processed))