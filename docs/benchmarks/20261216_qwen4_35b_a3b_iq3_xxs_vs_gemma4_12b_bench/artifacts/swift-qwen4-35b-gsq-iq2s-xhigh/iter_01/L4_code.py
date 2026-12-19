import threading

# Sentinel distinguishes "job absent / already claimed" from a legitimate None payload.
_MISSING = object()


class JobQueue:
    """Thread-safe job queue.

    All mutations of ``jobs`` and ``results`` go through ``self._lock``.
    The user-supplied ``processor`` is invoked *outside* the lock, so many jobs
    can execute concurrently while each job is still processed exactly once.
    """

    def __init__(self):
        self.jobs = {}       # only mutate under self._lock
        self.results = {}    # only mutate under self._lock
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomic claim: only one thread can win the pop, so no duplicate work
        # and no KeyError on the removal.
        with self._lock:
            data = self.jobs.pop(job_id, _MISSING)
            if data is _MISSING:
                return False

        # Run user code with no lock held.
        try:
            result = processor(data)
        except BaseException:
            # Don't silently drop the job if the processor blows up.
            with self._lock:
                self.jobs[job_id] = data
            raise

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)


if __name__ == "__main__":
    q = JobQueue()
    for i in range(50):
        q.add_job(i, i)

    ok = []
    tally = threading.Lock()

    def worker():
        for i in range(50):
            if q.process_job(i, lambda d: d * 2):
                with tally:
                    ok.append(i)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sorted(ok) == list(range(50))          # each job claimed exactly once
    assert all(q.get_result(i) == i * 2 for i in range(50))
    print("OK: 50 jobs, one winner each, results consistent")