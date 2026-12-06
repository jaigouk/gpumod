import threading


class JobQueue:
    """Thread-safe job queue.

    All state is guarded by a single re-entrant lock. A job is processed
    by at most one thread: claiming it is an atomic pop.
    """

    def __init__(self, requeue_on_error: bool = False):
        self._lock = threading.RLock()   # RLock: safe if processor() re-enters the queue
        self._jobs = {}                  # job_id -> data (pending)
        self._results = {}               # job_id -> result (completed)
        self._requeue_on_error = requeue_on_error

    # ---- producers -------------------------------------------------------

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    # ---- consumers -------------------------------------------------------

    def process_job(self, job_id, processor):
        # 1) Atomic claim: exactly one thread gets the job out of the queue.
        #    This collapses the check, the read, and the delete into one
        #    indivisible step, killing both the TOCTOU and duplicate-work races.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # 2) Run the user callback OUTSIDE the lock. Processors can be slow,
        #    can block, and may call back into this queue (deadlock-safe via RLock).
        try:
            result = processor(data)
        except Exception:
            if self._requeue_on_error:
                with self._lock:
                    self._jobs.setdefault(job_id, data)
            raise

        # 3) Publish the result under the lock.
        with self._lock:
            self._results[job_id] = result
        return True

    # ---- readers ---------------------------------------------------------

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def is_pending(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def pending_jobs(self):
        # Return a snapshot, never the live dict — otherwise callers iterate
        # over a dict another thread is mutating.
        with self._lock:
            return list(self._jobs)

    def results_snapshot(self):
        with self._lock:
            return dict(self._results)


class InMemoryJobQueue(JobQueue):
    """Backwards-compatible view of the old attributes (locked accessors)."""

    @property
    def jobs(self):
        return _LockedView(self, self._jobs)

    @property
    def results(self):
        return _LockedView(self, self._results)


class _LockedView:
    """Read-only, lock-protected mapping view for legacy callers."""

    def __init__(self, queue, target):
        self._queue, self._target = queue, target

    def __getitem__(self, k):
        with self._queue._lock:
            return self._target[k]

    def get(self, k, default=None):
        with self._queue._lock:
            return self._target.get(k, default)

    def __contains__(self, k):
        with self._queue._lock:
            return k in self._target

    def __iter__(self):
        with self._queue._lock:
            return iter(list(self._target))

    def __len__(self):
        with self._queue._lock:
            return len(self._target)