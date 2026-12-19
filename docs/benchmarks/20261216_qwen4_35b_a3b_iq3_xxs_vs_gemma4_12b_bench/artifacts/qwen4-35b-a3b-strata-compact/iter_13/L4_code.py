"""
Thread-safe job queue.

Concurrency model
-----------------
A single `threading.Lock` (``self._lock``) guards *both* ``self.jobs`` and
``self.results``.  Every read and write of either dictionary happens inside a
critical section, so this is correct under the GIL and under free-threaded
CPython (3.13+, built with ``--disable-gil``).

Two rules keep the lock from becoming a bottleneck:

1.  *Claim, don't peek.*  ``process_job`` removes the job from ``self.jobs``
    inside the critical section.  The check-and-remove is therefore a single
    atomic step, so exactly one worker can ever own a given ``job_id``.
    This eliminates the time-of-check/time-of-use window entirely.

2.  *Run outside the lock.*  ``processor(data)`` is user code and may block
    for an arbitrarily long time, so it runs with the lock released and N
    threads process N jobs concurrently.

Critical sections are short, never call out to user code, and never re-enter,
so a plain ``Lock`` is sufficient; an ``RLock`` is not needed.
"""

import threading

# Unique sentinel.  No value a caller can put in `jobs` can ever equal this,
# so `pop(job_id, _MISSING)` unambiguously distinguishes "absent" from
# "present but holding None".
_MISSING = object()


class JobQueue:
    """A small, thread-safe job queue.

    Every public method is safe to call from any number of threads
    concurrently.
    """

    def __init__(self):
        self._lock = threading.Lock()   # guards jobs AND results
        self.jobs = {}
        self.results = {}

    # ------------------------------------------------------------------ writers

    def add_job(self, job_id, data):
        """Enqueue ``data`` under ``job_id``, replacing any pending job.

        Returns ``job_id`` for convenience.
        """
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        """Claim ``job_id`` and run ``processor`` on its payload.

        Returns
        -------
        True   if *this* call was the one that claimed the job.
        False  if no job was pending: it was never added, it has already been
               claimed or processed, or another thread won the race.

        Raises
        ------
        Whatever ``processor`` raises.  The payload is put back on the queue
        first, so a job that crashes is never silently lost -- a caller (or a
        retry) can attempt it again.
        """
        # ---- critical section #1: atomically claim the job ---------------
        # pop() with a sentinel does the "does it exist?" test and the
        # removal in ONE atomic operation.  There is no window in which
        # another thread can observe the job as pending, which is precisely
        # the race the original code had.
        with self._lock:
            data = self.jobs.pop(job_id, _MISSING)

        if data is _MISSING:
            return False                      # somebody else owns it

        # ---- NO lock held here: this is the slow, parallel part ----------
        try:
            result = processor(data)
        except BaseException:
            # Roll the claim back so the job can be retried.
            # setdefault() rather than []: if someone re-submitted this id
            # with different data while we were running, don't clobber it.
            with self._lock:
                self.jobs.setdefault(job_id, data)
            raise

        # ---- critical section #2: publish the result ---------------------
        with self._lock:
            self.results[job_id] = result

        return True

    def process_job_exclusive(self, job_id, processor):
        """Same contract as ``process_job``, but the processor itself runs
        under the lock, so at most one job is ever being processed.

        Use this only when ``processor`` is *not* thread-safe.  Be aware this
        serialises all job processing -- it is a correctness/performance
        trade-off, not a free win.
        """
        with self._lock:
            data = self.jobs.pop(job_id, _MISSING)
            if data is _MISSING:
                return False
            try:
                result = processor(data)
            except BaseException:
                self.jobs.setdefault(job_id, data)
                raise
            self.results[job_id] = result
            return True

    # ------------------------------------------------------------------ readers

    def get_result(self, job_id):
        """Return the stored result for ``job_id``, or ``None`` if absent.

        Locking a read of a plain dict is not defensive superstition: it
        guarantees you never observe a half-updated view, and it is required
        for correctness on free-threaded builds.
        """
        with self._lock:
            return self.results.get(job_id)

    def is_pending(self, job_id):
        """True if ``job_id`` is still queued (i.e. not yet claimed)."""
        with self._lock:
            return job_id in self.jobs

    def pending_count(self):
        """Number of jobs queued but not yet claimed."""
        with self._lock:
            return len(self.jobs)

    def snapshot_pending(self):
        """Consistent copy of the pending job ids -- never a torn view."""
        with self._lock:
            return list(self.jobs)

    def clear_results(self):
        with self._lock:
            self.results.clear()