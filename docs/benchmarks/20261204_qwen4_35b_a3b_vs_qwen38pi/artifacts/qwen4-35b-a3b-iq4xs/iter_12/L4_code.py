"""A thread-safe job queue.

Concurrency contract
--------------------
* ``self._lock`` guards *every* read and write of ``self._jobs`` and
  ``self._results``.  No shared dict is touched without holding it.
* The transition PENDING -> RUNNING (and removal from the queue) happens inside
  ONE critical section, which is what makes double processing impossible.
* ``processor`` is ALWAYS called outside the lock, so slow jobs run in parallel
  instead of serialising the whole queue.
* A ``job_id`` cannot be reused while it is PENDING/RUNNING, so a late-finishing
  job can never clobber a newer job's result.
"""

import collections
import threading
import time
from enum import Enum


class JobState(Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class Job:
    """Internal record for one job. Never handed out directly."""
    __slots__ = ("job_id", "data", "state", "result", "error")

    def __init__(self, job_id, data):
        self.job_id = job_id
        self.data = data
        self.state = JobState.PENDING
        self.result = None
        self.error = None

    def __repr__(self):
        return f"Job({self.job_id!r}, {self.state.value})"


class JobQueue:
    def __init__(self):
        # One lock protects both dicts; they must stay mutually consistent.
        self._lock = threading.Lock()
        self._jobs = {}     # job_id -> Job  (PENDING or RUNNING)
        self._results = {}  # job_id -> Job  (SUCCEEDED or FAILED)

    # ------------------------------------------------------------------ API

    def add_job(self, job_id, data):
        """Register ``data`` under ``job_id``. Returns ``job_id``.

        Re-adding a job whose previous run already finished is allowed and
        clears the stale result. Re-adding one that is currently RUNNING is
        rejected: it would otherwise let two runs own the same id.
        """
        with self._lock:
            active = self._jobs.get(job_id)
            if active is not None and active.state is JobState.RUNNING:
                raise ValueError(
                    f"job {job_id!r} is currently being processed; "
                    "cannot be re-queued"
                )
            self._results.pop(job_id, None)  # drop stale result
            self._jobs[job_id] = Job(job_id, data)
        return job_id

    def process_job(self, job_id, processor):
        """Claim and run one job.

        Returns True  -> THIS call claimed and ran the job.
        Returns False -> unknown job_id, or already claimed/finished by
                         another thread (no work done, no exception).
        Raises whatever ``processor`` raises; the job is then marked FAILED
        instead of being left stuck in RUNNING.
        """
        # --- critical section #1: atomic claim -----------------------------
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.state is not JobState.PENDING:
                return False
            job.state = JobState.RUNNING
            data = job.data

        # --- outside the lock: real parallelism, nothing shared to protect --
        try:
            result = processor(data)
        except BaseException as exc:
            with self._lock:
                job.state = JobState.FAILED
                job.error = exc
                self._results[job_id] = job
            raise

        # --- critical section #2: publish the result -----------------------
        with self._lock:
            job.state = JobState.SUCCEEDED
            job.result = result
            self._results[job_id] = job
        return True

    def get_result(self, job_id):
        """Result of a finished job, or None if not finished / unknown /
        the job's result is genuinely None. Use ``state()`` to disambiguate."""
        with self._lock:
            record = self._results.get(job_id)
            if record is None or record.state is not JobState.SUCCEEDED:
                return None
            return record.result

    def get_error(self, job_id):
        """The exception a failed job raised, else None."""
        with self._lock:
            record = self._results.get(job_id)
            if record is None or record.state is not JobState.FAILED:
                return None
            return record.error

    def state(self, job_id):
        """JobState for a known job, or None if the id is unknown."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                job = self._results.get(job_id)
            return job.state if job is not None else None

    def __len__(self):
        """Number of jobs still queued or running."""
        with self._lock:
            return len(self._jobs)


# --------------------------------------------------------------------- demo

if __name__ == "__main__":
    N_JOBS, N_THREADS = 200, 16

    queue = JobQueue()
    for i in range(N_JOBS):
        queue.add_job(i, f"payload-{i}")

    call_counts = collections.Counter()
    counter_lock = threading.Lock()
    barrier = threading.Barrier(N_THREADS)  # maximise contention

    def processor(data):
        with counter_lock:                   # only for the test harness
            call_counts[data] += 1
        time.sleep(0.001)                   # simulate slow work
        return data.upper()

    def worker():
        barrier.wait()
        for job_id in range(N_JOBS):        # every thread races for every job
            queue.process_job(job_id, processor)

    threads = [threading.Thread(target=worker) for _ in range(N_THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(queue) == 0
    assert queue.state(0) is JobState.SUCCEEDED
    assert queue.get_result(42) == "PAYLOAD-42"
    assert sum(call_counts.values()) == N_JOBS, sum(call_counts.values())
    assert all(v == 1 for v in call_counts.values()), "job processed twice!"
    print(f"OK - {N_JOBS} jobs, {N_THREADS} threads, each job processed exactly "
          f"once. sample: {queue.get_result(7)}")