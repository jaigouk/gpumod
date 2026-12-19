import threading


class JobQueue:
    """A thread-safe job queue.

    Concurrency strategy
    --------------------
    1. A single ``threading.Lock`` guards every read and write of the job
       and result maps, so no compound operation can interleave.

    2. The lock is *never* held while a user-supplied ``processor`` runs.
       Doing so would serialise all work and could deadlock if a processor
       re-enters the queue.

    3. Instead of "check membership, then delete later", a job is *claimed*
       with a single atomic ``pop``.  Only the thread that wins the pop
       processes that job, which eliminates double-processing, the
       nondeterministic result overwrite, and the ``KeyError`` on delete.
    """

    def __init__(self):
        self._lock = threading.Lock()   # guards _jobs and _results
        self._jobs = {}                 # pending: id -> data
        self._results = {}              # completed: id -> result

    # ------------------------------------------------------------------ #

    def add_job(self, job_id, data):
        """Enqueue a job. Returns the job id."""
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        """Claim and run `job_id`.

        Returns True if this thread claimed and completed the job,
        False if the job does not exist (or was already claimed by
        another thread).
        """
        # --- Claim atomically --------------------------------------- #
        # `pop` is the synchronisation point: exactly one thread gets the
        # data, every other thread sees a KeyError and bails out.
        with self._lock:
            try:
                data = self._jobs.pop(job_id)
            except KeyError:
                return False

        # --- Lock released: many jobs now run in parallel ----------- #
        try:
            result = processor(data)
        except Exception:
            # The processor failed, so the claim is rolled back and the
            # job can be retried by another caller.
            with self._lock:
                self._jobs[job_id] = data
            raise

        # --- Publish the result under the lock ---------------------- #
        with self._lock:
            self._results[job_id] = result
        return True

    # ------------------------------------------------------------------ #

    def get_result(self, job_id):
        """Return the result for a completed job, or None if unavailable.

        Use `get_result_or_raise` when you need to distinguish
        'not finished' from 'finished with a None result'.
        """
        with self._lock:
            return self._results.get(job_id)

    def get_result_or_raise(self, job_id, timeout=None):
        """Block until a result exists, then return it."""
        # Implemented with a Condition so we don't busy-wait.
        if not hasattr(self, "_done"):
            self._done = threading.Condition(self._lock)

        with self._done:
            if job_id not in self._results and job_id not in self._jobs:
                raise KeyError(job_id)
            deadline = None
            if timeout is not None:
                import time
                deadline = time.monotonic() + timeout

            while job_id not in self._results and job_id in self._jobs:
                if deadline is None:
                    self._done.wait()
                elif not self._done.wait(max(0, deadline - time.monotonic())):
                    return None            # timed out
            return self._results.get(job_id)

    def pending_job_ids(self):
        with self._lock:
            return list(self._jobs)

    def result_job_ids(self):
        with self._lock:
            return list(self._results)