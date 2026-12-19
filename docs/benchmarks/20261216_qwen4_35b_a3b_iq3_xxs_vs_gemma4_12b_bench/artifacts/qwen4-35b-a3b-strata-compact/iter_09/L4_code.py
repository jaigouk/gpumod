import threading


class JobQueue:
    """A thread-safe job queue.

    All shared state (_jobs, _results) is guarded by a single Lock.
    Invariants:
      * a job_id can be claimed by at most one worker
      * _results is only ever written from within the lock
    """

    def __init__(self):
        self._jobs = {}
        self._results = {}
        self._lock = threading.Lock()   # guards _jobs and _results

    # ------------------------------------------------------------------ #

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # --- Critical section 1: atomically CLAIM the job --------------
        # pop() combines the membership test and the removal into one
        # atomic step, so exactly one thread ever owns this job_id.
        with self._lock:
            try:
                data = self._jobs.pop(job_id)
            except KeyError:
                return False            # already claimed / never existed

        # --- Outside the lock: run the processor ------------------------
        # Deliberately NOT under the lock: holding it here would serialise
        # every job behind the slowest one and destroy throughput.
        try:
            result = processor(data)
        except BaseException:
            # Claimed but failed: return it to the queue so a worker or a
            # retry can process it again.
            with self._lock:
                self._jobs[job_id] = data
            raise

        # --- Critical section 2: publish the result --------------------
        with self._lock:
            self._results[job_id] = result
        return True

    # ------------------------------------------------------------------ #

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def pending_jobs(self):
        with self._lock:
            return list(self._jobs)

    def results_snapshot(self):
        with self._lock:
            return dict(self._results)