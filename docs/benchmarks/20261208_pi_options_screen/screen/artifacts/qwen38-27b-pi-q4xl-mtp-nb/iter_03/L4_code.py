import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs[job_id]
            # Remove the job from jobs dict before processing to prevent
            # concurrent access issues, but we need to be careful about
            # when we store the result. Let's hold the lock for the entire
            # critical section that involves both jobs and results.
            del self.jobs[job_id]

        # Process outside the lock if processor is expensive? But the bug is
        # about writing to results concurrently. Actually, the original code
        # reads data, processes (which could be slow), then writes result and
        # deletes job. The race condition is that multiple threads could be
        # in process_job for different jobs, and they all write to self.results
        # and delete from self.jobs without synchronization.

        # Actually, re-reading: the issue is that multiple threads calling
        # process_job can interleave their operations on self.jobs and
        # self.results. We need to protect both dictionaries with a lock.

        # Let me reconsider: if we hold the lock for the entire duration of
        # processor(data), that could be bad if processor is slow. But the
        # correctness requires that the check-and-remove of job_id from jobs,
        # and the write to results, are atomic with respect to other threads
        # doing the same operations on potentially overlapping state.

        # The simplest correct fix: hold the lock for the entire critical
        # section that touches shared mutable state (jobs and results).
        # If processor is expensive, we might want to restructure, but for
        # correctness, let's protect the shared data structures.

        result = processor(data)

        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)