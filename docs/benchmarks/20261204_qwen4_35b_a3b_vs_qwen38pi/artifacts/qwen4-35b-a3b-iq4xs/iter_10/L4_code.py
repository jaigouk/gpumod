import threading


class JobQueue:
    """Thread-safe job queue.

    Every public method may be called concurrently from multiple threads.
    """

    def __init__(self):
        # RLock rather than Lock so subclasses/overrides can re-enter safely.
        self._lock = threading.RLock()
        self.jobs = {}      # job_id -> pending payload
        self.results = {}   # job_id -> completed result

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self._lock:
            # Atomic claim: pop() replaces the "check then read then delete"
            # sequence. Only one thread can ever win the claim, and the job is
            # gone before anyone else can observe it as pending.
            try:
                data = self.jobs.pop(job_id)
            except KeyError:
                return False

        # Deliberately outside the lock: processor() may be slow or blocking.
        # Nothing else in the queue depends on it, so parallelism is preserved.
        try:
            result = processor(data)
        except Exception:
            # Preserve the original behaviour: a failed job stays queued.
            # Drop this block if you'd rather discard failed jobs than retry.
            with self._lock:
                self.jobs[job_id] = data
            raise

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)