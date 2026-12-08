import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}          # pending jobs: job_id -> data
        self.results = {}       # completed results: job_id -> result
        self._processing = set()  # job ids currently claimed by a processor
        self._versions = {}     # job_id -> version counter
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
            self._versions[job_id] = self._versions.get(job_id, 0) + 1
        return job_id

    def process_job(self, job_id, processor):
        with self._lock:
            if job_id not in self.jobs or job_id in self._processing:
                return False

            # Atomically claim the job so no other thread can process it.
            data = self.jobs.pop(job_id)
            self._processing.add(job_id)
            version = self._versions.get(job_id, 0)

        try:
            result = processor(data)
        except Exception:
            with self._lock:
                self._processing.discard(job_id)

                # Requeue the failed job only if it has not been replaced.
                if (
                    self._versions.get(job_id, -1) == version
                    and job_id not in self.jobs
                ):
                    self.jobs[job_id] = data
            raise

        with self._lock:
            self._processing.discard(job_id)

            # Store the result only if no newer version was added while processing.
            if (
                self._versions.get(job_id, -1) == version
                and job_id not in self.jobs
            ):
                self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)