class JobQueue:
    def process_job(self, job_id, processor, requeue_on_error=False):
        with self._lock:
            try:
                data = self._jobs.pop(job_id)
            except KeyError:
                return False

        try:
            result = processor(data)
        except Exception as exc:
            if requeue_on_error:
                with self._lock:
                    self._jobs[job_id] = data      # put it back for another try
            else:
                with self._lock:
                    self._results[job_id] = exc    # or a dedicated _errors dict
            return False

        with self._lock:
            self._results[job_id] = result
        return True