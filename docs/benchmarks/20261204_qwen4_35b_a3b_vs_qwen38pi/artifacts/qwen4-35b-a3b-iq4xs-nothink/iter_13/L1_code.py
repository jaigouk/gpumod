from collections import deque
import threading


class Job:
    """Represents a single job in the queue."""

    def __init__(self, job_id: str, data: dict):
        self.job_id = job_id
        self.data = data
        self.result = None
        self.status = "pending"  # pending, processing, completed, failed


class JobQueue:
    """A basic FIFO job queue with thread-safe operations."""

    def __init__(self, processor=None):
        self._queue = deque()
        self._jobs = {}          # job_id -> Job object
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._processor = processor or self._default_processor
        self._worker = None
        self._running = False

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue. Returns the job_id."""
        if job_id in self._jobs:
            raise ValueError(f"Job with id '{job_id}' already exists.")

        with self._lock:
            job = Job(job_id, data)
            self._jobs[job_id] = job
            self._queue.append(job)
            self._not_empty.notify()

        return job_id

    def get_result(self, job_id: str):
        """Return the result dict of a completed job, or None if not ready."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status == "completed":
                return {"job_id": job.job_id, "status": "completed", "result": job.result}
            if job.status == "failed":
                return {"job_id": job.job_id, "status": "failed", "error": job.result}
            return None

    def get_status(self, job_id: str) -> str | None:
        """Return the current status of a job."""
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job else None

    def size(self) -> int:
        """Return the number of pending jobs in the queue."""
        with self._lock:
            return len(self._queue)

    def start(self):
        """Start a background worker thread to process jobs."""
        if self._running:
            return
        self._running = True
        self._worker = threading.Thread(target=self._process_loop, daemon=True)
        self._worker.start()

    def stop(self):
        """Stop the background worker thread."""
        with self._lock:
            self._running = False
            self._not_empty.notify_all()
        if self._worker is not None:
            self._worker.join(timeout=5)
            self._worker = None

    def process_next(self):
        """Manually process the next job in the queue (blocking)."""
        with self._lock:
            while not self._queue:
                return
            job = self._queue.popleft()
            job.status = "processing"

        try:
            result = self._processor(job.data)
            with self._lock:
                job.result = result
                job.status = "completed"
        except Exception as e:
            with self._lock:
                job.result = str(e)
                job.status = "failed"

    def process_all(self):
        """Process all jobs currently in the queue synchronously."""
        while True:
            with self._lock:
                if not self._queue:
                    break
                job = self._queue.popleft()
                job.status = "processing"

            try:
                result = self._processor(job.data)
                with self._lock:
                    job.result = result
                    job.status = "completed"
            except Exception as e:
                with self._lock:
                    job.result = str(e)
                    job.status = "failed"

    def _process_loop(self):
        """Internal loop for the background worker thread."""
        while self._running:
            with self._lock:
                while not self._queue and self._running:
                    self._not_empty.wait(timeout=1.0)
                if not self._queue:
                    continue
                job = self._queue.popleft()
                job.status = "processing"

            try:
                result = self._processor(job.data)
                with self._lock:
                    job.result = result
                    job.status = "completed"
            except Exception as e:
                with self._lock:
                    job.result = str(e)
                    job.status = "failed"

    @staticmethod
    def _default_processor(data: dict) -> dict:
        """Default processor that simply echoes the input data."""
        return {"processed": True, "input": data}


# ---------- Context manager support ----------

class ManagedJobQueue(JobQueue):
    """JobQueue that can be used as a context manager for auto start/stop."""

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False


# ---------- Quick demo ----------

if __name__ == "__main__":
    queue = JobQueue()

    queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "send_email"})
    queue.add_job("job3", {"task": "generate_report"})

    print(f"Queue size: {queue.size()}")

    # Process all jobs synchronously
    queue.process_all()

    print(f"Queue size after processing: {queue.size()}")

    for job_id in ["job1", "job2", "job3"]:
        result = queue.get_result(job_id)
        status = queue.get_status(job_id)
        print(f"{job_id}: status={status}, result={result}")