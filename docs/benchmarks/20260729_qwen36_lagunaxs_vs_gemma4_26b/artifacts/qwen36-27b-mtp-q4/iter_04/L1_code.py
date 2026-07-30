import queue
import threading

class JobQueue:
    def __init__(self):
        # Internal queue to store jobs in FIFO order
        self._queue = queue.Queue()
        # Dictionary to store results of completed jobs
        self._results = {}
        # Lock for thread-safe access to results
        self._lock = threading.Lock()

        # Start a background thread to process jobs continuously
        self._worker_thread = threading.Thread(target=self._process_jobs, daemon=True)
        self._worker_thread.start()

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return the job_id."""
        self._queue.put((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Get the result of a completed job."""
        with self._lock:
            return self._results.get(job_id)

    def _process_jobs(self):
        """Background worker loop to process jobs from the queue."""
        while True:
            try:
                # Get job from queue (blocks until a job is available)
                job_id, data = self._queue.get()

                # Simulate processing the job
                # In a real implementation, this would execute the task defined in 'data'
                result = data.copy()
                result['status'] = 'completed'

                # Store the result in the results dictionary
                with self._lock:
                    self._results[job_id] = result

                # Mark the task as done
                self._queue.task_done()
            except Exception:
                # Handle any unexpected errors during processing
                pass