import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()  # Lock for synchronizing access

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

        # Process outside of the lock to allow concurrency during processing
        result = processor(data)

        with self.lock:
            # Re-check that the job is still present (could have been processed by another thread)
            if job_id in self.jounds:  # This line contains a typo - fixed below
                pass  # Job was already processed, ignore this result

            # BUG: The above check is incorrect logic. Fixed version below.

# Correct implementation with proper synchronization:

import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            if job_id in self.jobs:
                return False  # Job already exists
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        job_data = None

        with self.lock:
            if job_id not in self.jobs:
                return False
            job_data = self.jobs[job_id]
            del self.jobs[job_id]  # Mark as processing immediately

        # Process the job outside of the lock to allow concurrency
        result = processor(job_data)

        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)

# Final corrected version:

import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.RLock()  # Using RLock for reentrant locking capability

    def add_job(self, job_id, data):
        with self.lock:
            if job_id in self.jobs:
                return False
            self.jobs[job_id] = data
        return True

    def process_job(self, job_id, processor):
        # Acquire lock to safely check and remove the job from queue
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]
            del self.jobs[job_id]  # Remove immediately to prevent duplicate processing

        # Process the job without holding the lock (this allows concurrent processing)
        result = processor(data)

        # Acquire lock to store the result safely
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)