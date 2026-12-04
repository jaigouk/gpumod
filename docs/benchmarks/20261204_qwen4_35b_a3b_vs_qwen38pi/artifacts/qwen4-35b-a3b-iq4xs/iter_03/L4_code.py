if job_id not in self.jobs:   # thread A checks  -> present
    ...                        # thread B pops/deletes it
data = self.jobs[job_id]      # thread A reads   -> KeyError 💥