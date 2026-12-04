if job_id not in self.jobs:      # (1) check
    data = self.jobs[job_id]     # (2) act
    ...
    del self.jobs[job_id]        # (3) act