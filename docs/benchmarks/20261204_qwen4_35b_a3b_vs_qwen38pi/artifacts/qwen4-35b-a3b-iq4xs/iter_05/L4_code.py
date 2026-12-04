if job_id not in self.jobs:   # ← T1 and T2 can both pass this
    return False
data = self.jobs[job_id]
...
del self.jobs[job_id]         # ← the loser raises KeyError