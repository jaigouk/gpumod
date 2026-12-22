class JobQueue:
    def __init__(self):
        self.jobs = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self.jobs:
            raise ValueError(f"Job ID '{job_id}' already exists")
        self.jobs[job_id] = {"data": data, "result": None, "processed": False}
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        if job_id not in self.jobs:
            return None
        job = self.jobs[job_id]
        if job["result"] is not None:
            return job["result"]
        return None

    def set_result(self, job_id: str, result: dict) -> None:
        if job_id in self.jobs:
            self.jobs[job_id]["result"] = result
            self.jobs[job_id]["processed"] = True

    def is_processed(self, job_id: str) -> bool:
        return self.jobs.get(job_id, {}).get("processed", False)