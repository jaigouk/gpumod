import heapq


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0

    def add_job(self, job_name, job_data, priority=0):
        heapq.heappush(
            self._heap,
            (-priority, self._counter, job_name, job_data)
        )
        self._counter += 1

    def get_next_job(self):
        if not self._heap:
            return None
        _, _, job_name, job_data = heapq.heappop(self._heap)
        return (job_name, job_data)