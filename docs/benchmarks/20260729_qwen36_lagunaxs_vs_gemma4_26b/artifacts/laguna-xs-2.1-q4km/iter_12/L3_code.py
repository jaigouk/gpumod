import heapq

class JobQueue:
    def __init__(self):
        self._queue = []
        self._counter = 0

    def add_job(self, name, job, priority=0):
        entry = (-priority, self._counter, name, job)
        heapq.heappush(self._queue, entry)
        self._counter += 1

    def get_next_job(self):
        if not self._queue:
            return None
        _, _, name, job_data = heapq.heappop(self._queue)
        return (name, job_data)