from typing import Optional, Tuple, Dict, List

class JobQueue:
    def __init__(self):
        # Store jobs in separate lists based on priority level
        # Priority 2: Critical, 1: High, 0: Normal
        self.priority_queues: Dict[int, List[Tuple[str, Dict]]] = {
            0: [],
            1: [],
            2: []
        }

    def add_job(self, name: str, data: Dict, priority: int = 0):
        """
        Adds a job to the queue based on its priority.
        """
        if priority not in self.priority_queues:
            # Dynamically handle new priority levels while keeping them lower than 0
            # If priority is > 0, it goes to the front relative to normal
            # If priority is < 0, it goes to the back
            self.priority_queues[priority] = []

        self.priority_queues[priority].append((name, data))

    def get_next_job(self) -> Optional[Tuple[str, Dict]]:
        """
        Returns the highest priority job available. 
        Higher priority numbers are processed first.
        Jobs with the same priority are returned FIFO.
        """
        # Check priority levels in descending order (2, 1, 0, -1, etc.)
        for priority in sorted(self.priority_queues.keys(), reverse=True):
            if self.priority_queues[priority]:
                # pop(0) maintains FIFO order for jobs of the same priority
                return self.priority_queues[priority].pop(0)

        return None

# Example Usage:
if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal1", {"type": "normal"}, priority=0)
    queue.add_job("critical1", {"type": "critical"}, priority=2)
    queue.add_job("high1", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"}, priority=0)

    print(queue.get_next_job()) # Should be ("critical1", {"type": "critical"})
    print(queue.get_next_job()) # Should be ("high1", {"type": "high"})
    print(queue.get_next_job())   # Should be ("normal1", {"type": "normal"})
    print(queue.get_next_job())   # Should be ("normal2", {"type": "normal"})
    print(queue.get_next_job())   # Should be None