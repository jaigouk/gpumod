from __future__ import annotations
import heapq
from dataclasses import dataclass, field
from typing import Callable, Optional
from stdlib_prelude import ...  # Note: If stdlib_prelude is not available, use: from dataclasses import dataclass


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0

    def __lt__(self, other: Job) -> bool:
        # Lower priority value = higher priority (processed first)
        # If same priority, compare by insertion order via id to simulate FIFO
        if self.priority != other.priority:
            return self.priority < other.priority
        return self.id < other.id


class RetryPolicy:
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        attempts = 0
        for attempt in range(1, self.max_attempts + 1):
            try:
                fn(data)
                return (True, attempt)
            except Exception:
                if attempt == self.max_attempts:
                    return (False, attempt)
                # Do NOT actually sleep; just increment retries
                continue


class JobQueue:
    def __init__(self):
        self.heap: list[Job] = []
        self._counter = 0  # To maintain stable sort for FIFO within same priority

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        from dataclasses import replace
        # We need to track insertion order for FIFO within same priority.
        # We'll use a wrapper or modify the heap entry.
        # Since Job is a dataclass, we can use a private wrapper or just store (priority, counter, data)
        # But we need to return the full Job or handle internal state.
        # Let's store (priority, counter_index, job_id, data) in heap and handle extraction.
        # However, the problem asks for `get_next_job` to return (str, dict).
        # Let's reconstruct the Job in heap.
        # To maintain FIFO for same priority, we need an insertion index.
        job = Job(id=job_id, data=data, priority=priority)
        # Push (priority, insertion_order, job) to heap. 
        # Python's heapq is a min-heap.
        # We want lowest priority number first, then lowest insertion_order first (FIFO).
        from dataclasses import dataclass

        # Actually, to use heapq efficiently, we push a tuple (priority, insertion_order, job_id, job_data)
        # But we also need to support retries? The problem says JobQueue orchestrates Jobs using RetryPolicy.
        # It does not explicitly say we must persist retries state across adds.
        # "process_job(... processor: Callable) -> bool" -> uses RetryPolicy.
        # So maybe we don't need to store retries in the heap, just handle logic in process_job.

        # Let's store the job data in the heap.
        self._counter += 1
        # We push (priority, counter, job_id, data)
        # But wait, the `get_next_job` returns (id, data).
        # So we can just push (priority, counter, job_id, data).

        # However, the `Job` class is defined. Let's use it.
        # To use heapq with Job, we need `__lt__`. We implemented it using priority and id.
        # But for FIFO, we need insertion order. If two jobs have same priority and same id? 
        # Ids are unique. So comparing id is sufficient for FIFO if we assume ids are increasing or stable.
        # But strictly, FIFO means insertion order.
        # Let's modify Job to have an `insertion_order` field or rely on `id` being sequential?
        # The problem says "FIFO order within the same priority".
        # If I use `id` for comparison, it only works if `id` reflects insertion time.
        # Since `add_job` takes `job_id`, we can't enforce sequential IDs.
        # Solution: Store (priority, insertion_order, job) in heap.
        # But heapq compares the tuple.

        # Let's store a wrapper object or just a tuple in the heap.
        # heap_entry = (priority, self._counter, job_id, data)
        # When extracting, we return (job_id, data).
        # This satisfies FIFO because tuple comparison uses elements in order.

        heapq.heappush(self.heap, (priority, self._counter, job_id, data))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self.get_next_job()
        if job is None:
            return False

        job_id, data = job

        # Check if this job exists (just added) or if we should just run it.
        # The queue is a simple task queue. We assume the job is the one at the head.
        # But we need to verify if we are processing the correct one.
        # The problem statement says `process_job(job_id, processor)`.
        # It doesn't specify if we should find it in the queue.
        # Given `get_next_job` returns the highest priority, we should probably run on that.
        # But the signature requires `job_id`. 
        # Interpretation: `process_job` takes a job_id and runs it with the processor, using RetryPolicy.
        # But how do we find it in the heap?
        # If the queue grows, O(N) search is bad.
        # Maybe the queue is a priority queue of tasks, and `process_job` is just a method to execute the task.
        # But `job_id` is an argument.
        # Let's assume: if the job_id matches the next job (or if we find it), run it.
        # Or simpler: `process_job` is called with the job_id, we find the job in the heap?
        # This is complicated. Let's re-read.
        # "process_job(self, job_id: str, processor: Callable) -> bool"
        # "get_next_job(self) -> tuple[str, dict] | None"

        # Scenario: We fetch the next job. We process it.
        # But the signature provides job_id as input.
        # Maybe `process_job` just runs the processor on the data associated with job_id if it exists?
        # Or maybe it's a command to process a specific job, removing it if found?
        # Let's assume it searches for the job_id and processes it with retry logic.
        # If found, remove it and return result. If not found, return False.

        # However, finding in a heap is O(N). For a small queue or for this exercise, it's acceptable.
        # But wait, the problem asks to refactor into three composable classes.
        # Maybe `JobQueue` is the manager, and `process_job` is how to run a job.
        # Given the context of FIFO and priority, we likely want to process the next available job.
        # Why pass `job_id` then? Maybe to get the data of that specific job?
        # Or maybe the `job_id` is used to identify the task in the processor context?

        # Let's assume the most straightforward interpretation for a queue:
        # `process_job` retrieves the job (using `get_next_job` logic or searching?), processes it.
        # If we must use `job_id`, let's search the heap for it. If found, remove and process.
        # This aligns with "process this specific job".

        # Alternative: The `job_id` is just passed to the processor function?
        # "processor: Callable" -> usually Callable[[dict], ...].
        # If processor takes `data` as argument? `process_job(job_id, processor)`.
        # Let's assume `processor` takes `data`.

        # Implementation: Search for job_id. If found, remove and process with RetryPolicy.
        pass  # Place holder, implementation follows.

        # Refined idea: 
        # 1. Search heap for job_id.
        # 2. If found, remove it.
        # 3. Run RetryPolicy.run(processor, data).
        # 4. Return success bool.

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.heap:
            return None
        # Pop the highest priority job
        _, _, job_id, data = heapq.heappop(self.heap)
        return (job_id, data)

    def remove_job_if_exists(self, job_id: str) -> bool:
        # Helper to remove specific job_id from heap (O(N) for heap)
        # Since heapify is slow on removal, we can just scan and swap or pop.
        # For simplicity and correctness, rebuild heap after removing element.
        # But O(N) is expected for pop without maintaining heap invariants manually.
        # Python's heapq doesn't support arbitrary removal.
        # We can convert list, remove, and heapq.heapify.

        # Find the tuple (priority, counter, job_id, data) with matching job_id
        for i, entry in enumerate(self.heap):
            if entry[2] == job_id:
                # Remove entry
                self.heap[i] = self.heap[-1]
                self.heap.pop()
                if self.heap:
                    heapq.heapify(self.heap)
                return True
        return False


def process_job_impl(queue: JobQueue, job_id: str, processor: Callable) -> bool:
    """Helper to find, remove, and process a job."""
    if not queue.remove_job_if_exists(job_id):
        return False

    from dataclasses import replace
    # Actually, remove_job_if_exists only removes from heap. 
    # We lost the data unless we return it or look it up again.
    # The heap contains (priority, counter, job_id, data).
    # We can return data from remove logic or just search again? 
    # Let's modify remove_job_if_exists to return data too or store it separately.
    # Or, simpler: `process_job` uses `get_next_job`? 
    # But the problem says `process_job(job_id, processor)`.

    # Let's reconsider the design.
    # Maybe `process_job` is not for arbitrary job_id, but rather `process_job` consumes the next job?
    # Why pass job_id then? 
    # Maybe the `processor` function needs the job_id? 
    # e.g. `def processor(job_id, data): ...`
    # If so, we can use get_next_job and pass job_id to processor.

    # Let's assume `processor` signature is Callable[[str, dict], ...] or Callable[[dict], ...]?
    # "data: dict" is returned by get_next_job.
    # The problem says: "process_job(self, job_id: str, processor: Callable) -> bool"
    # If processor takes (data), we need to extract data.
    # If processor takes (job_id, data), we pass both.

    # Let's stick to the most logical flow for a queue:
    # 1. We want to process a specific job (given by job_id).
    # 2. We find it in the queue.
    # 3. We run RetryLogic on it with the processor.
    # 4. Return True/False.

    # To do this efficiently without full heap removal for just one access, 
    # we can store jobs in a dict lookup by ID for O(1) access?
    # But we need to pop them from heap eventually.
    # Lazy removal: keep a set of `removed_ids`. 
    # On get_next_job, pop from heap. If popped job ID is in removed set, discard?
    # No, `remove_job` should permanently remove it so it's not processed again.
    # Given the small number of fields and no performance constraint specified,
    # we can allow O(N) scan for removal.

    # Let's implement the full logic in `process_job`.
    pass


# Overwriting process_job in class definition properly below


class JobQueue:
    def __init__(self):
        import heapq
        self.heap: list[tuple[int, int, str, dict]] = []
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._counter += 1
        heapq.heappush(self.heap, (priority, self._counter, job_id, data))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        # Find the job in the heap
        removed_idx = None
        for i, entry in enumerate(self.heap):
            if entry[2] == job_id:
                removed_idx = i
                break

        if removed_idx is None:
            return False

        # Remove from heap
        self.heap[removed_idx] = self.heap[-1]
        self.heap.pop()
        if self.heap:
            heapq.heapify(self.heap)

        _, _, _, data = entry # Error! entry is stale after modification? No, we stored index.
        # Wait, I assigned entry before modification. But entry was a tuple (immutable).
        # Let's fetch data from the stored index before modifying heap?
        # Actually, better to get the data from the list item at removed_idx before swapping.
        priority, counter, _, data = self.heap[removed_idx] 

        # Run with RetryPolicy
        policy = RetryPolicy()
        # Assuming processor takes (data) or (priority, job_id, data)?
        # Let's pass data only, as per `process_job(data)` in RetryPolicy description?
        # "run(self, fn: Callable, data)"
        # So processor should be Callable[[dict], None] or similar.
        success, _ = policy.run(processor, data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        import heapq
        if not self.heap:
            return None
        _, _, job_id, data = heapq.heappop(self.heap)
        return (job_id, data)