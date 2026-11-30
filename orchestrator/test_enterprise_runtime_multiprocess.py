import multiprocessing
import tempfile
import time
import unittest
from pathlib import Path

from enterprise_runtime import SQLiteTaskQueue


def _drain_queue_process(database: str, worker_id: str, result_queue) -> None:
    queue = SQLiteTaskQueue(database)
    try:
        while True:
            claim = queue.claim(worker_id, lease_seconds=60)
            if claim is None:
                if queue.depth() == 0:
                    return
                time.sleep(0.01)
                continue
            result_queue.put((claim.task_id, claim.worker_id, claim.claim_id, claim.attempt))
            if not queue.ack(claim):
                raise RuntimeError("claim acknowledgement lost")
    finally:
        queue.close()


def _claim_after_expiry_process(database: str, result_queue) -> None:
    queue = SQLiteTaskQueue(database)
    try:
        claim = queue.claim("recovery-worker", lease_seconds=30)
        if claim is None:
            result_queue.put(None)
            return
        result_queue.put((claim.task_id, claim.attempt, queue.ack(claim)))
    finally:
        queue.close()


class SQLiteQueueMultiprocessTests(unittest.TestCase):
    def test_concurrent_processes_claim_each_task_exactly_once(self):
        task_count = 48
        worker_count = 4
        with tempfile.TemporaryDirectory() as tmp:
            database = str(Path(tmp) / "shared-queue.sqlite")
            parent = SQLiteTaskQueue(database)
            try:
                for index in range(task_count):
                    self.assertTrue(parent.enqueue(
                        f"task-{index:04d}",
                        "tenant-multiprocess",
                        {"workflow_id": "wf-multiprocess", "index": index},
                        dedupe_key=f"dedupe-{index:04d}",
                        max_attempts=2,
                    ))
            finally:
                parent.close()

            context = multiprocessing.get_context("spawn")
            results = context.Queue()
            processes = [
                context.Process(
                    target=_drain_queue_process,
                    args=(database, f"worker-{index}", results),
                )
                for index in range(worker_count)
            ]
            for process in processes:
                process.start()
            for process in processes:
                process.join(timeout=30)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5)
                    self.fail("queue worker process did not terminate within 30 seconds")
                self.assertEqual(process.exitcode, 0)

            observed = [results.get(timeout=5) for _ in range(task_count)]
            task_ids = [item[0] for item in observed]
            claim_ids = [item[2] for item in observed]
            self.assertEqual(len(task_ids), task_count)
            self.assertEqual(len(set(task_ids)), task_count)
            self.assertEqual(len(set(claim_ids)), task_count)
            self.assertTrue(all(item[3] == 1 for item in observed))

            final = SQLiteTaskQueue(database)
            try:
                self.assertEqual(final.depth(), 0)
                self.assertTrue(all(final.status(task_id) == "completed" for task_id in task_ids))
            finally:
                final.close()
            results.close()
            results.join_thread()

    def test_lease_expiry_is_reclaimed_by_a_separate_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            database = str(Path(tmp) / "lease-recovery.sqlite")
            queue = SQLiteTaskQueue(database)
            try:
                self.assertTrue(queue.enqueue(
                    "recover-me",
                    "tenant-recovery",
                    {"workflow_id": "wf-recovery"},
                    dedupe_key="recover-me",
                    max_attempts=3,
                ))
                original = queue.claim("crashed-worker", lease_seconds=1)
                self.assertIsNotNone(original)
                self.assertEqual(original.attempt, 1)
            finally:
                queue.close()

            # Simulate worker process loss: the original claim is intentionally
            # never acknowledged or nacked. The next process must reclaim it.
            time.sleep(1.1)
            context = multiprocessing.get_context("spawn")
            results = context.Queue()
            process = context.Process(
                target=_claim_after_expiry_process,
                args=(database, results),
            )
            process.start()
            process.join(timeout=15)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
                self.fail("lease recovery process did not terminate within 15 seconds")
            self.assertEqual(process.exitcode, 0)
            result = results.get(timeout=5)
            self.assertEqual(result, ("recover-me", 2, True))

            final = SQLiteTaskQueue(database)
            try:
                self.assertEqual(final.status("recover-me"), "completed")
                self.assertEqual(final.depth(), 0)
            finally:
                final.close()
            results.close()
            results.join_thread()


if __name__ == "__main__":
    unittest.main()
