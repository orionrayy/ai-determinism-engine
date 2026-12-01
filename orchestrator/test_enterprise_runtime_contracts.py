import tempfile
import unittest
from pathlib import Path

import sys
from pathlib import Path

_ORCHESTRATOR_DIR = Path(__file__).resolve().parent
if str(_ORCHESTRATOR_DIR) not in sys.path:
    sys.path.insert(0, str(_ORCHESTRATOR_DIR))

from control_plane import ControlPlaneClient
from enterprise_runtime import (
    ArtifactStore,
    CapabilityRegistry,
    EffectStore,
    EventStore,
    LeaseStore,
    SegmentedWorkflowStore,
    SkillRegistry,
    WorkflowStore,
    FileObjectStore,
    JsonlTelemetrySink,
    MemoryTelemetrySink,
    PostgresTaskQueue,
    SQLiteTaskQueue,
    TaskQueue,
)
from enterprise_runtime.telemetry import TelemetrySink


class EnterpriseAdapterContractTests(unittest.TestCase):
    def test_file_object_store_implements_artifact_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsInstance(FileObjectStore(Path(tmp) / "objects"), ArtifactStore)

    def test_segmented_store_implements_workflow_and_event_stores(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SegmentedWorkflowStore(FileObjectStore(Path(tmp) / "objects"))
            self.assertIsInstance(store, WorkflowStore)
            self.assertIsInstance(store, EventStore)

    def test_control_plane_client_implements_lease_and_effect_stores(self):
        # Structural conformance only; no network request is made by this test.
        client = ControlPlaneClient("https://control-plane.invalid", "test-only-secret")
        self.assertIsInstance(client, LeaseStore)
        self.assertIsInstance(client, EffectStore)

    def test_skill_registry_implements_capability_registry(self):
        self.assertIsInstance(SkillRegistry(), CapabilityRegistry)

    def test_queue_and_telemetry_sinks_keep_existing_protocol_boundaries(self):
        queue = SQLiteTaskQueue()
        try:
            self.assertIsInstance(queue, TaskQueue)
        finally:
            queue.close()
        # Structural contract check only; constructing this adapter opens no connection.
        self.assertIsInstance(PostgresTaskQueue(lambda: None), TaskQueue)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsInstance(JsonlTelemetrySink(Path(tmp) / "events.jsonl"), TelemetrySink)
        self.assertIsInstance(MemoryTelemetrySink(), TelemetrySink)


if __name__ == "__main__":
    unittest.main()
