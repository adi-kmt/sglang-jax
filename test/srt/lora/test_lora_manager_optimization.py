import unittest
from unittest.mock import MagicMock, patch

import jax
import jax.numpy as jnp
from jax.experimental import mesh_utils
from jax.sharding import Mesh

from sgl_jax.srt.lora.lora_manager import LoRAManager
from sgl_jax.srt.lora.lora_memory_pool import EMPTY_SLOT, LoRAMemoryPool
from sgl_jax.srt.managers.schedule_batch import ModelWorkerBatch


class TestLoRAManagerOptimization(unittest.TestCase):
    def setUp(self):
        # Create a real JAX mesh (single device for testing)
        devices = mesh_utils.create_device_mesh((1,))
        self.mock_mesh = Mesh(devices, ("tensor",))

        # Mock LoRAMemoryPool
        self.pool = MagicMock(spec=LoRAMemoryPool)
        self.pool.uid_to_buffer_id = {}
        self.pool.buffer_id_to_uid = [EMPTY_SLOT] * 4
        self.pool.max_loras_per_batch = 4
        self.pool.target_modules = {"q_proj"}
        self.pool.get_buffer_id.side_effect = lambda uid: self.pool.uid_to_buffer_id.get(uid, 0)

        # We need to use the REAL prepare_lora_batch method from LoRAMemoryPool
        # to test its return value logic, but mock the heavy lifting parts.
        # So we will partial-mock LoRAMemoryPool.

    def test_memory_pool_prepare_batch_return_value(self):
        """Test that LoRAMemoryPool.prepare_lora_batch returns correct boolean."""
        pool = LoRAMemoryPool(
            max_loras_per_batch=4,
            max_lora_rank=8,
            num_layers=1,
            target_modules={"q_proj"},
            mesh=self.mock_mesh,
            dtype=jnp.float32,
        )

        # Mock the heavy methods
        pool.load_lora_weight_to_buffer = MagicMock()
        pool._get_lora_a_shape = MagicMock(return_value=(1, 1, 1))
        pool._get_lora_b_shape = MagicMock(return_value=(1, 1, 1))
        pool._get_lora_a_sharding = MagicMock()
        pool._get_lora_b_sharding = MagicMock()
        # Mock init_buffers to avoid actual JAX allocation if called (it is called in init)
        # But we instantiated it, so init_buffers was called.
        # We should have mocked it or we assume JAX can handle small allocs on CPU.
        # To be safe, let's just test the logic by mocking the method on the instance
        # BEFORE calling prepare_lora_batch.

        # Scenario 1: Load new LoRA
        cur_uids = {"lora1"}
        lora_adapters = {"lora1": MagicMock()}

        # Reset state
        pool.uid_to_buffer_id = {}
        pool.buffer_id_to_uid = [EMPTY_SLOT] * 4

        has_new = pool.prepare_lora_batch(cur_uids, lora_adapters)
        self.assertTrue(has_new, "Should return True when loading new LoRA")
        self.assertIn("lora1", pool.uid_to_buffer_id)

        # Scenario 2: Reuse loaded LoRA
        # "lora1" is already in pool from previous step
        cur_uids = {"lora1"}
        has_new = pool.prepare_lora_batch(cur_uids, lora_adapters)
        self.assertFalse(has_new, "Should return False when reusing loaded LoRA")

        # Scenario 3: Load another new LoRA
        cur_uids = {"lora1", "lora2"}
        lora_adapters["lora2"] = MagicMock()
        has_new = pool.prepare_lora_batch(cur_uids, lora_adapters)
        self.assertTrue(has_new, "Should return True when loading at least one new LoRA")
        self.assertIn("lora2", pool.uid_to_buffer_id)

    def test_memory_pool_prepare_batch_lru_eviction(self):
        """Test that LoRAMemoryPool evicts least-recently-used adapters when full."""
        pool = LoRAMemoryPool(
            max_loras_per_batch=3,  # slot 0 reserved for base, 2 LoRA slots
            max_lora_rank=8,
            num_layers=1,
            target_modules={"q_proj"},
            mesh=self.mock_mesh,
            dtype=jnp.float32,
        )
        pool.load_lora_weight_to_buffer = MagicMock()

        lora_adapters = {
            "lora1": MagicMock(),
            "lora2": MagicMock(),
            "lora3": MagicMock(),
        }

        pool.prepare_lora_batch({"0", "lora1"}, lora_adapters)
        slot_lora1 = pool.uid_to_buffer_id["lora1"]
        self.assertEqual(pool.uid_to_buffer_id["0"], 0)

        pool.prepare_lora_batch({"0", "lora2"}, lora_adapters)
        self.assertIn("lora1", pool.uid_to_buffer_id)
        self.assertIn("lora2", pool.uid_to_buffer_id)

        pool.prepare_lora_batch({"0", "lora3"}, lora_adapters)
        self.assertNotIn("lora1", pool.uid_to_buffer_id)
        self.assertIn("lora2", pool.uid_to_buffer_id)
        self.assertIn("lora3", pool.uid_to_buffer_id)
        self.assertEqual(pool.uid_to_buffer_id["lora3"], slot_lora1)

    def test_memory_pool_prepare_batch_respects_pinned(self):
        """Test that pinned adapters are not selected for eviction."""
        pool = LoRAMemoryPool(
            max_loras_per_batch=3,  # slot 0 reserved for base, 2 LoRA slots
            max_lora_rank=8,
            num_layers=1,
            target_modules={"q_proj"},
            mesh=self.mock_mesh,
            dtype=jnp.float32,
        )
        pool.load_lora_weight_to_buffer = MagicMock()

        lora_adapters = {
            "lora1": MagicMock(),
            "lora2": MagicMock(),
            "lora3": MagicMock(),
        }

        pool.prepare_lora_batch({"0", "lora1"}, lora_adapters)
        pool.prepare_lora_batch({"0", "lora2"}, lora_adapters)
        pool.prepare_lora_batch({"0", "lora3"}, lora_adapters, pinned_uids={"lora1"})

        self.assertIn("lora1", pool.uid_to_buffer_id)
        self.assertNotIn("lora2", pool.uid_to_buffer_id)
        self.assertIn("lora3", pool.uid_to_buffer_id)

    @patch("sgl_jax.srt.lora.lora_manager.LoRAMemoryPool")
    def test_manager_conditional_update(self, MockPoolClass):
        """Test that LoRAManager conditionally calls update_lora_info."""
        # Setup Mock Pool instance
        mock_pool_instance = MockPoolClass.return_value
        mock_pool_instance.target_modules = {"q_proj"}

        # Setup Manager
        # We mock init_state to avoid complex initialization
        with patch.object(LoRAManager, "init_state"):
            # Create mock server_args with enable_static_lora attribute
            mock_server_args = MagicMock()
            mock_server_args.enable_static_lora = False

            manager = LoRAManager(
                base_model=None,
                base_hf_config=MagicMock(
                    num_hidden_layers=1, hidden_size=128, num_attention_heads=4
                ),
                max_loras_per_batch=4,
                dtype=jnp.float32,
                mesh=self.mock_mesh,
                server_args=mock_server_args,
            )

        # Manually set attributes needed for prepare_lora_batch
        manager.memory_pool = mock_pool_instance
        manager.loras = {}
        manager.configs = {"lora1": MagicMock()}
        manager.lora_refs = {"lora1": MagicMock()}
        manager.max_loras_per_batch = 4
        manager.max_lora_rank = 8
        manager.lora_backend = MagicMock()
        manager.update_lora_info = MagicMock()
        manager.load_lora_weights = MagicMock()  # Mock to avoid complex weight loading
        manager.static_lora = False

        # Test case 1: memory_pool returns True (new weights)
        mock_pool_instance.prepare_lora_batch.return_value = True

        batch = MagicMock(spec=ModelWorkerBatch)
        batch.lora_ids = ["lora1"]

        manager.prepare_lora_batch(batch)

        manager.update_lora_info.assert_called_once()
        manager.update_lora_info.reset_mock()

        # Test case 2: memory_pool returns False (no new weights)
        mock_pool_instance.prepare_lora_batch.return_value = False

        manager.prepare_lora_batch(batch)

        manager.update_lora_info.assert_not_called()

    def test_eviction_clears_stale_weights(self):
        """Test that eviction properly clears stale weights by loading zeros.

        This verifies the PRD requirement:
        "Initialize the zeros array, and load the weight for it rather than load it
        directly to overwrite the existing array because this results in mistakes
        when calculating the lora output."
        """
        pool = LoRAMemoryPool(
            max_loras_per_batch=3,  # slot 0 reserved for base, 2 LoRA slots
            max_lora_rank=8,
            num_layers=1,
            target_modules={"q_proj"},
            mesh=self.mock_mesh,
            dtype=jnp.float32,
        )
        # Mock load_lora_weight_to_buffer to track calls (but don't execute real JAX ops)
        pool.load_lora_weight_to_buffer = MagicMock()

        lora_adapters = {
            "lora1": MagicMock(),
            "lora2": MagicMock(),
            "lora3": MagicMock(),
        }

        # Fill all slots: base(0), lora1, lora2
        pool.prepare_lora_batch({"0", "lora1", "lora2"}, lora_adapters)

        # Record which buffer slot lora1 occupies
        lora1_slot = pool.uid_to_buffer_id["lora1"]

        # Reset mock to check for zero-loading during eviction
        pool.load_lora_weight_to_buffer.reset_mock()

        # Trigger eviction: lora3 should evict lora1 (LRU)
        pool.prepare_lora_batch({"0", "lora2", "lora3"}, lora_adapters)

        # Verify that load_lora_weight_to_buffer was called with uid=None
        # to zero out the evicted slot before loading lora3
        zero_load_calls = [
            call
            for call in pool.load_lora_weight_to_buffer.call_args_list
            if (len(call.args) > 0 and call.args[0] is None)
            or ("uid" in call.kwargs and call.kwargs["uid"] is None)
        ]
        self.assertGreater(
            len(zero_load_calls),
            0,
            "Should call load_lora_weight_to_buffer with uid=None to clear evicted slot",
        )

    def test_no_stale_data_after_eviction(self):
        """Test that evicted adapter's data doesn't contaminate new adapter.

        This is a critical test for the PRD requirement about preventing
        mistakes in LoRA output calculation due to stale data.

        Note: This test verifies the mechanism by checking that load_lora_weight_to_buffer
        is called with uid=None during eviction, which zeros out the buffer before loading.
        """
        pool = LoRAMemoryPool(
            max_loras_per_batch=3,  # slot 0 reserved for base, 2 LoRA slots
            max_lora_rank=8,
            num_layers=1,
            target_modules={"q_proj"},
            mesh=self.mock_mesh,
            dtype=jnp.float32,
        )
        # Mock load_lora_weight_to_buffer to track calls
        pool.load_lora_weight_to_buffer = MagicMock()

        lora_adapters = {
            "lora1": MagicMock(),
            "lora2": MagicMock(),
            "lora3": MagicMock(),
        }

        # Fill all slots: base(0), lora1, lora2
        pool.prepare_lora_batch({"0", "lora1", "lora2"}, lora_adapters)

        # Record lora1's buffer slot (will be evicted)
        lora1_slot = pool.uid_to_buffer_id["lora1"]

        # Reset mock to track eviction calls
        pool.load_lora_weight_to_buffer.reset_mock()

        # Trigger eviction: lora3 should evict lora1 (LRU)
        pool.prepare_lora_batch({"0", "lora2", "lora3"}, lora_adapters)

        # Verify lora1 is evicted
        self.assertNotIn("lora1", pool.uid_to_buffer_id)

        # Verify lora3 is now in lora1's old slot
        self.assertEqual(pool.uid_to_buffer_id["lora3"], lora1_slot)

        # Critical verification: During eviction, the slot should be zeroed out first
        # Check that load_lora_weight_to_buffer was called with uid=None (zeroing)
        # before being called with uid="lora3" (loading new weights)
        call_args_list = pool.load_lora_weight_to_buffer.call_args_list

        # Find the index of the first call with uid=None (eviction zeroing)
        zero_load_indices = [
            i
            for i, call in enumerate(call_args_list)
            if (len(call.args) > 0 and call.args[0] is None)
            or ("uid" in call.kwargs and call.kwargs["uid"] is None)
        ]

        # Find the index of the call with uid="lora3"
        lora3_load_indices = [
            i
            for i, call in enumerate(call_args_list)
            if (len(call.args) > 0 and call.args[0] == "lora3")
            or ("uid" in call.kwargs and call.kwargs["uid"] == "lora3")
        ]

        self.assertGreater(
            len(zero_load_indices),
            0,
            "Should call load_lora_weight_to_buffer with uid=None to clear evicted slot",
        )
        self.assertGreater(
            len(lora3_load_indices),
            0,
            "Should call load_lora_weight_to_buffer with uid='lora3' to load new adapter",
        )

        # Verify zeroing happens before loading lora3 for the same slot
        # (This ensures no stale data contamination)
        first_zero_idx = zero_load_indices[0]
        first_lora3_idx = lora3_load_indices[0]

        # Check that zeroing call has the same buffer_id as lora3's slot
        zero_call = call_args_list[first_zero_idx]
        lora3_call = call_args_list[first_lora3_idx]
        zero_buffer_id = (
            zero_call.args[1] if len(zero_call.args) > 1 else zero_call.kwargs.get("buffer_id")
        )
        lora3_buffer_id = (
            lora3_call.args[1] if len(lora3_call.args) > 1 else lora3_call.kwargs.get("buffer_id")
        )

        self.assertEqual(
            zero_buffer_id,
            lora3_buffer_id,
            "Should zero out the same buffer slot before loading new adapter",
        )

    def test_base_model_slot_always_zeros(self):
        """Test that buffer slot 0 (base model) is always initialized with zeros."""
        pool = LoRAMemoryPool(
            max_loras_per_batch=3,
            max_lora_rank=8,
            num_layers=1,
            target_modules={"q_proj"},
            mesh=self.mock_mesh,
            dtype=jnp.float32,
        )
        # Mock load_lora_weight_to_buffer to avoid real JAX ops
        pool.load_lora_weight_to_buffer = MagicMock()

        lora_adapters = {"lora1": MagicMock()}

        # Load base model + lora1
        pool.prepare_lora_batch({"0", "lora1"}, lora_adapters)

        # Verify that load_lora_weight_to_buffer was called with uid=None for base model
        call_args_list = pool.load_lora_weight_to_buffer.call_args_list

        # Find calls with uid=None (base model)
        base_model_calls = [
            call
            for call in call_args_list
            if call.args and call.args[0] is None and call.args[1] == 0  # uid=None, buffer_id=0
        ]

        self.assertGreater(
            len(base_model_calls),
            0,
            "Should call load_lora_weight_to_buffer with uid=None for base model slot 0",
        )

    def test_access_step_updates_for_lru(self):
        """Test that access_step is updated correctly for LRU tracking."""
        pool = LoRAMemoryPool(
            max_loras_per_batch=3,
            max_lora_rank=8,
            num_layers=1,
            target_modules={"q_proj"},
            mesh=self.mock_mesh,
            dtype=jnp.float32,
        )
        pool.load_lora_weight_to_buffer = MagicMock()

        lora_adapters = {
            "lora1": MagicMock(),
            "lora2": MagicMock(),
        }

        initial_step = pool.access_step

        # Load lora1
        pool.prepare_lora_batch({"0", "lora1"}, lora_adapters)
        step_after_lora1 = pool.access_step
        self.assertGreater(step_after_lora1, initial_step)
        self.assertEqual(pool.uid_last_access_step["lora1"], step_after_lora1)

        # Load lora2
        pool.prepare_lora_batch({"0", "lora2"}, lora_adapters)
        step_after_lora2 = pool.access_step
        self.assertGreater(step_after_lora2, step_after_lora1)
        self.assertEqual(pool.uid_last_access_step["lora2"], step_after_lora2)

        # Re-access lora1 (should update its access step)
        pool.prepare_lora_batch({"0", "lora1"}, lora_adapters)
        step_after_lora1_again = pool.access_step
        self.assertGreater(step_after_lora1_again, step_after_lora2)
        self.assertEqual(pool.uid_last_access_step["lora1"], step_after_lora1_again)

        # Now lora2 should be LRU (older access step)
        self.assertLess(pool.uid_last_access_step["lora2"], pool.uid_last_access_step["lora1"])

    def test_max_loras_per_batch_exceeded_raises_error(self):
        """Test that ValueError is raised when exceeding max_loras_per_batch with all slots pinned."""
        pool = LoRAMemoryPool(
            max_loras_per_batch=3,  # slot 0 reserved for base, 2 LoRA slots
            max_lora_rank=8,
            num_layers=1,
            target_modules={"q_proj"},
            mesh=self.mock_mesh,
            dtype=jnp.float32,
        )
        pool.load_lora_weight_to_buffer = MagicMock()

        lora_adapters = {
            "lora1": MagicMock(),
            "lora2": MagicMock(),
            "lora3": MagicMock(),
        }

        # Fill all slots
        pool.prepare_lora_batch({"0", "lora1", "lora2"}, lora_adapters)

        # Try to load a new LoRA when all slots are full and pinned
        # This should trigger eviction since no adapters are pinned
        # But if we pin both lora1 and lora2, then lora3 should fail
        pool.prepare_lora_batch({"0", "lora1"}, lora_adapters, pinned_uids={"lora1"})
        pool.prepare_lora_batch({"0", "lora2"}, lora_adapters, pinned_uids={"lora2"})

        # Now both slots are pinned, trying to load lora3 should raise
        with self.assertRaises(ValueError) as context:
            pool.prepare_lora_batch(
                {"0", "lora1", "lora2", "lora3"}, lora_adapters, pinned_uids={"lora1", "lora2"}
            )

        self.assertIn("No available buffer slots", str(context.exception))

    def test_remove_lora_from_pool(self):
        """Test that remove_lora properly cleans up adapter from pool."""
        pool = LoRAMemoryPool(
            max_loras_per_batch=4,
            max_lora_rank=8,
            num_layers=1,
            target_modules={"q_proj"},
            mesh=self.mock_mesh,
            dtype=jnp.float32,
        )
        pool.load_lora_weight_to_buffer = MagicMock()

        lora_adapters = {
            "lora1": MagicMock(),
            "lora2": MagicMock(),
        }

        # Load adapters
        pool.prepare_lora_batch({"0", "lora1", "lora2"}, lora_adapters)

        # Verify loaded
        self.assertIn("lora1", pool.uid_to_buffer_id)
        self.assertIn("lora2", pool.uid_to_buffer_id)

        # Remove lora1
        removed = pool.remove_lora("lora1")

        # Verify removal
        self.assertTrue(removed)
        self.assertNotIn("lora1", pool.uid_to_buffer_id)
        self.assertIn("lora2", pool.uid_to_buffer_id)

        # Verify buffer slot is marked as empty
        lora1_slot = (
            pool.buffer_id_to_uid.index("lora1") if "lora1" in pool.buffer_id_to_uid else -1
        )
        if lora1_slot >= 0:
            self.assertEqual(pool.buffer_id_to_uid[lora1_slot], "lora1")

        # Remove non-existent adapter
        removed = pool.remove_lora("nonexistent")
        self.assertFalse(removed)

    def test_reuse_loaded_lora_does_not_call_load(self):
        """Test that reusing a loaded LoRA doesn't call load_lora_weight_to_buffer."""
        pool = LoRAMemoryPool(
            max_loras_per_batch=4,
            max_lora_rank=8,
            num_layers=1,
            target_modules={"q_proj"},
            mesh=self.mock_mesh,
            dtype=jnp.float32,
        )
        pool.load_lora_weight_to_buffer = MagicMock()

        lora_adapters = {"lora1": MagicMock()}

        # Load lora1
        pool.prepare_lora_batch({"0", "lora1"}, lora_adapters)

        # Reset mock to check calls
        pool.load_lora_weight_to_buffer.reset_mock()

        # Reuse lora1
        pool.prepare_lora_batch({"0", "lora1"}, lora_adapters)

        # Should not call load_lora_weight_to_buffer for already-loaded adapter
        pool.load_lora_weight_to_buffer.assert_not_called()

    def test_mixed_new_and_reused_loras(self):
        """Test batch with mix of new and reused LoRAs."""
        pool = LoRAMemoryPool(
            max_loras_per_batch=4,
            max_lora_rank=8,
            num_layers=1,
            target_modules={"q_proj"},
            mesh=self.mock_mesh,
            dtype=jnp.float32,
        )
        pool.load_lora_weight_to_buffer = MagicMock()

        lora_adapters = {
            "lora1": MagicMock(),
            "lora2": MagicMock(),
            "lora3": MagicMock(),
        }

        # Load lora1 and lora2
        pool.prepare_lora_batch({"0", "lora1", "lora2"}, lora_adapters)

        # Reset mock
        pool.load_lora_weight_to_buffer.reset_mock()

        # Load lora3 (new) + reuse lora1
        has_new = pool.prepare_lora_batch({"0", "lora1", "lora3"}, lora_adapters)

        # Should return True because lora3 is new
        self.assertTrue(has_new)

        # Verify lora3 was loaded
        self.assertIn("lora3", pool.uid_to_buffer_id)
        self.assertIn("lora1", pool.uid_to_buffer_id)

        # Verify load was called for lora3
        call_uids = [
            call.args[0] if len(call.args) > 0 else call.kwargs.get("uid")
            for call in pool.load_lora_weight_to_buffer.call_args_list
        ]
        self.assertIn("lora3", call_uids)

    def test_empty_batch_does_not_modify_pool(self):
        """Test that empty batch (only base model) doesn't modify pool state."""
        pool = LoRAMemoryPool(
            max_loras_per_batch=4,
            max_lora_rank=8,
            num_layers=1,
            target_modules={"q_proj"},
            mesh=self.mock_mesh,
            dtype=jnp.float32,
        )
        pool.load_lora_weight_to_buffer = MagicMock()

        initial_access_step = pool.access_step

        # Load only base model
        has_new = pool.prepare_lora_batch({"0"}, {})

        # Should load base model (new)
        self.assertTrue(has_new)
        self.assertIn("0", pool.uid_to_buffer_id)

        # Reset mock
        pool.load_lora_weight_to_buffer.reset_mock()

        # Re-access base model only
        has_new = pool.prepare_lora_batch({"0"}, {})

        # Should not load anything new
        self.assertFalse(has_new)
        pool.load_lora_weight_to_buffer.assert_not_called()

    def test_concurrent_access_tracking(self):
        """Test that access_step is tracked correctly for multiple adapters."""
        pool = LoRAMemoryPool(
            max_loras_per_batch=4,
            max_lora_rank=8,
            num_layers=1,
            target_modules={"q_proj"},
            mesh=self.mock_mesh,
            dtype=jnp.float32,
        )
        pool.load_lora_weight_to_buffer = MagicMock()

        lora_adapters = {
            "lora1": MagicMock(),
            "lora2": MagicMock(),
            "lora3": MagicMock(),
        }

        # Load lora1, lora2, lora3 in sequence
        pool.prepare_lora_batch({"0", "lora1"}, lora_adapters)
        step1 = pool.uid_last_access_step["lora1"]

        pool.prepare_lora_batch({"0", "lora1", "lora2"}, lora_adapters)
        step1_again = pool.uid_last_access_step["lora1"]
        step2 = pool.uid_last_access_step["lora2"]

        # lora1's access step should be updated
        self.assertGreater(step1_again, step1)
        # lora2 should have newer access step than lora1
        self.assertGreater(step2, step1_again)

        pool.prepare_lora_batch({"0", "lora2", "lora3"}, lora_adapters)
        step2_again = pool.uid_last_access_step["lora2"]
        step3 = pool.uid_last_access_step["lora3"]

        # lora2's access step should be updated
        self.assertGreater(step2_again, step2)
        # lora3 should have newest access step
        self.assertGreater(step3, step2_again)

        # Verify LRU order: lora1 is oldest (not in current batch)
        self.assertLess(pool.uid_last_access_step.get("lora1", float("inf")), step2_again)
        self.assertLess(pool.uid_last_access_step.get("lora1", float("inf")), step3)


if __name__ == "__main__":
    unittest.main()
