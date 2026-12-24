# Copyright 2026-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import os
import platform
import warnings
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import packaging.version
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import transformers
from safetensors.torch import load_file as safe_load_file
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module
from transformers import AutoModelForCausalLM, Qwen3Config

from peft import (
    IA3Config,
    LoraConfig,
    PeftModel,
    PeftWarning,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from peft.import_utils import is_transformers_dtensor_tp
from peft.tuners.lora.layer import LoraLayer
from peft.utils import infer_device
from peft.utils.integrations import TpMeshDimRegistry, is_tp_or_ep_parameter, uses_local_dtensor_weights
from peft.utils.save_and_load import _gather_state_dict_for_save

from .test_custom_models import MLP
from .testing_utils import require_torch_multi_gpu, set_init_weights_false


@pytest.mark.skipif(platform.system() != "Linux", reason="Run distributed tests only on Linux")
@pytest.mark.skipif(not dist.is_available(), reason="These tests require torch.distributed")
@pytest.mark.skipif(
    packaging.version.parse(torch.__version__) < packaging.version.parse("2.6"), reason="FSDP2 requires torch >= 2.6"
)
class TestShardedBaseLayerShapes:
    """
    Check the shapes of LoRA adapters on layers with DTensor weights.

        * LoRA adapters injected after FSDP2 sharding need full-sized initialization and remain unsharded.
        * Transformers TP initializes full-sized adapters and then shards them using the base layer's TP plan. The loss
          and gradient tests compare this path against an unsharded reference.
        * PyTorch's parallelize_module() shards the base weights without setting a Transformers TP plan. The shape
          tests check that adapters use local dimensions for registered TP mesh names and full dimensions otherwise.
          PEFT does not apply Transformers TP hooks to these adapters.

    Note: Don't overly parametrize the tests, as each individual test case incurs an overhead from creating and
    destroying the process group. Instead, pass a list of test cases to `_run_worker`, which are all run within the
    same process group. These test cases should be able to run without affecting each other, e.g. via side effects.
    """

    @pytest.fixture
    def model_config(self):
        # Independent head dimensions keep attention valid with hidden widths not divisible by the TP size.
        return Qwen3Config(
            vocab_size=21,
            hidden_size=17,
            intermediate_size=33,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
        )

    @pytest.fixture
    def model_checkpoint(self, tmp_path, model_config):
        checkpoint = tmp_path / "model"
        AutoModelForCausalLM.from_config(model_config).save_pretrained(checkpoint)
        return checkpoint

    @staticmethod
    def _run_worker(rank, init_file, worker_fn, cases):
        # Transformers reads the rank from the environment when it builds its TP device map
        os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
        dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)
        try:
            # Note: Run cases in a loop instead of running separate parametrized tests to save the time for test setup
            # and teardown, which is signifcant. For this to work, the cases should be able to run without affecting one
            # another.
            if cases is None:
                cases = [[]]
            for args in cases:
                # ensure that rng is reset for each test case
                with torch.random.fork_rng(devices=[]):
                    try:
                        worker_fn(*args)
                    except Exception as exc:
                        exc.add_note(f"{worker_fn.__name__} parameters: {args!r}")
                        raise
        finally:
            dist.destroy_process_group()

    def _spawn(self, tmp_path, worker_fn, cases=None):
        # Each test owns its workers and rendezvous file, including under xdist; only its parameter cases share them.
        mp.spawn(self._run_worker, args=(str(tmp_path / "dist_init"), worker_fn, cases), nprocs=2, join=True)

    @staticmethod
    def fsdp2_lora_shapes_injected_after_sharding(model_id, mesh_shape, mesh_dim_names):
        """
        Check that LoRA adapters injected after FSDP2 sharding have the full shapes of the base weights and that the
        forward pass matches a reference model with unsharded weights.
        """
        # FSDP2 is public from torch 2.6 onwards.
        from torch.distributed.fsdp import fully_shard

        mesh = init_device_mesh("cpu", mesh_shape, mesh_dim_names=mesh_dim_names)

        reference = AutoModelForCausalLM.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id)
        for layer in model.model.layers:
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)

        target_modules = [
            "embed_tokens",
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
        # Inject after sharding to check shape inference from FSDP-managed base weights.
        torch.manual_seed(0)
        model = get_peft_model(model, LoraConfig(target_modules=target_modules, init_lora_weights=False))

        # Check that the LoRA adapters are not DTensors.
        # The adapters are injected after fully_shard, so they are not sharded and remain regular tensors.
        assert all(not isinstance(param, DTensor) for name, param in model.named_parameters() if "lora_" in name)

        torch.manual_seed(0)
        reference = get_peft_model(reference, LoraConfig(target_modules=target_modules, init_lora_weights=False))

        # Check that global shapes match the reference model, which is not sharded.
        shapes = {name: param.shape for name, param in model.named_parameters() if "lora_" in name}
        expected_shapes = {name: param.shape for name, param in reference.named_parameters() if "lora_" in name}
        assert shapes == expected_shapes

        input_ids = torch.tensor([[1, 2, 3, 4, 5]])
        with torch.no_grad():
            torch.testing.assert_close(model(input_ids=input_ids).logits, reference(input_ids=input_ids).logits)

    @staticmethod
    def fsdp2_lora_adapters_gradient_match(model_id, sync_after_gradient_accumulation):
        from transformers.distributed import DistributedConfig

        reference = AutoModelForCausalLM.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, distributed_config=DistributedConfig(fsdp_size=2))

        target_modules = ["embed_tokens", "q_proj"]

        # We use a different seed for every rank to test that broadcasting of the LoRA weights is working.
        torch.manual_seed(dist.get_rank())
        model = get_peft_model(model, LoraConfig(target_modules=target_modules, init_lora_weights=False))

        torch.manual_seed(0)
        reference = get_peft_model(reference, LoraConfig(target_modules=target_modules, init_lora_weights=False))

        adapters = {name: param for name, param in model.named_parameters() if "lora_" in name}

        batch = torch.tensor([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]])
        batches = [batch, batch + 1, batch + 2]
        num_batches = len(batches)

        for index, b in enumerate(batches):
            local_input = b[dist.get_rank() : dist.get_rank() + 1]
            output = model(input_ids=local_input, labels=local_input)
            expected = reference(input_ids=b, labels=b)

            # Check that the logits match the reference model for the local rank's input.
            torch.testing.assert_close(output.logits, expected.logits[dist.get_rank() : dist.get_rank() + 1])

            # Test that the no_sync context manager works correctly.
            if index < num_batches - 1 and sync_after_gradient_accumulation:
                no_sync_ctx = model.no_sync_adapter_gradients()
                grads_were_synced = False
            else:
                no_sync_ctx = nullcontext()
                grads_were_synced = True

            with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce:
                with no_sync_ctx:
                    output.loss.backward()
            if not grads_were_synced:
                reduce.assert_not_called()
            expected.loss.backward()

            for name, param in adapters.items():
                assert param.grad is not None, "Sharded model gradient is None for parameter: " + name
                assert reference.get_parameter(name).grad is not None, (
                    "Reference model gradient is None for parameter: " + name
                )
                if grads_were_synced:
                    torch.testing.assert_close(param.grad, reference.get_parameter(name).grad)

    @staticmethod
    def pytorch_tp_lora_adapter_shapes(model_config, mesh_dim_name, register_mesh_dim, embedding_style):
        """
        Check that LoRA adapters on layers with DTensor weights have the correct shapes when the base model is sharded
        with PyTorch's parallelize_module().
        """
        if register_mesh_dim:
            TpMeshDimRegistry.register(mesh_dim_name)

        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=(mesh_dim_name,))

        model = AutoModelForCausalLM.from_config(model_config)
        model = parallelize_module(
            model,
            mesh,
            {
                "model.embed_tokens": embedding_style(),
                "model.layers.0.self_attn.q_proj": ColwiseParallel(),
                "model.layers.0.self_attn.o_proj": RowwiseParallel(),
            },
        )
        model = get_peft_model(model, LoraConfig(target_modules=["embed_tokens", "q_proj", "o_proj"], r=4))

        for adapter in model.modules():
            if not isinstance(adapter, LoraLayer):
                continue
            base_layer = adapter.get_base_layer()
            assert isinstance(base_layer.weight, DTensor)
            # Here we are not using Transformers TP API, so the base layer should not have a TP plan.
            assert getattr(base_layer, "_hf_tp_plan", None) is None

            # Registered TP mesh names use local dimensions; other names use full dimensions.
            expected_shape = (
                base_layer.weight.to_local().shape
                if TpMeshDimRegistry.is_registered(mesh_dim_name)
                else base_layer.weight.shape
            )
            if adapter.lora_embedding_A:
                in_features, out_features = expected_shape
                weight_A = adapter.lora_embedding_A["default"]
                weight_B = adapter.lora_embedding_B["default"]
            else:
                out_features, in_features = expected_shape
                weight_A = adapter.lora_A["default"].weight
                weight_B = adapter.lora_B["default"].weight
            assert (adapter.in_features, adapter.out_features) == (in_features, out_features)
            assert weight_A.shape == (4, in_features)
            assert weight_B.shape == (out_features, 4)

    @staticmethod
    def transformers_tp_lora_loss_and_gradients_match(model_id, mesh_dim_names, embedding_plan):
        """
        Check that LoRA adapters on a model sharded with Transformers TP have the correct shapes and that the loss and
        gradients match a reference model with unsharded weights.
        """
        from transformers.distributed import DistributedConfig

        def full(tensor):
            return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor

        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=mesh_dim_names)

        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            distributed_config=DistributedConfig(tp_size=2, tp_plan={"model.embed_tokens": embedding_plan}),
            device_mesh=mesh,
        )

        # Nonzero factors exercise both adapters in the forward and backward passes.
        target_modules = ["embed_tokens", "q_proj", "k_proj", "v_proj", "o_proj", "lm_head"]
        torch.manual_seed(0)
        model = get_peft_model(model, LoraConfig(target_modules=target_modules, init_lora_weights=False))

        torch.manual_seed(0)
        reference = AutoModelForCausalLM.from_pretrained(model_id)
        reference = get_peft_model(reference, LoraConfig(target_modules=target_modules, init_lora_weights=False))

        expected_plans = {"colwise", "rowwise", embedding_plan}
        checked_plans = set()
        for module in model.modules():
            if not isinstance(module, LoraLayer):
                continue
            base_layer = module.get_base_layer()
            tp_plan = getattr(base_layer, "_hf_tp_plan", None)
            if tp_plan not in expected_plans:
                continue

            rank = module.r["default"]

            # Expected: hooks will shard the adapter weights after initialization.
            #   * in_features, out_features are the full dimensions
            #   * adapter weights are sharded along the same dimension as the base layer's weight
            if module.lora_embedding_A:
                in_features, out_features = base_layer.weight.shape
                weight_A = module.lora_embedding_A["default"]
                weight_B = module.lora_embedding_B["default"]
            else:
                out_features, in_features = base_layer.weight.shape
                adapter_A = module.lora_A["default"]
                adapter_B = module.lora_B["default"]
                weight_A, weight_B = adapter_A.weight, adapter_B.weight

                # adapter_A and adapter_B are linear layers and should have the same in/out features metadata
                # as the base layer weight's global shape.
                assert (adapter_A.in_features, adapter_A.out_features) == (in_features, rank)
                assert (adapter_B.in_features, adapter_B.out_features) == (rank, out_features)

            # The LoRA layer should have the same in/out features metadata as the base layer.
            assert (module.in_features, module.out_features) == (in_features, out_features)

            assert weight_A.shape == (rank, in_features)
            assert weight_B.shape == (out_features, rank)
            if tp_plan in ("rowwise", "embedding_rowwise"):
                sharded_weight, replicated_weight, dim = weight_A, weight_B, 1
            else:
                sharded_weight, replicated_weight, dim = weight_B, weight_A, 0
            assert isinstance(sharded_weight, DTensor)
            assert not isinstance(replicated_weight, DTensor)

            # Check that the sharded weight as the correct local shape for the current rank.
            expected_local = torch.chunk(torch.empty(sharded_weight.shape), dist.get_world_size(), dim=dim)[
                dist.get_rank()
            ].shape
            assert sharded_weight.to_local().shape == expected_local
            checked_plans.add(tp_plan)

        assert checked_plans == expected_plans

        lora_params = {name: param for name, param in model.named_parameters() if "lora_" in name}
        reference_params = {name: param for name, param in reference.named_parameters() if "lora_" in name}
        assert lora_params.keys() == reference_params.keys()

        # Check that the LoRA weights match the reference model after initialization.
        for name, param in lora_params.items():
            torch.testing.assert_close(full(param.detach()), reference_params[name].detach())

        input_ids = torch.tensor([[0, 1, reference.config.vocab_size // 2, reference.config.vocab_size - 1]])
        output = model(input_ids=input_ids, labels=input_ids)
        reference_output = reference(input_ids=input_ids, labels=input_ids)

        # Check that logits and losses match from the same forward pass.
        torch.testing.assert_close(full(output.logits), reference_output.logits)
        torch.testing.assert_close(full(output.loss), reference_output.loss)

        # Check that the gradients match.
        output.loss.backward()
        reference_output.loss.backward()
        for name, param in lora_params.items():
            torch.testing.assert_close(full(param.grad), reference_params[name].grad)

    @staticmethod
    def transformers_tp_replicated_weights_match(model_id, embedding_plan, init_lora_weights):
        """
        Check that LoRA adapters on a model sharded with Transformers TP have the same replicated weights on all ranks.
        """
        from transformers.distributed import DistributedConfig

        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("tp",))
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            distributed_config=DistributedConfig(tp_size=2, tp_plan={"model.embed_tokens": embedding_plan}),
            device_mesh=mesh,
        )
        # Identical seeds could hide a missing broadcast of replicated adapter weights.
        torch.manual_seed(dist.get_rank())
        model = get_peft_model(
            model,
            LoraConfig(target_modules=["embed_tokens", "q_proj", "o_proj"], init_lora_weights=init_lora_weights),
        )
        replicated_weights = {
            name: param
            for name, param in model.named_parameters()
            if "lora_" in name and not isinstance(param, DTensor)
        }
        # One replicated factor for each of the embedding, colwise, and rowwise adapters.
        assert len(replicated_weights) == 3
        for name, param in replicated_weights.items():
            weight = param.detach().contiguous()
            gathered = [torch.empty_like(weight) for _ in range(dist.get_world_size())]
            dist.all_gather(gathered, weight)
            for rank, other in enumerate(gathered):
                torch.testing.assert_close(weight, other, rtol=0, atol=0, msg=f"{name} differs from rank {rank}")

    def test_fsdp2_lora_shapes_injected_after_sharding(self, tmp_path, model_checkpoint):
        cases = [
            (model_checkpoint, (2,), None),
            (model_checkpoint, (2,), ("fsdp",)),
            (model_checkpoint, (2,), ("dp",)),
            (model_checkpoint, (1, 2), ("dp_replicate", "dp_shard")),
        ]
        self._spawn(tmp_path, self.fsdp2_lora_shapes_injected_after_sharding, cases)

    @pytest.mark.skipif(
        packaging.version.parse(transformers.__version__) < packaging.version.parse("5.19.0"),
        reason="Requires Transformers' is_distributed_loading_by_transformers flag",
    )
    @pytest.mark.skipif(
        packaging.version.parse(torch.__version__) < packaging.version.parse("2.8") or infer_device() != "cpu",
        reason="The Transformers distributed loader requires torch >= 2.8 and uses the detected device",
    )
    @pytest.mark.parametrize("sync_after_gradient_accumulation", [False, True])
    def test_fsdp2_lora_adapters_match(self, tmp_path, model_checkpoint, sync_after_gradient_accumulation):
        self._spawn(
            tmp_path, self.fsdp2_lora_adapters_gradient_match, [(model_checkpoint, sync_after_gradient_accumulation)]
        )

    def test_pytorch_tp_lora_adapter_shapes(self, tmp_path, model_config):
        # Run all unregistered-name checks before registration, which stays local to the spawned workers.
        cases = [
            (model_config, mesh_dim_name, register_mesh_dim, embedding_style)
            for mesh_dim_name, register_mesh_dim in [("tp", False), ("random_name", False), ("random_name", True)]
            for embedding_style in (RowwiseParallel, ColwiseParallel)
        ]
        self._spawn(tmp_path, self.pytorch_tp_lora_adapter_shapes, cases)

    @pytest.mark.skipif(
        packaging.version.parse(transformers.__version__) < packaging.version.parse("5.21.0"),
        reason="Embedding TP styles require transformers >= 5.21",
    )
    @pytest.mark.skipif(
        infer_device() != "cpu", reason="Transformers builds the TP mesh on the accelerator if there is one"
    )
    def test_transformers_tp_loss_and_gradients_match(self, tmp_path, model_checkpoint):
        cases = [
            (model_checkpoint, mesh_dim_names, embedding_plan)
            for mesh_dim_names in (None, ("tp",))
            for embedding_plan in ("embedding_rowwise", "embedding_colwise")
        ]
        self._spawn(tmp_path, self.transformers_tp_lora_loss_and_gradients_match, cases)

    @pytest.mark.skipif(
        packaging.version.parse(transformers.__version__) < packaging.version.parse("5.21.0"),
        reason="Embedding TP styles require transformers >= 5.21",
    )
    @pytest.mark.skipif(
        infer_device() != "cpu", reason="Transformers builds the TP mesh on the accelerator if there is one"
    )
    def test_transformers_tp_replicated_weights_match(self, tmp_path, model_checkpoint):
        cases = [
            (model_checkpoint, embedding_plan, init_lora_weights)
            for init_lora_weights in (True, False, "gaussian")
            for embedding_plan in ("embedding_rowwise", "embedding_colwise")
        ]
        self._spawn(tmp_path, self.transformers_tp_replicated_weights_match, cases)

    @staticmethod
    def fully_shard_lora_mha_preserves_parameter_identity():
        # LoRA MHA's _restore_weights() recreated parameters even when they were already registered, meaning that
        # separate module traversals could return different parameter objects. FSDP2 tracks those objects by identity,
        # and replacing them could prevent it from matching its tracked parameters to the module tree.
        from torch.distributed.fsdp import fully_shard

        mesh = init_device_mesh("cpu", (2,))
        model = nn.Sequential(nn.MultiheadAttention(8, 2))
        model = get_peft_model(model, LoraConfig(target_modules=["0"]))

        # FSDP2 matches parameters across traversals; restoring registered MHA weights must preserve their identities.
        fully_shard(model, mesh=mesh)
        sharded_params = dict(model.named_parameters())
        assert all(isinstance(param, DTensor) for param in sharded_params.values())
        assert not any(getattr(param, "_peft_fsdp_replicated", False) for param in sharded_params.values())

        model.state_dict()
        params_after = dict(model.named_parameters())
        assert params_after.keys() == sharded_params.keys()
        assert all(param is sharded_params[name] for name, param in params_after.items())

    def test_fully_shard_lora_mha_preserves_parameter_identity(self, tmp_path):
        self._spawn(tmp_path, self.fully_shard_lora_mha_preserves_parameter_identity)


def test_tp_mesh_dim_registry(monkeypatch):
    # Restore the registry after the test so custom names do not affect other tests.
    monkeypatch.setattr(TpMeshDimRegistry, "_names", TpMeshDimRegistry._names)
    assert TpMeshDimRegistry.is_registered("tp")
    assert not TpMeshDimRegistry.is_registered("model")
    assert not TpMeshDimRegistry.is_registered("fsdp")

    TpMeshDimRegistry.register("model")
    TpMeshDimRegistry.register("model")
    assert TpMeshDimRegistry.is_registered("model")
    assert TpMeshDimRegistry.is_registered("tp")
    assert not TpMeshDimRegistry.is_registered("fsdp")


class _ExpertWeights(nn.Module):
    def __init__(self, is_transposed, num_experts=4):
        super().__init__()
        self.is_transposed = is_transposed
        shape = (num_experts, 6, 8) if is_transposed else (num_experts, 8, 6)
        self.weight = nn.Parameter(torch.randn(shape))

    def forward(self, x):
        weight = self.weight
        if not self.is_transposed:
            weight = weight.transpose(-2, -1)
        return torch.bmm(x, weight)


class _ExpertParameterModel(nn.Module):
    """A single expert stack for placement cases the Transformers loader cannot select."""

    def __init__(self, is_transposed, num_experts=4):
        super().__init__()
        self.experts = _ExpertWeights(is_transposed, num_experts)

    def forward(self, x):
        return self.experts(x)


@pytest.mark.skipif(platform.system() != "Linux", reason="Run distributed tests only on Linux")
@pytest.mark.skipif(not dist.is_available(), reason="These tests require torch.distributed")
@pytest.mark.skipif(
    packaging.version.parse(torch.__version__) < packaging.version.parse("2.6"), reason="DTensor requires torch >= 2.6"
)
class TestExpertParameterParallelism:
    """
    Tests LoRA `target_parameters` on 3D MoE expert weights under tensor and expert parallelism (DTensor).

    What is tested:
    - Batched synthetic `_ExpertParameterModel` checks covering placement combinations that Qwen3-MoE's fixed
      Transformers TP/EP plan cannot select independently: both transposed and non-transposed 3D layouts, uneven expert
      counts (`num_experts=3`), 2D `(ep, tp)` meshes, differing per-rank RNG seeds at adapter init, and
      singleton-submesh recomputation transitions.
    - End-to-end tiny `Qwen3MoeForCausalLM` TP (`ep_size=1`) and TP + EP (`ep_size=2`) parity against an unsharded
      reference (forward, backward, gradient checkpointing, save/reload with `low_cpu_mem_usage=False/True`, merge).

    What is not tested here:
    - Multi-rank FSDP + EP (`fsdp_size > 1`), which is outside this support scope (#4161).
    - Multi-GPU CUDA tests are skipped unless >= 2 GPUs are available.
    """

    @staticmethod
    def _run_cases(rank, init_uri, world_size, worker_fn, cases):
        dist.init_process_group("gloo", init_method=init_uri, rank=rank, world_size=world_size)
        try:
            torch.set_num_threads(1)
            for kwargs in cases:
                with torch.random.fork_rng(devices=[]):
                    try:
                        worker_fn(rank=rank, **kwargs)
                    except Exception as exc:
                        exc.add_note(f"{worker_fn.__name__} kwargs: {kwargs!r}")
                        raise
        finally:
            dist.destroy_process_group()

    @classmethod
    def _spawn_cases(cls, tmp_path, world_size, worker_fn, cases):
        mp.spawn(
            cls._run_cases,
            args=((tmp_path / "dist_init").as_uri(), world_size, worker_fn, cases),
            nprocs=world_size,
            join=True,
        )

    @staticmethod
    def _check_synthetic_expert(
        *,
        rank,
        shard_dim,
        is_transposed,
        num_experts=4,
        mesh_shape=(2,),
        squeeze_mesh=False,
        per_rank_seed=False,
    ):
        torch.manual_seed(42)
        base = _ExpertParameterModel(is_transposed, num_experts)
        weight = base.experts.weight.detach().clone()
        reference_base = _ExpertParameterModel(is_transposed, num_experts)
        reference_base.experts.weight = nn.Parameter(weight.clone())

        shard_dims = shard_dim if isinstance(shard_dim, tuple) else (shard_dim,)
        mesh_names = ("efsdp", "ep") if squeeze_mesh else tuple("ep" if dim == 0 else "tp" for dim in shard_dims)
        mesh = init_device_mesh("cpu", mesh_shape, mesh_dim_names=mesh_names)
        placements = [Shard(dim) if dim is not None else Replicate() for dim in shard_dims]
        base.experts.weight = nn.Parameter(distribute_tensor(weight.clone(), mesh, placements))

        config = LoraConfig(r=2, lora_alpha=2, target_parameters=["experts.weight"], init_lora_weights=False)
        torch.manual_seed(7 + rank if per_rank_seed else 7)
        model = get_peft_model(base, config)

        if squeeze_mesh:
            # Model the recomputation view: FSDP has dropped its size-one axis from the base, but adapter storage
            # still uses the original mesh. Both views address the same local expert shard.
            wrapper = base.experts
            original = wrapper.get_param()
            wrapper.get_base_layer().weight = nn.Parameter(
                DTensor.from_local(
                    original.to_local(), mesh["ep"], [Shard(0)], shape=original.shape, stride=original.stride()
                ),
                requires_grad=False,
            )

        torch.manual_seed(7)
        reference = get_peft_model(reference_base, LoraConfig(**config.to_dict()))
        x = torch.randn(num_experts, 3, 6)
        input_dim = 1 if is_transposed else 2
        input_placements = [
            Shard(0) if dim == 0 else Shard(2) if dim == input_dim else Replicate() for dim in shard_dims
        ]
        input_mesh = mesh["ep"] if squeeze_mesh else mesh
        distributed_x = distribute_tensor(x, input_mesh, input_placements[1:] if squeeze_mesh else input_placements)

        actual = model(distributed_x).full_tensor()
        expected = reference(x)
        torch.testing.assert_close(actual, expected)

        actual.square().sum().backward()
        expected.square().sum().backward()

        actual_params = {name: param for name, param in model.named_parameters() if "lora_" in name}
        expected_params = {name: param for name, param in reference.named_parameters() if "lora_" in name}
        for name, param in actual_params.items():
            assert isinstance(param, DTensor)
            assert param.grad is not None
            torch.testing.assert_close(param.full_tensor(), expected_params[name])
            torch.testing.assert_close(param.grad.full_tensor(), expected_params[name].grad)

        # Distributed checkpoints keep the ordinary unsharded two-dimensional LoRA format.
        state = get_peft_model_state_dict(model)
        expected_state = get_peft_model_state_dict(reference)
        assert state.keys() == expected_state.keys()
        for name, value in state.items():
            assert not isinstance(value, DTensor)
            torch.testing.assert_close(value, expected_state[name])

        # Clear the factors so a no-op load cannot pass the forward comparison.
        state = {name: value.detach().clone() for name, value in state.items()}
        with torch.no_grad():
            for param in actual_params.values():
                param.zero_()
        set_peft_model_state_dict(model, state)
        torch.testing.assert_close(model(distributed_x).full_tensor(), expected)

    def test_expert_parameters_2rank(self, tmp_path):
        # Reuse one 2-rank process group across all 1D/singleton placement cases to avoid per-case spawn overhead.
        cases = [
            {"shard_dim": shard_dim, "is_transposed": is_transposed}
            for shard_dim in (None, 0, 1, 2)
            for is_transposed in (False, True)
        ] + [
            {"shard_dim": 0, "is_transposed": False, "num_experts": 3},
            {"shard_dim": 0, "is_transposed": True, "num_experts": 3},
            {"shard_dim": (0, 0), "is_transposed": False, "mesh_shape": (1, 2), "squeeze_mesh": True},
            {"shard_dim": (0, 0), "is_transposed": True, "mesh_shape": (1, 2), "squeeze_mesh": True},
            # Differing per-rank RNG seeds confirm distribute_tensor(src_data_rank=0) keeps rank 0 authoritative.
            {"shard_dim": 0, "is_transposed": True, "per_rank_seed": True},
        ]
        self._spawn_cases(tmp_path, world_size=2, worker_fn=self._check_synthetic_expert, cases=cases)

    def test_expert_parameters_4rank_2d_mesh(self, tmp_path):
        cases = [
            {"shard_dim": shard_dim, "is_transposed": is_transposed, "mesh_shape": (2, 2)}
            for shard_dim in ((0, 1), (0, 2))
            for is_transposed in (False, True)
        ]
        self._spawn_cases(tmp_path, world_size=4, worker_fn=self._check_synthetic_expert, cases=cases)

    @staticmethod
    def _check_local_proxy_checkpoint(*, rank):
        from torch.utils.checkpoint import checkpoint

        from peft.tuners.lora.layer import _LoraFactorsProxy

        torch.manual_seed(7)

        mesh = init_device_mesh("cpu", (1, 2), mesh_dim_names=("efsdp", "ep"))
        placements = [Shard(0), Shard(0)]
        weight = distribute_tensor(torch.randn(4, 6, 8), mesh, placements)
        lhs = nn.Parameter(distribute_tensor(torch.randn(4, 6, 2), mesh, placements))
        rhs = nn.Parameter(distribute_tensor(torch.randn(4, 2, 8), mesh, placements))
        x = torch.randn(2, 3, 6, requires_grad=True)

        # Reference gradients from a single uncheckpointed local bmm.
        expected = torch.bmm(x, weight.to_local() + 0.5 * torch.bmm(lhs.to_local(), rhs.to_local()))
        expected.square().sum().backward()
        expected_grads = [param.grad.full_tensor().clone() for param in (lhs, rhs)]
        lhs.grad = rhs.grad = x.grad = None

        calls = 0

        def forward(local_x):
            nonlocal calls
            # Simulate FSDP + activation checkpointing: the initial forward sees the 2D (efsdp=1, ep) mesh,
            # while recomputation exposes the same local shard on the 1D (ep,) submesh.
            tensors = (weight, lhs, rhs)
            if calls:
                tensors = tuple(
                    DTensor.from_local(t.to_local(), mesh["ep"], [Shard(0)], shape=t.shape, stride=t.stride())
                    for t in tensors
                )

            calls += 1
            base, left, right = tensors
            return torch.bmm(local_x, _LoraFactorsProxy(left, right, 0.5, local_tensor=True)(base))

        actual = checkpoint(forward, x, use_reentrant=False)
        torch.testing.assert_close(actual, expected)

        actual.square().sum().backward()
        assert calls == 2
        for param, expected_grad in zip((lhs, rhs), expected_grads):
            torch.testing.assert_close(param.grad.full_tensor(), expected_grad)

    def test_local_expert_proxy_checkpoint_mesh_transition(self, tmp_path):
        self._spawn_cases(tmp_path, world_size=2, worker_fn=self._check_local_proxy_checkpoint, cases=[{}])

    @staticmethod
    def _check_transformers(rank, init_uri, kwargs):
        """Compare a real tiny Qwen3-MoE loaded with TP/EP against the same unsharded checkpoint."""
        from transformers.distributed import DistributedConfig

        checkpoint = kwargs["checkpoint"]
        ep_size = kwargs["ep_size"]
        device_type = kwargs["device_type"]

        # Transformers chooses the CUDA device from LOCAL_RANK, independently of torch.cuda.set_device.
        os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
        if device_type == "cuda":
            torch.cuda.set_device(rank)
        dist.init_process_group(
            "nccl" if device_type == "cuda" else "gloo", init_method=init_uri, rank=rank, world_size=2
        )
        try:
            torch.set_num_threads(1)
            device = torch.device(device_type, rank) if device_type == "cuda" else torch.device("cpu")
            model_kwargs = {"dtype": torch.float32, "attn_implementation": "eager", "experts_implementation": "eager"}

            base = AutoModelForCausalLM.from_pretrained(
                checkpoint, distributed_config=DistributedConfig(tp_size=2, ep_size=ep_size), **model_kwargs
            )
            config = LoraConfig(
                r=2,
                lora_alpha=2,
                target_parameters=["experts.gate_up_proj", "experts.down_proj"],
                init_lora_weights=False,
            )
            torch.manual_seed(7)
            model = get_peft_model(base, config)

            reference_base = AutoModelForCausalLM.from_pretrained(checkpoint, **model_kwargs).to(device)
            torch.manual_seed(7)
            reference = get_peft_model(reference_base, LoraConfig(**config.to_dict()))

            ids = torch.tensor([[1, 2, 3, 4, 5, 6]], device=device)
            model.train()
            reference.train()

            # 1. Verify forward logits, loss, and adapter gradients match the unsharded reference.
            actual = model(input_ids=ids, labels=ids)
            expected = reference(input_ids=ids, labels=ids)
            torch.testing.assert_close(actual.logits, expected.logits, atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(actual.loss, expected.loss)

            actual.loss.backward()
            expected.loss.backward()
            reference_params = dict(reference.named_parameters())

            def assert_adapter_gradients_match():
                for name, param in model.named_parameters():
                    if "lora_" in name:
                        assert param.grad is not None
                        grad = param.grad.full_tensor() if isinstance(param.grad, DTensor) else param.grad
                        torch.testing.assert_close(grad, reference_params[name].grad, atol=2e-6, rtol=2e-5)

            assert_adapter_gradients_match()

            # 2. Under EP, verify gradient checkpointing recomputation produces identical logits and gradients.
            if ep_size > 1:
                model.zero_grad(set_to_none=True)
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                recomputed = model(input_ids=ids, labels=ids)
                torch.testing.assert_close(recomputed.logits, expected.logits, atol=2e-6, rtol=2e-5)
                recomputed.loss.backward()
                assert_adapter_gradients_match()
                model.gradient_checkpointing_disable()

            # 3. Verify distributed adapter state dicts save and reload in the ordinary unsharded layout.
            state, expected_state = get_peft_model_state_dict(model), get_peft_model_state_dict(reference)
            assert state.keys() == expected_state.keys()
            for name, value in state.items():
                assert not isinstance(value, DTensor)
                # Distributed checkpoints are gathered onto CPU; compare portable values, not devices.
                torch.testing.assert_close(value.cpu(), expected_state[name].cpu())

            adapter_dir = os.path.join(checkpoint, "adapter")
            model.save_pretrained(adapter_dir, is_main_process=rank == 0)
            dist.barrier()

            for low_cpu_mem_usage in (False, True):
                restored_base = AutoModelForCausalLM.from_pretrained(
                    checkpoint, distributed_config=DistributedConfig(tp_size=2, ep_size=ep_size), **model_kwargs
                )
                restored = PeftModel.from_pretrained(
                    restored_base,
                    adapter_dir,
                    adapter_name="restored",
                    is_trainable=True,
                    low_cpu_mem_usage=low_cpu_mem_usage,
                )
                torch.testing.assert_close(restored(input_ids=ids).logits, expected.logits, atol=2e-6, rtol=2e-5)

            # 4. Verify merging and unmerging into the sharded expert weights preserves outputs.
            model.merge_adapter()
            torch.testing.assert_close(model(input_ids=ids).logits, expected.logits, atol=2e-6, rtol=2e-5)
            model.unmerge_adapter()
            torch.testing.assert_close(model(input_ids=ids).logits, expected.logits, atol=2e-6, rtol=2e-5)
        finally:
            dist.destroy_process_group()

    @staticmethod
    def _save_base(path):
        from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

        torch.manual_seed(42)
        config = Qwen3MoeConfig(
            hidden_size=16,
            intermediate_size=32,
            moe_intermediate_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            num_experts=4,
            num_experts_per_tok=2,
            vocab_size=32,
        )
        Qwen3MoeForCausalLM(config).save_pretrained(path)

    @pytest.mark.skipif(
        packaging.version.parse(transformers.__version__) < packaging.version.parse("5.19"),
        reason="DistributedConfig expert parallelism requires transformers >= 5.19",
    )
    @pytest.mark.skipif(torch.cuda.is_available(), reason="The CPU loader test requires a CPU accelerator runtime")
    @pytest.mark.parametrize("ep_size", [1, 2], ids=["tp", "tp-ep"])
    def test_transformers_experts_cpu(self, tmp_path, ep_size):
        checkpoint = str(tmp_path / "base")
        self._save_base(checkpoint)
        mp.spawn(
            self._check_transformers,
            args=(
                (tmp_path / "dist_init").as_uri(),
                {"checkpoint": checkpoint, "ep_size": ep_size, "device_type": "cpu"},
            ),
            nprocs=2,
        )

    @pytest.mark.skipif(
        packaging.version.parse(transformers.__version__) < packaging.version.parse("5.19"),
        reason="DistributedConfig expert parallelism requires transformers >= 5.19",
    )
    @pytest.mark.multi_gpu_tests
    @require_torch_multi_gpu
    @pytest.mark.parametrize("ep_size", [1, 2], ids=["tp", "tp-ep"])
    def test_transformers_experts_cuda(self, tmp_path, ep_size):
        checkpoint = str(tmp_path / "base")
        self._save_base(checkpoint)
        mp.spawn(
            self._check_transformers,
            args=(
                (tmp_path / "dist_init").as_uri(),
                {"checkpoint": checkpoint, "ep_size": ep_size, "device_type": "cuda"},
            ),
            nprocs=2,
        )


def test_dtensor_expert_parallel_detection_helpers(monkeypatch):
    class _FakeMesh:
        def __init__(self, mesh_dim_names):
            self.mesh_dim_names = mesh_dim_names

    class _FakeDTensor(torch.Tensor):
        pass

    param = torch.zeros(2, 2).as_subclass(_FakeDTensor)
    param.device_mesh = _FakeMesh(("fsdp",))
    layer = nn.Linear(2, 2)

    assert not is_tp_or_ep_parameter(param, layer)
    assert not uses_local_dtensor_weights(layer, param)

    # Newer Transformers EP wrappers stamp `_is_expert_parallel` without setting `_hf_tp_plan`.
    layer._is_expert_parallel = True
    assert is_tp_or_ep_parameter(param, layer)
    assert uses_local_dtensor_weights(layer, param)

    # Custom registered TP mesh dimension names are recognized without a Transformers plan.
    layer._is_expert_parallel = False
    param.device_mesh = _FakeMesh(("custom_tp",))
    assert not is_tp_or_ep_parameter(param, layer)
    monkeypatch.setattr(TpMeshDimRegistry, "_names", TpMeshDimRegistry._names | {"custom_tp"})
    assert is_tp_or_ep_parameter(param, layer)


def test_gather_plain_state_dict_preserves_tensors():
    weight = torch.arange(12, dtype=torch.float32).reshape(3, 4).t().requires_grad_()
    extra_state = {"step": 1}
    result = _gather_state_dict_for_save({"weight": weight, "extra_state": extra_state})
    assert result["weight"] is weight
    assert result["weight"].requires_grad
    assert result["weight"].stride() == weight.stride()
    assert result["extra_state"] is extra_state


@pytest.mark.skipif(platform.system() != "Linux", reason="Run FSDP tests only on Linux")
@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Requires Gloo")
class TestFsdp2StateDict:
    @staticmethod
    def _save_load(rank, world_size, root, device_type, config_cls):
        from torch.distributed.fsdp import fully_shard

        torch.set_num_threads(1)
        device = torch.device(device_type, rank) if device_type != "cpu" else torch.device("cpu")
        if device_type != "cpu":
            torch.get_device_module(device_type).set_device(device)
        dist.init_process_group(
            dist.get_default_backend_for_device(device_type),
            init_method=Path(root, "rendezvous").as_uri(),
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=60),
        )
        try:
            torch.manual_seed(0)
            base = MLP().to(device).eval()
            kwargs = set_init_weights_false(config_cls, {"target_modules": ["lin0"], "modules_to_save": ["lin1"]})
            if config_cls == IA3Config:
                kwargs["feedforward_modules"] = []
            config = config_cls(**kwargs)
            model = get_peft_model(copy.deepcopy(base), config)
            model.add_adapter("selected", copy.deepcopy(config))
            model.set_adapter("selected")
            reference = copy.deepcopy(model).eval()
            mesh_shape = (world_size,) if world_size == 2 else (2, 2)
            mesh_names = ("shard",) if world_size == 2 else ("replicate", "shard")
            mesh = init_device_mesh(device_type, mesh_shape, mesh_dim_names=mesh_names)
            fully_shard(model.base_model.model.lin0, mesh=mesh)
            fully_shard(model, mesh=mesh)
            assert not getattr(model, "_tp_size", None)

            inputs = torch.arange(90, device=device).view(9, 10).float()
            optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, foreach=False)
            reference_optimizer = torch.optim.SGD(reference.parameters(), lr=1e-3, foreach=False)
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                reference_optimizer.zero_grad(set_to_none=True)
                actual_output = model(inputs)
                reference_output = reference(inputs)
                torch.testing.assert_close(actual_output, reference_output)
                actual_output.sum().backward()
                reference_output.sum().backward()
                reference_params = dict(reference.named_parameters())
                for name, param in model.named_parameters():
                    if not param.requires_grad:
                        continue
                    assert param.grad is not None, name
                    gradient = param.grad.full_tensor() if isinstance(param.grad, DTensor) else param.grad
                    torch.testing.assert_close(gradient, reference_params[name].grad)
                optimizer.step()
                reference_optimizer.step()
            expected = {
                key: value.clone()
                for key, value in get_peft_model_state_dict(reference, adapter_name="selected").items()
            }

            state_dict = model.state_dict(keep_vars=True)
            gathered = []
            full_tensor = DTensor.full_tensor

            def spy_full_tensor(tensor, *args, **kwargs):
                gathered.append(tensor)
                return full_tensor(tensor, *args, **kwargs)

            with pytest.MonkeyPatch.context() as monkeypatch:
                monkeypatch.setattr(DTensor, "full_tensor", spy_full_tensor)
                actual = get_peft_model_state_dict(model, state_dict=state_dict, adapter_name="selected")
            assert actual.keys() == expected.keys()
            unselected_ids = {id(value) for name, value in state_dict.items() if "selected" not in name.split(".")}
            assert len(gathered) == len(expected)
            assert not any(id(tensor) in unselected_ids for tensor in gathered)
            for key in expected:
                assert not isinstance(actual[key], DTensor)
                assert actual[key].device.type == "cpu"
                assert not actual[key].requires_grad
                assert actual[key].is_contiguous()
                torch.testing.assert_close(actual[key], expected[key].cpu())
            # Check serialization and restoration exactly against the gathered distributed weights.
            expected = {key: value.clone() for key, value in actual.items()}

            for safe_serialization in (True, False):
                destination = Path(root, "safe" if safe_serialization else "bin")
                model.save_pretrained(
                    destination,
                    selected_adapters=["selected"],
                    is_main_process=rank == 0,
                    safe_serialization=safe_serialization,
                )
                dist.barrier()
                adapter_path = destination / "selected"
                saved = (
                    safe_load_file(adapter_path / "adapter_model.safetensors")
                    if safe_serialization
                    else torch.load(adapter_path / "adapter_model.bin", weights_only=True, map_location="cpu")
                )
                assert saved.keys() == expected.keys()
                for key in expected:
                    assert not isinstance(saved[key], DTensor)
                    torch.testing.assert_close(saved[key], expected[key].cpu(), rtol=0, atol=0)
                reloaded = PeftModel.from_pretrained(copy.deepcopy(base), adapter_path).to(device).eval()
                inputs = torch.arange(90, device=device).view(9, 10).float()
                with torch.no_grad():
                    torch.testing.assert_close(reloaded(inputs), reference(inputs))
                    # Direct restoration into DTensors requires Transformers' DTensor loading support.
                    if not is_transformers_dtensor_tp:
                        continue
                    # Make restoring into distributed parameters observable, rather than reloading unchanged weights.
                    for name, param in model.named_parameters():
                        if "selected" in name.split("."):
                            param.to_local().zero_()
                set_peft_model_state_dict(model, saved, adapter_name="selected")
                restored = get_peft_model_state_dict(model, adapter_name="selected")
                for key in expected:
                    torch.testing.assert_close(restored[key], expected[key].cpu(), rtol=0, atol=0)
        finally:
            dist.destroy_process_group()

    @pytest.mark.parametrize("world_size", [2, 4])
    # LoRA and IA3 cover additive low-rank and multiplicative parameters; the FSDP method matrix covers other configs.
    @pytest.mark.parametrize("config_cls", [LoraConfig, IA3Config])
    def test_save_load_without_tp_metadata(self, world_size, config_cls, tmp_path):
        # Regression for #3802, including HSDP on a 2x2 CPU mesh and both checkpoint formats.
        mp.spawn(
            self._save_load,
            args=(world_size, str(tmp_path), "cpu", config_cls),
            nprocs=world_size,
            join=True,
        )


def _zero_embedding_check_fsdp2_worker(rank, init_file):
    # Two ranks train a tiny model whose embedding rows 5 and 6 are zero, with the embedding weight sharded by FSDP2.
    # Only rank 0 gets a batch containing these tokens, so only rank 0 may warn, and neither rank may hang waiting for
    # the other, since the check does no communication.
    from torch.distributed.fsdp import fully_shard

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)
    try:
        torch.manual_seed(0)
        config = Qwen3Config(
            vocab_size=21,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
        )
        model = AutoModelForCausalLM.from_config(config)
        with torch.no_grad():
            model.get_input_embeddings().weight[[5, 6]] = 0
        # "raise" would stop only one rank and leave the other waiting in a collective, so test "warn"
        model = get_peft_model(model, LoraConfig(target_modules=["q_proj"]), runtime_checks="warn")
        mesh = init_device_mesh("cpu", (2,))
        for layer in model.base_model.model.model.layers:
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)
        # the hook only sees the embedding output, the weight itself is sharded
        assert isinstance(model.get_input_embeddings().weight, DTensor)
        model.train()

        # each rank only checks its own batch, so only rank 0 sees the zero rows
        input_ids = torch.tensor([[1, 5, 6, 7]]) if rank == 0 else torch.tensor([[1, 2, 3, 4]])
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            model(input_ids=input_ids, labels=input_ids).loss.backward()
        messages = [str(w.message) for w in record if issubclass(w.category, PeftWarning)]
        if rank == 0:
            assert len(messages) == 1
            assert "token ids [5, 6]" in messages[0]
        else:
            assert not messages
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(platform.system() != "Linux", reason="Run distributed tests only on Linux")
@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Requires Gloo")
@pytest.mark.skipif(
    packaging.version.parse(torch.__version__) < packaging.version.parse("2.6"), reason="FSDP2 requires torch >= 2.6"
)
def test_zero_embedding_check_with_fsdp2(tmp_path):
    # The zero embedding check from get_peft_model must work with sharded weights and without communication, see #4130.
    mp.spawn(_zero_embedding_check_fsdp2_worker, args=(str(tmp_path / "dist_init"),), nprocs=2, join=True)
