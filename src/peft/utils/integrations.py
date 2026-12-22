# Copyright 2023-present the HuggingFace Inc. team.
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

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal, Optional, Union

import torch
import transformers
from torch import nn

from ..import_utils import get_transformers_cache_name


_TORCH_WRAPPER_NAMES = {"_fsdp_wrapped_module", "_checkpoint_wrapped_module"}


class TpMeshDimRegistry:
    """Recognized mesh dimension names for tensor parallelism without a Transformers TP plan."""

    _names = frozenset({"tp"})

    @classmethod
    def register(cls, name: str) -> None:
        """Register a custom TP mesh dimension name before creating adapters."""
        cls._names = cls._names | {name}

    @classmethod
    def is_registered(cls, name: str) -> bool:
        """Whether a mesh dimension name identifies tensor parallelism."""
        return name in cls._names


@dataclass
class TpInfo:
    tp_plan: dict[str, str]
    device_mesh: torch.distributed.DeviceMesh
    tp_size: int


def is_dtensor(tensor: Any) -> bool:
    """Return whether `tensor` is a PyTorch DTensor without importing `torch.distributed.tensor`."""
    return isinstance(tensor, torch.Tensor) and getattr(tensor, "device_mesh", None) is not None


def has_dtensor_parameters(model: nn.Module) -> bool:
    """Return whether `model` contains any DTensor parameters."""
    return any(is_dtensor(param) for param in model.parameters())


def is_tp_or_ep_parameter(param: torch.Tensor, base_layer: Optional[nn.Module] = None) -> bool:
    """Return whether `param` is a DTensor sharded for tensor or expert parallelism rather than FSDP alone."""
    if not is_dtensor(param):
        return False

    # `DeviceMesh.mesh_dim_names` is a PyTorch DeviceMesh attribute, but can be `None` for unnamed meshes.
    mesh_dim_names = getattr(param.device_mesh, "mesh_dim_names", None) or ()
    if any(TpMeshDimRegistry.is_registered(name) or name == "ep" for name in mesh_dim_names):
        return True

    if base_layer is None:
        return False

    return getattr(base_layer, "_hf_tp_plan", None) is not None or getattr(base_layer, "_is_expert_parallel", False)


def uses_local_dtensor_weights(base_layer: nn.Module, param: torch.Tensor) -> bool:
    """Return whether Transformers' TP/EP wrapper runs `base_layer` with unwrapped local weight tensors."""
    if not is_dtensor(param):
        return False

    # Newer Transformers EP wrappers unwrap expert parameters locally without stamping `_hf_tp_plan` on `experts`.
    if getattr(base_layer, "_is_expert_parallel", False):
        return True

    from peft.import_utils import is_transformers_dtensor_tp

    tp_plan = getattr(base_layer, "_hf_tp_plan", None)
    if tp_plan is None or not is_transformers_dtensor_tp:
        return False

    from transformers.distributed.tensor_parallel import ALL_PARALLEL_STYLES

    return ALL_PARALLEL_STYLES[tp_plan].should_use_local_tensors(base_layer)


def dtensor_shard_like(dim: int, placement):
    """Build a `Shard` or `_StridedShard` placement on `dim` preserving the sharding style of `placement`."""
    from torch.distributed.tensor import Shard
    from torch.distributed.tensor.placement_types import _StridedShard

    if isinstance(placement, _StridedShard):
        return _StridedShard(dim, split_factor=placement.split_factor)

    return Shard(dim)


# Vendored from:
# https://github.com/huggingface/transformers/blob/4815a0a6a064214f2d8208c094464a5a6b76ca8d/src/transformers/distributed/sharding_utils.py#L321
def dtensor_from_local_like(local_tensor: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Wrap `local_tensor` as a DTensor mirroring `ref`'s mesh, placements, global shape and stride."""
    from torch.distributed.tensor import DTensor

    return DTensor.from_local(
        local_tensor.contiguous(),
        ref.device_mesh,
        ref.placements,
        run_check=False,
        shape=ref.shape,
        stride=tuple(ref.stride()),
    )


def dtensor_to_singleton_submesh(tensor: torch.Tensor, target_mesh: torch.distributed.DeviceMesh) -> torch.Tensor:
    """
    Rewrap a DTensor on a lower-dimensional submesh by dropping size-one mesh axes without moving data.

    During activation-checkpoint recomputation under combined meshes (e.g. a 2D `("efsdp", "ep")` mesh where
    `efsdp` has size 1), the recomputed base parameter can be exposed on the 1D `("ep",)` submesh while the stored
    adapter factors still live on the original 2D mesh. Dropping size-one axes aligns the mesh metadata without any
    collective communication or change to gradients, since both views address the same local shard.
    """
    from torch.distributed.tensor import DTensor

    source_mesh = tensor.device_mesh
    source_names = getattr(source_mesh, "mesh_dim_names", None)
    target_names = getattr(target_mesh, "mesh_dim_names", None)
    if not source_names or not target_names or any(name not in source_names for name in target_names):
        raise ValueError(
            f"Cannot project DTensor from mesh dimensions {source_names!r} onto {target_names!r}: both meshes must be "
            "named and every target dimension must exist in the source mesh. Ensure adapter factors and the base "
            "parameter share compatible named DeviceMeshes."
        )

    retained_dims = [source_names.index(name) for name in target_names]
    dropped_dims = [
        (source_names[dim], source_mesh.size(dim)) for dim in range(source_mesh.ndim) if dim not in retained_dims
    ]
    if source_mesh[target_names] != target_mesh or any(size != 1 for _, size in dropped_dims):
        raise ValueError(
            f"Cannot project DTensor from mesh {source_mesh} onto {target_mesh}: only size-1 mesh dimensions can be "
            f"dropped without redistribution, got dropped dimensions {dropped_dims}. This typically indicates an "
            "unsupported multi-rank mesh transition (for example, FSDP + EP with fsdp_size > 1)."
        )

    return DTensor.from_local(
        tensor.to_local(),
        target_mesh,
        [tensor.placements[dim] for dim in retained_dims],
        shape=tensor.shape,
        stride=tensor.stride(),
    )


def align_dtensor_low_rank_factors(
    target: torch.Tensor, lhs: torch.Tensor, rhs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Redistribute batched two-factor low-rank DTensor adapters `(lhs, rhs)` to match a 3D `target` DTensor.

    Intended for low-rank methods that represent a 3D weight update as a batched matrix product `lhs @ rhs` (such as
    LoRA targeting 3D MoE expert stacks). Expected shapes:
    - `target`: `(batch, rows, cols)` (e.g. `(experts, in_features, out_features)`)
    - `lhs`:    `(batch, rows, rank)` — shares `dim=0` (`batch`) and `dim=1` (`rows`) with `target`
    - `rhs`:    `(batch, rank, cols)` — shares `dim=0` (`batch`) and `dim=2` (`cols`) with `target`

    Neither factor is sharded along its contraction (`rank`) axis: a `target` column shard (`dim=2`) is replicated on
    `lhs` (whose dim 2 is `rank`), and a `target` row shard (`dim=1`) is replicated on `rhs` (whose dim 1 is `rank`).
    """
    from torch.distributed.tensor import Replicate, Shard
    from torch.distributed.tensor.placement_types import _StridedShard

    mesh = target.device_mesh
    if lhs.device_mesh != mesh:
        # During activation-checkpoint recomputation, `target` may be exposed on a submesh after a size-one axis is
        # dropped while the stored adapter factors still carry that singleton axis.
        lhs = dtensor_to_singleton_submesh(lhs, mesh)
        rhs = dtensor_to_singleton_submesh(rhs, mesh)

    def placements_replicating_dim(dim: int):
        return [
            Replicate() if isinstance(p, (Shard, _StridedShard)) and p.dim == dim else p for p in target.placements
        ]

    lhs = lhs.redistribute(mesh, placements_replicating_dim(2))
    rhs = rhs.redistribute(mesh, placements_replicating_dim(1))
    return lhs, rhs


def dtensor_to_local_matmul_operand(factor: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    """
    Convert one factor of a two-factor low-rank DTensor matmul (`lhs @ rhs`) to a local tensor for backward parity.

    When a local kernel computes `lhs_local @ rhs_local`, if `factor` is replicated along a mesh axis where `other` is
    sharded, each rank only computes the gradient contribution from its local shard of `other`. Marking those axes as
    `Partial()` tells DTensor autograd to sum the partial gradients across ranks during backward.
    """
    from torch.distributed.tensor import Partial, Replicate, Shard
    from torch.distributed.tensor.placement_types import _StridedShard

    grad_placements = [
        Partial() if isinstance(p, Replicate) and isinstance(q, (Shard, _StridedShard)) else p
        for p, q in zip(factor.placements, other.placements)
    ]
    return factor.to_local(grad_placements=grad_placements)


def check_deepspeed_zero3_enabled() -> bool:
    from transformers.integrations import is_deepspeed_zero3_enabled

    return is_deepspeed_zero3_enabled()


@contextmanager
def gather_params_ctx(
    param: Union[nn.Parameter, Iterable[nn.Parameter]],
    modifier_rank: Optional[int] = 0,
    fwd_module: Optional[torch.nn.Module] = None,
) -> Iterator[None]:
    """Call DeepSpeed GatheredParameters context manager if DeepSpeed is enabled, otherwise do nothing."""

    if not check_deepspeed_zero3_enabled():
        yield
        return

    import deepspeed

    with deepspeed.zero.GatheredParameters(param, modifier_rank=modifier_rank, fwd_module=fwd_module):
        yield
    return


def get_fsdp_modules(model: nn.Module) -> list[nn.Module]:
    """Return the FSDP2 modules in `model`, including `model` itself."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return []

    try:
        from torch.distributed.fsdp import FSDPModule
    except ImportError:
        # FSDP2 is public from torch 2.6 on
        return []

    return [module for module in model.modules() if isinstance(module, FSDPModule)]


def remove_torch_wrapper_names(name: str) -> str:
    """Remove the names of torch's FSDP and activation checkpointing wrappers from a module or parameter name.

    These wrappers add a level to the names in `named_modules()` and `named_parameters()`, at any depth of the model.
    `state_dict` keys need no clean up because the wrappers take care of it.
    """
    return ".".join(part for part in name.split(".") if part not in _TORCH_WRAPPER_NAMES)


def dequantize_module_weight(module: torch.nn.Module) -> torch.nn.Parameter:
    """
    Helper function to dequantize a quantized weight.

    This function should be extended if more quantization schemes are added to the library.

    If the weight is not quantized, it will be returned as is.
    """
    # TODO: Remove HQQ weight dequantization in PEFT v1.2.
    if hasattr(module, "W_q"):
        weight = module.dequantize()
        return weight
    elif type(module.weight).__module__.startswith("torchao."):
        # check for torchao without requiring any torchao imports
        weight = module.weight.dequantize()
        return weight

    weight = module.weight
    if not isinstance(weight, torch.nn.Parameter):
        if isinstance(weight, torch.Tensor):
            # this is an FSDP-specific edge case
            return weight  # type: ignore
        raise TypeError(f"Input weight should be of type nn.Parameter, got {type(weight)} instead")

    cls_name = weight.__class__.__name__
    if cls_name not in ("Params4bit", "Int8Params"):
        return weight

    quant_state = getattr(module, "state", None)
    device = weight.device
    is_cpu = device.type == torch.device("cpu").type
    weight = dequantize_bnb_weight(weight, state=quant_state)  # no-op if not bnb
    if is_cpu:
        # dequantize_bnb_weight for 8bit moves the device in-place, thus we need to move it back to CPU if necessary
        module.weight = module.weight.to(device)
    return weight


def dequantize_bnb_weight(weight: torch.nn.Parameter, state: Optional[Any] = None) -> torch.Tensor:
    """Helper function to dequantize 4bit or 8bit bnb weights."""
    import bitsandbytes as bnb

    cls_name = weight.__class__.__name__
    if cls_name == "Params4bit":
        dequantized = bnb.functional.dequantize_4bit(weight.data, weight.quant_state)
        return dequantized

    # 8bit case
    if state is None:
        raise ValueError(
            "No `state` was passed for bnb 8bit quantized weights. Please open an issue on the PEFT repository and "
            "report the error: https://github.com/huggingface/peft/issues"
        )

    if state.SCB is None:
        state.SCB = weight.SCB

    if hasattr(bnb.functional, "int8_vectorwise_dequant"):
        # Use bitsandbytes API if available (requires v0.45.0+)
        dequantized = bnb.functional.int8_vectorwise_dequant(weight.data, state.SCB.to(weight.data.device))
    else:
        # Multiply by (scale/127) to dequantize.
        dequantized = weight.data * state.SCB.to(weight.data.device).view(-1, 1) * 7.874015718698502e-3

    return dequantized


def get_bnb_param_type(param: torch.nn.Parameter) -> Literal[False, "4bit", "8bit"]:
    """Returns '4bit' or '8bit' if bitsandbytes parameter, else False"""
    if param.__class__.__name__ == "Params4bit":
        return "4bit"
    if param.__class__.__name__ == "Int8Params":
        return "8bit"
    return False


# adapted from:
# https://github.com/huggingface/transformers/blob/eab6c491d439e83d5e31c660df6f7e36592eb0a2/src/transformers/generation/utils.py#L1617-L1643
def get_layer_device_map(model: Any) -> dict[int, Union[int, str]]:
    """
    Derive the device map for the layers of the model.
    """
    # like accelerate's dispatch_model, run on CPU if the device map only contains CPU and disk
    main_device = next((d for d in model.hf_device_map.values() if d not in ["cpu", "disk"]), "cpu")

    execution_device_map = {
        name: main_device if device in ["cpu", "disk"] else device for name, device in model.hf_device_map.items()
    }

    if len(execution_device_map) == 1 and "" in execution_device_map:
        return {idx: execution_device_map[""] for idx in range(model.config.num_hidden_layers)}

    layer_device_map = {}
    for layer in execution_device_map:
        for idx in range(model.config.num_hidden_layers):
            if f".{idx}." in f"{layer}.":
                layer_device_map[idx] = execution_device_map[layer]
                break
    for idx in range(model.config.num_hidden_layers):
        if idx not in layer_device_map:
            raise RuntimeError(f"layer {idx} has not been mapped to a device.")
    return layer_device_map


# adapted from:
# https://github.com/huggingface/transformers/blob/eab6c491d439e83d5e31c660df6f7e36592eb0a2/src/transformers/cache_utils.py#L1159-L1179
def map_cache_to_layer_device_map(model: Any, cache: transformers.Cache) -> None:
    """
    Ensure that the key and value cache of the model are on the same device as their corresponding layers.
    """
    if not (isinstance(cache, transformers.Cache) and hasattr(model, "hf_device_map")):
        return

    if isinstance(cache, transformers.EncoderDecoderCache):
        map_cache_to_layer_device_map(model, cache.self_attention_cache)
        return

    layer_device_map = get_layer_device_map(model)
    for idx in range(model.config.num_hidden_layers):
        layer_device = layer_device_map[idx]
        layer = cache.layers[idx]
        layer.keys = layer.keys.to(layer_device)
        layer.values = layer.values.to(layer_device)


def check_cache_in_signature(method) -> bool:
    """Check whether a method explicitly accepts the Transformers cache argument.

    Note that for the longest time, the argument was called `past_key_values` but it was deprecated in
    https://github.com/huggingface/transformers/pull/50585 and is henceforth called `cache`. Therefore, the name is not
    hard-coded.
    """
    return get_transformers_cache_name() in inspect.signature(method).parameters


def is_activation_checkpointing(model: nn.Module, *, default: bool) -> bool:
    """Check if a Transformers model has using activation checkpointing.

    This used to be called `is_gradient_checkpointing` but Transformers deprecated it (will be removed in v6):

    - https://github.com/huggingface/transformers/pull/49248
    - https://github.com/huggingface/transformers/pull/50310
    """
    # TODO: remove once Transformers < v6 is no longer supported.
    sentinel = object()
    result = getattr(model, "is_activation_checkpointing", sentinel)
    if result is sentinel:
        result = getattr(model, "is_gradient_checkpointing", default)
    return result


def activation_checkpointing_enable(model, *args, **kwargs) -> None:
    """Enable activation checkpointing on a Transformers model.

    This used to be called `gradient_checkpointing_enable` but Transformers deprecated it (will be removed in v6):

    - https://github.com/huggingface/transformers/pull/49248
    - https://github.com/huggingface/transformers/pull/50310

    The same renaming applies to `gradient_checkpointing_disable` but it's not used in PEFT.
    """
    # TODO: remove once Transformers < v6 is no longer supported.
    meth = getattr(model, "activation_checkpointing_enable", model.gradient_checkpointing_enable)
    meth(*args, **kwargs)


##################################
# START: ADAPTED FROM ACCELERATE #
##################################
#
# Modified to support explicitly skipping layer initialization for faster switching between layer states
# (necessary for supporting `nn.MultiHeadAttention` adapters)


@contextmanager
def init_empty_weights(include_buffers: bool | None = None) -> Iterator[None]:
    # adapted from accelerate.big_modeling.py
    with _init_on_device(torch.device("meta"), include_buffers=include_buffers):
        yield


@contextmanager
def _init_on_device(device: torch.device, include_buffers: bool | None = None) -> Iterator[None]:
    # adapted from accelerate.big_modeling.py
    old_register_parameter = nn.Module.register_parameter
    old_register_buffer = nn.Module.register_buffer

    def register_empty_parameter(module, name, param):
        # This works because torch first initializes the parameters with torch.empty, thus not assigning any new memory.
        # Then the parameter is moved to meta device before reset_parameters() is called, which then operates on the
        # meta device, making any subsequent calls to initialization methods no-ops.
        old_register_parameter(module, name, param)
        if (param is not None) and (getattr(_init_on_device, "_skip", False) is not True):
            param_cls = type(module._parameters[name])
            kwargs = module._parameters[name].__dict__
            kwargs["requires_grad"] = param.requires_grad
            module._parameters[name] = param_cls(module._parameters[name].to(device), **kwargs)

    def register_empty_buffer(module, name, buffer, persistent=True):
        old_register_buffer(module, name, buffer, persistent=persistent)
        if buffer is not None:
            module._buffers[name] = module._buffers[name].to(device)

    # Patch tensor creation
    if include_buffers:
        tensor_constructors_to_patch = {
            torch_function_name: getattr(torch, torch_function_name)
            for torch_function_name in ["empty", "zeros", "ones", "full"]
        }
    else:
        tensor_constructors_to_patch = {}

    def patch_tensor_constructor(fn):
        def wrapper(*args, **kwargs):
            kwargs["device"] = device
            return fn(*args, **kwargs)

        return wrapper

    try:
        nn.Module.register_parameter = register_empty_parameter
        if include_buffers:
            nn.Module.register_buffer = register_empty_buffer
        for torch_function_name in tensor_constructors_to_patch.keys():
            setattr(torch, torch_function_name, patch_tensor_constructor(getattr(torch, torch_function_name)))
        yield
    finally:
        nn.Module.register_parameter = old_register_parameter
        if include_buffers:
            nn.Module.register_buffer = old_register_buffer
        for torch_function_name, old_torch_function in tensor_constructors_to_patch.items():
            setattr(torch, torch_function_name, old_torch_function)


@contextmanager
def _skip_init_on_device() -> Iterator[None]:
    # context manager to skip the _init_on_device context manager
    old_val = getattr(_init_on_device, "_skip", False)
    try:
        _init_on_device._skip = True
        yield
    finally:
        _init_on_device._skip = old_val


def skip_init_on_device(func: Callable) -> Callable:
    """
    Ignore the init_on_device context manager when calling the decorated function.

    This is a narrow use decorator that allows us to avoid initializing on meta device even when we're inside the
    init_empty_weights context.

    """

    # The need for this functionality arose when working on MultiheadAttention, where we have to call _restore_weights
    # repeatedly as parameters are overwritten and need to be re-registered. When using low_cpu_mem_usage=True, as
    # register_parameter is patched inside of the init_empty_weights context, this would result in those parameters
    # suddenly being moved to meta device. Using this decorator allows us to avoid this.
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with _skip_init_on_device():
            return func(*args, **kwargs)

    return wrapper


#######
# END #
#######
