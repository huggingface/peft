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

import copy
import os
import re
import warnings
from collections import namedtuple
from typing import Literal, Optional

import huggingface_hub
import torch
from huggingface_hub import file_exists, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
from safetensors import SafetensorError
from safetensors.torch import load_file as safe_load_file
from transformers.utils import http_user_agent

from peft.import_utils import is_transformers_dtensor_tp
from peft.mapping import PEFT_TYPE_TO_TUNER_MAPPING

from .constants import INCLUDE_LINEAR_LAYERS_SHORTHAND
from .integrations import TpInfo, dtensor_from_local_like, remove_torch_wrapper_names
from .other import (
    EMBEDDING_LAYER_NAMES,
    SAFETENSORS_WEIGHTS_NAME,
    WEIGHTS_NAME,
    AuxiliaryTrainingWrapper,
    check_file_exists_on_hf_hub,
    infer_device,
    match_target_against_key,
)
from .peft_types import PeftType
from .warning import PeftWarning


def _validate_lora_adapter_state_dict(
    state_dict: dict[str, torch.Tensor],
    adapter_name: str = "default",
) -> None:
    """Warn during saving a LoRA adapter state dict whose ``lora_A`` / ``lora_B`` tensors look unsharded.

    A correctly-saved LoRA adapter has ``lora_A`` of shape ``(rank, in_dim)`` and ``lora_B`` of shape ``(out_dim,
    rank)`` - both 2-D and non-empty. If any such tensor is 1-D or has a zero-sized dimension, it typically indicates a
    partitioned-parameter export under DeepSpeed ZeRO-3 / FSDP that did not gather model shards before
    ``save_pretrained``. The artifact looks structurally valid (filenames + ``adapter_config.json`` present), but
    downstream loaders fail due to the tensor being incomplete.

    Raise a warning so the failure surfaces at write time, with an actionable hint, instead of corrupting the artifact
    and deferring the crash to whatever later loads it. Only the ``lora_A`` / ``lora_B`` keys are inspected;
    legitimately 1-D parameters such as DoRA's ``lora_magnitude_vector`` and AdaLoRA's ``lora_E`` are not affected.

    Args:
        state_dict: LoRA-only state dict that will be written to disk.
        adapter_name: Adapter name being saved, used in the error message only.

    Warns:
        PeftWarning: When at least one ``lora_A`` / ``lora_B`` tensor is empty or has fewer than 2 dimensions.
    """
    bad: list[tuple[str, tuple[int, ...]]] = []
    for name, tensor in state_dict.items():
        if not isinstance(tensor, torch.Tensor):
            continue
        if not (
            ".lora_A." in name or ".lora_B." in name or ".lora_embedding_A." in name or ".lora_embedding_B." in name
        ):
            continue
        if ".weight" not in name:
            continue
        shape = tuple(tensor.shape)
        if len(shape) < 2 or any(d == 0 for d in shape):
            bad.append((name, shape))

    if not bad:
        return

    preview = ", ".join(f"{n}:{s}" for n, s in bad[:3])
    suffix = f" (+{len(bad) - 3} more)" if len(bad) > 3 else ""
    warnings.warn(
        f"Adapter {adapter_name!r}: {len(bad)} LoRA tensor(s) have invalid shape: "
        f"{preview}{suffix}. A 1-D or zero-sized lora_A / lora_B tensor indicates that DeepSpeed ZeRO-3 / FSDP shards "
        "were not gathered before save_pretrained() and are therefore incomplete. "
        "Wrap the save in deepspeed.zero.GatheredParameters([...], modifier_rank=None) for "
        "ZeRO-3, or torch.distributed.fsdp.FullyShardedDataParallel.summon_full_params(model) for FSDP, before "
        "calling save_pretrained().",
        PeftWarning,
    )


def has_valid_embedding_base_layer(layer):
    """Check if the layer has an embedding base layer"""
    return hasattr(layer, "base_layer") and isinstance(layer.base_layer, (torch.nn.Linear, torch.nn.Embedding))


def get_embedding_layer_name(model, layer, is_embedding_in_target_modules) -> str | None:
    """Get the name of the embedding module for a given layer."""
    for name, module in model.named_modules():
        if (not is_embedding_in_target_modules and module == layer) or module == getattr(layer, "base_layer", None):
            return name
    return None


def _get_tp_info(model) -> TpInfo | None:
    """
    Collect TP info from lora modules that have _tp_info set.

    DEPRECATED: This is only used for the legacy, pre-DTensor TP integration. It returns `None` under the DTensor TP
    integration.
    """
    tp_plan, device_mesh, tp_size = {}, None, None
    # We check if there is a TP plan, otherwise it is not worth looping over the modules for nothing.
    if getattr(model, "_tp_plan", None) is None:
        return None
    for module in model.modules():
        if hasattr(module, "_tp_info"):
            tp_plan.update(module._tp_info.tp_plan)
            device_mesh = module._tp_info.device_mesh
            tp_size = module._tp_info.tp_size
    if tp_plan:
        return TpInfo(tp_plan=tp_plan, device_mesh=device_mesh, tp_size=tp_size)
    return None


def _filter_state_dict_for_adapter_name(
    state_dict: dict[str, torch.Tensor],
    unwanted_adapter_names: list[str],
    model: torch.nn.Module,
) -> dict[str, torch.Tensor]:
    """Filter the state dict to remove keys that correspond to the unwanted adapter.

    A key is dropped if it ends with an unwanted adapter name, or if the segment immediately after a tuner prefix (e.g.
    `lora_A`, `lora_B`, `ia3_l`) is an unwanted adapter name. Both checks are needed: the suffix check covers
    adapter-keyed entries whose container is not a parameter or buffer, thus not part of the structural prefixes (the
    SHiRA indices live in a plain dict on the layer), while the positional check avoids dropping the selected adapter's
    tensors when an unwanted adapter's *name* happens to equal a base-model module path segment (e.g. an adapter called
    "mlp"). Keys outside any tuner prefix are kept unless they end with an unwanted adapter name; auxiliary modules
    such as `modules_to_save` are resolved per adapter downstream.
    """
    # avoid circular import
    from peft.tuners.tuners_utils import _get_tuner_state_dict_key_prefixes

    prefixes = _get_tuner_state_dict_key_prefixes(model)
    unwanted = set(unwanted_adapter_names)

    filtered_state_dict = {}
    for key, value in state_dict.items():
        if any(key.endswith(f".{adapter_name}") for adapter_name in unwanted):
            continue

        keep = True
        for prefix in prefixes:
            prefix = prefix + "."
            if not key.startswith(prefix):
                continue

            suffix = key[len(prefix) :]
            adapter_name = suffix.partition(".")[0]
            if adapter_name in unwanted:
                keep = False
                break

        if keep:
            filtered_state_dict[key] = value

    return filtered_state_dict


def _gather_state_dict_for_save(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Gather DTensors into full CPU tensors. All participating ranks must call this function."""
    # Adapted from transformers.distributed.tensor_parallel.gather_state_dict_for_save, without unused TP arguments.
    # Vendored so FSDP2 saving also works with Transformers versions that predate DTensor TP.
    # https://github.com/huggingface/transformers/blob/144ecf007b8b4f2910da104c84a79801db6985a6/src/transformers/distributed/tensor_parallel.py#L749-L767
    from torch.distributed.tensor import DTensor

    # Ordinary state dicts retain their tensors' device, layout and autograd behavior.
    if not any(isinstance(tensor, DTensor) for tensor in state_dict.values()):
        return state_dict

    gathered = {}
    for key, tensor in state_dict.items():
        if isinstance(tensor, torch.Tensor):
            if isinstance(tensor, DTensor):
                tensor = tensor.full_tensor()
            gathered[key] = tensor.detach().cpu().contiguous()
        else:
            gathered[key] = tensor
    return gathered


def _shares_weight(tensor: torch.Tensor, weight: torch.Tensor) -> bool:
    # DTensor does not implement is_set_to. Check the underlying local storage instead.
    if hasattr(tensor, "to_local") != hasattr(weight, "to_local"):
        return False
    if hasattr(weight, "to_local"):
        return (
            tensor.device_mesh == weight.device_mesh
            and tensor.placements == weight.placements
            and tensor.shape == weight.shape
            and tensor.to_local().is_set_to(weight.to_local())
        )
    return tensor.is_set_to(weight)


def _copy_module_for_unmerge(module: torch.nn.Module | None, memo: dict) -> torch.nn.Module | None:
    """Copy a module tree so that calling `unmerge()` on the copy leaves the original untouched.

    Parameters are deep copied and buffers cloned. Passing the same `memo` for several modules keeps tied parameters
    tied between the copies. Container attributes such as `merged_adapters` or tuner caches are shallow copied, so the
    copy can pop from them, but tensors inside them are shared and must not be modified in place. Other attributes are
    shared by reference.

    `copy.deepcopy` of the module itself is not used: FSDP2 forbids it, and copying hooks can pull in the whole parent
    model. The copy is created without running the class constructor and starts with empty hook registries.
    """
    if module is None or id(module) in memo:
        return memo.get(id(module))
    replica = object.__new__(type(module))
    torch.nn.Module.__init__(replica)
    memo[id(module)] = replica
    for name, value in vars(module).items():
        if name not in vars(replica):
            vars(replica)[name] = value.copy() if isinstance(value, (dict, list, set)) else value
    replica.training = module.training
    replica._modules = {name: _copy_module_for_unmerge(child, memo) for name, child in module._modules.items()}
    replica._parameters = copy.deepcopy(module._parameters, memo)
    replica._buffers = {name: b.detach().clone() if b is not None else None for name, b in module._buffers.items()}
    return replica


@torch.no_grad()
def _unmerge_embeddings_for_save(
    model: torch.nn.Module, layers: dict[str, torch.nn.Module], state_dict: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    # Unmerging the live layers and merging them again would round the weights differently, consume tuner caches,
    # and leave the model half merged if a tuner raises. Unmerge copies instead.
    memo = {}
    # Undo the standard merge_adapter traversal in reverse. Arbitrary manual or interleaved cross-layer merges cannot
    # be reconstructed from the per-layer adapter lists.
    merged = {id(layer) for layer in layers.values() if getattr(layer, "merged", False)}
    ordered = [module for module in model.modules() if id(module) in merged]
    for layer in reversed(ordered):
        _copy_module_for_unmerge(layer, memo).unmerge()

    # A tied output head may share a merged weight without having merged its own adapter.
    originals = {id(layer.weight): memo[id(layer)].weight.detach() for layer in ordered}
    recovered = {}
    for key, layer in layers.items():
        if id(layer.weight) in originals:
            recovered[key] = originals[id(layer.weight)]
        # Merging can also update the base bias, e.g. LoRA with lora_bias=True.
        bias_key = key.removesuffix("weight") + "bias"
        if id(layer) in merged and bias_key in state_dict and _shares_weight(state_dict[bias_key], layer.bias):
            recovered[bias_key] = memo[id(layer)].bias.detach()
    return recovered


def get_peft_model_state_dict(
    model,
    state_dict=None,
    adapter_name: str = "default",
    unwrap_compiled: bool = False,
    save_embedding_layers: bool | Literal["auto"] = "auto",
):
    """
    Get the state dict of the given adapter of the PEFT model.

    This only includes the PEFT parameters, not the parameters of the base model. Thus the returned `state_dict` is
    generally small compared to the full model size. To retrieve the full `state_dict`, just call `model.state_dict()`.

    If the selected entries contain distributed tensors (e.g. FSDP2 or DTensor TP), all participating ranks must call
    this function: gathering those entries into full tensors is a collective. Unselected base model weights remain
    sharded.

    Note that the adapter name is removed from the `state_dict`, as this is just an arbitrary name that can be changed
    when loading the adapter. So e.g. if the adapter name is `'default'` and the original key is
    `'model.q_proj.lora_A.default.weight'`, the returned key will be `'model.q_proj.lora_A.weight'`. Use this function
    in conjunction with [`set_peft_model_state_dict`] to take care of the adapter name when loading weights.

    Args:
        model ([`PeftModel`]): The Peft model. When using torch.nn.DistributedDataParallel, DeepSpeed or FSDP,
            the model should be the underlying model/unwrapped model (i.e. model.module).
        state_dict (`dict`, *optional*, defaults to `None`):
            The state dict of the model. If not provided, the state dict of the passed model will be used.
        adapter_name (`str`, *optional*, defaults to `"default"`):
            The name of the adapter whose state dict should be returned.
        unwrap_compiled (`bool`, *optional*, defaults to `False`):
            Whether to unwrap the model if torch.compile was used.
        save_embedding_layers (`Union[bool, str]`, , *optional*, defaults to `auto`):
            If `True`, save the embedding layers in addition to adapter weights. If `auto`, checks the common embedding
            layers `peft.utils.other.EMBEDDING_LAYER_NAMES` in config's `target_modules` when available. Based on it
            sets the boolean flag. This only works for 🤗 transformers models.

    """
    if unwrap_compiled:
        model = getattr(model, "_orig_mod", model)

    config = model.peft_config[adapter_name]
    # Only validate shapes for state dicts we infer ourselves. When the caller passes an explicit `state_dict` we have
    # no guarantee about its provenance (e.g. a manually post-processed export), so we must not second-guess it.
    state_dict_was_inferred = state_dict is None
    if state_dict is None:
        state_dict = model.state_dict()

    # FILTER FOR ADAPTER NAME
    unwanted_adapter_names = [name for name in model.peft_config if name != adapter_name]
    if not config.is_prompt_learning:
        # Prompt learning methods don't support multiple adapters and hence don't have the adapter name in the Parameter
        # name.
        state_dict_filtered_for_adapter_name = _filter_state_dict_for_adapter_name(
            state_dict, unwanted_adapter_names, model
        )
        if len(state_dict_filtered_for_adapter_name) > 0:
            # If, after filtering the state dict for the adapter name, we end up with an empty state dict, it means that
            # the adapter weights are not stored with the adapter name as suffix. This can happen e.g. for adaption
            # prompt (which is not a prompt learning method).
            state_dict = state_dict_filtered_for_adapter_name

    # If model was sharded with TP, gather full tensors for saving
    tp_info = _get_tp_info(model)
    if tp_info is not None:
        # Legacy, pre-DTensor TP integration: `gather_state_dict_for_save` needs the tp_plan/device_mesh/tp_size
        # collected from the `_tp_info` markers to know how each adapter weight was sharded.
        from transformers.integrations.tensor_parallel import gather_state_dict_for_save

        from peft.peft_model import PeftModel

        # If the keys in the state dict start with the prefix, we need to add the prefix to the keys in the tp plan as
        # well.
        prefix = (
            "base_model."
            if isinstance(model, PeftModel) and model.active_peft_config.is_prompt_learning
            else "base_model.model."
        )
        keys_starting_with_prefix = all(k.startswith(prefix) for k in state_dict)
        tp_plan = tp_info.tp_plan
        if keys_starting_with_prefix:
            tp_plan = {f"{prefix}{k}": v for k, v in tp_plan.items()}
        state_dict = gather_state_dict_for_save(state_dict, tp_plan, tp_info.device_mesh, tp_info.tp_size)

    # TUNER SPECIFIC CODE
    if config.peft_type not in PEFT_TYPE_TO_TUNER_MAPPING:
        raise ValueError(f"Unknown PEFT type passed: {config.peft_type}")

    # The logic of which entries of the state_dict belong to the given adapter is method-specific and thus delegated
    # to the tuner class, see BaseTuner._get_adapter_state_dict and BasePromptEncoder._get_adapter_state_dict for the
    # default implementations.
    tuner_cls = PEFT_TYPE_TO_TUNER_MAPPING[config.peft_type]
    to_return = tuner_cls._get_adapter_state_dict(
        model=model,
        config=config,
        adapter_name=adapter_name,
        state_dict=state_dict,
        unwanted_adapter_names=unwanted_adapter_names,
    )

    # ADDITIONAL TRAINING MODULES / MODULES_TO_SAVE
    for name, module in model.named_modules():
        if isinstance(module, AuxiliaryTrainingWrapper):
            name = remove_torch_wrapper_names(name)
            # Compute the module-relative state dict to make it easier for the adapter to fetch the appropriate
            # keys that the module thinks need to be saved. We cannot rely on `.state_dict()` internally of the
            # module since accelerators like DeepSpeed require special handling which is done for the model
            # state dict from above but most likely not in the module itself. See #2450.
            module_state_dict = {
                k.removeprefix(f"{name}."): v for k, v in state_dict.items() if k.startswith(f"{name}.")
            }
            to_return.update(
                {f"{name}.{k}": v for k, v in module.adapter_state_dict(adapter_name, module_state_dict).items()}
            )

    # DEAL WITH EMBEDDINGS
    #
    # save_embedding_layer="auto" needs to check the following logic:
    #
    # - when vocab size was NOT changed, embeddings should be saved only when targeted
    # but not when
    # - using PeftType.TRAINABLE_TOKENS
    # - LoRA using trainable_token_indices (since their goal is to space-efficient)
    # but
    # - when vocab size was changed, embeddings should be saved automatically regardless to cover this
    #   scenario: 1) fine-tune embedding, 2) resize embedding, 3) train with trainable tokens
    #
    embedding_is_targeted = False
    if hasattr(config, "target_modules"):
        if isinstance(config.target_modules, str) and (config.target_modules != INCLUDE_LINEAR_LAYERS_SHORTHAND):
            # `model` could be a PeftModel or something else like transformers/diffusers/..., in which case unwrapping is
            # not needed.
            _model = model.get_base_model() if hasattr(model, "get_base_model") else model
            embedding_is_targeted = any(
                match_target_against_key(config.target_modules, remove_torch_wrapper_names(k))
                for k, _ in _model.named_modules()
                if any(re.match(rf"(.*\.)?{e}$", k) for e in EMBEDDING_LAYER_NAMES)
            )
        elif config.target_modules:
            embedding_is_targeted = any(k in config.target_modules for k in EMBEDDING_LAYER_NAMES)

    using_trainable_tokens = (
        config.peft_type == PeftType.TRAINABLE_TOKENS or getattr(config, "trainable_token_indices", None) is not None
    )

    if save_embedding_layers == "auto" and embedding_is_targeted and not using_trainable_tokens:
        warnings.warn("Setting `save_embedding_layers` to `True` as embedding layers found in `target_modules`.")
        save_embedding_layers = True
    elif save_embedding_layers == "auto":
        vocab_size = getattr(getattr(model, "config", None), "vocab_size", None)
        model_id = getattr(config, "base_model_name_or_path", None)

        # For some models e.g. diffusers the text config file is stored in a subfolder
        # we need to make sure we can download that config.
        has_base_config = False

        # ensure that this check is not performed in HF offline mode, see #1452
        # empty name_or_path (from-config models) is not a Hub repo id
        if model_id:
            local_config_exists = os.path.exists(os.path.join(model_id, "config.json"))
            exists = local_config_exists or check_file_exists_on_hf_hub(model_id, "config.json")
            if exists is None:
                # check failed, could not determine if it exists or not
                warnings.warn(
                    f"Could not find a config file in {model_id} - will assume that the vocabulary was not modified."
                )
                has_base_config = False
            else:
                has_base_config = exists

        # check if the vocab size of the base model is different from the vocab size of the finetuned model
        if (
            vocab_size
            and model_id
            and has_base_config
            and (vocab_size != model.config.__class__.from_pretrained(model_id).vocab_size)
        ):
            warnings.warn(
                "Setting `save_embedding_layers` to `True` as the embedding layer has been resized during finetuning."
            )
            save_embedding_layers = True
        else:
            save_embedding_layers = False

    if save_embedding_layers and hasattr(model, "get_input_embeddings"):
        embedding_layers = {}
        for layer in [model.get_input_embeddings(), model.get_output_embeddings()]:
            # Either the layer is not targeted, then it must have been resized and needs saving. Or it is targeted and
            # therefore has a valid base layer, then we'll save it as well.
            if not embedding_is_targeted or has_valid_embedding_base_layer(layer):
                embedding_module_name = get_embedding_layer_name(model, layer, embedding_is_targeted)
                if embedding_module_name:
                    embedding_prefix = f"{remove_torch_wrapper_names(embedding_module_name)}."
                    to_return.update({k: v for k, v in state_dict.items() if k.startswith(embedding_prefix)})
                    # Fully qualified targets can resolve to the wrapper instead of its base layer.
                    key = embedding_prefix + "weight"
                    if key not in to_return:
                        key = embedding_prefix + "base_layer.weight"
                    if key in to_return:
                        embedding_layers[key] = layer

        # A tied weight is merged if any of the layers sharing it is merged, so group the layers by weight.
        merged_weights = {id(layer.weight) for layer in embedding_layers.values() if getattr(layer, "merged", False)}
        merged_layers = {key: layer for key, layer in embedding_layers.items() if id(layer.weight) in merged_weights}
        if merged_layers and tp_info is not None:
            warnings.warn(
                "Cannot recover merged embedding weights with legacy tensor parallelism. Keeping the gathered "
                "weights unchanged may apply the adapter twice on reload. Call unmerge_adapter() before saving.",
                PeftWarning,
            )
        elif merged_layers:
            # A supplied state_dict that no longer aliases the live weight is an independent snapshot owned by the
            # caller. It may already be unmerged, so keep it as is.
            independent = set()
            if not state_dict_was_inferred:
                independent = {
                    key for key, layer in merged_layers.items() if not _shares_weight(to_return[key], layer.weight)
                }
            if independent:
                warnings.warn(
                    f"Keeping independent embedding weights {sorted(independent)} from the supplied state_dict "
                    "unchanged while adapters are merged. If these weights already include the adapter, loading "
                    "will apply it twice. Supply unmerged weights or omit state_dict to recover them from the model.",
                    PeftWarning,
                )
            if len(independent) < len(merged_layers):
                recovered = _unmerge_embeddings_for_save(model, merged_layers, to_return)
                to_return.update({key: value for key, value in recovered.items() if key not in independent})
    elif save_embedding_layers:
        warnings.warn("Could not identify embedding layer(s) because the model is not a 🤗 transformers model.")

    if torch.distributed.is_available():
        # FSDP2 has no TP metadata. Gather only selected entries using each tensor's mesh and placements, so
        # unselected base model weights remain sharded.
        to_return = _gather_state_dict_for_save(to_return)

    # REMOVE ADAPTER NAME
    # Key formats can be method-specific, so the removal is delegated to the tuner class, see
    # BaseTuner._remove_adapter_name_from_key for the default implementation.
    to_return = {tuner_cls._remove_adapter_name_from_key(k, adapter_name): v for k, v in to_return.items()}

    if state_dict_was_inferred and config.peft_type in (PeftType.LORA, PeftType.ADALORA):
        _validate_lora_adapter_state_dict(to_return, adapter_name=adapter_name)

    return to_return


def _find_mismatched_keys(
    model: torch.nn.Module, peft_model_state_dict: dict[str, torch.Tensor], ignore_mismatched_sizes: bool = False
) -> tuple[dict[str, torch.Tensor], list[tuple[str, tuple[int, ...], tuple[int, ...]]]]:
    if not ignore_mismatched_sizes:
        return peft_model_state_dict, []

    mismatched = []
    state_dict = model.state_dict()
    for key, tensor in peft_model_state_dict.items():
        if key not in state_dict:
            continue

        # see https://github.com/huggingface/transformers/blob/09f9f566de83eef1f13ee83b5a1bbeebde5c80c1/src/transformers/modeling_utils.py#L3858-L3864
        if (
            state_dict[key].ndim > 0
            and (state_dict[key].shape[-1] == 1)
            and (state_dict[key].numel() * 2 == tensor.numel())
        ):
            # This skips size mismatches for 4-bit weights. Two 4-bit values share an 8-bit container, causing size
            # differences. Without matching with module type or parameter type it seems like a practical way to detect
            # valid 4bit weights.
            continue

        if state_dict[key].shape != tensor.shape:
            mismatched.append((key, tensor.shape, state_dict[key].shape))

    for key, _, _ in mismatched:
        del peft_model_state_dict[key]

    return peft_model_state_dict, mismatched


def _reshard_dtensor_values_for_load(
    model: torch.nn.Module, state_dict: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    from transformers.distributed.sharding_utils import DtensorShardOperation
    from transformers.distributed.utils import is_dtensor

    named_params = dict(model.named_parameters())
    for key, tensor in state_dict.items():
        ref = named_params.get(key)
        if ref is None or not is_dtensor(ref) or is_dtensor(tensor):
            continue
        if tensor.shape == ref.shape:
            tensor = DtensorShardOperation(ref).shard_tensor(tensor)
        elif tensor.shape != ref._local_tensor.shape:
            # Neither the global nor the local shape matches: leave it as-is for the normal mismatch handling.
            continue
        state_dict[key] = dtensor_from_local_like(tensor, ref)
    return state_dict


def _insert_adapter_name_into_state_dict(
    state_dict: dict[str, torch.Tensor], adapter_name: str, parameter_prefix: str
) -> dict[str, torch.Tensor]:
    """Utility function to remap the state_dict keys to fit the PEFT model by inserting the adapter name."""
    peft_model_state_dict = {}
    for key, val in state_dict.items():
        if parameter_prefix in key:
            _, _, suffix = key.rpartition(parameter_prefix)
            if "." in suffix:
                suffix_to_replace = ".".join(suffix.split(".")[1:])
                # only replace the substring if the key ends on the substring to avoid accidental replacement inside of
                # the key if a module happens to have a name that contains the substring
                key = re.sub(re.escape(suffix_to_replace) + r"$", f"{adapter_name}.{suffix_to_replace}", key)
            else:
                key = f"{key}.{adapter_name}"
            peft_model_state_dict[key] = val
        else:
            peft_model_state_dict[key] = val
    return peft_model_state_dict


def _maybe_shard_state_dict_for_tp(model, state_dict, adapter_name):
    """
    Shard LoRA adapter weights in-place in `state_dict` for the pre-DTensor tensor-parallel integration.

    Args:
        model (`nn.Module`): The TP base model (with `_hf_tp_plan` and `_hf_device_mesh` set on its layers).
        state_dict (`dict`): The adapter state dict to shard in-place (as loaded from a checkpoint).
        adapter_name (`str`): The name of the adapter whose weights are being sharded.
    """
    from ..tuners.lora.layer import LoraLayer  # lazy import to avoid circular import

    tp_lora_modules = []
    for name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue

        base_layer = module.get_base_layer()
        tp_plan = getattr(base_layer, "_hf_tp_plan", None)
        device_mesh = getattr(base_layer, "_hf_device_mesh", None)
        if tp_plan is None or device_mesh is None:
            continue

        tp_lora_modules.append((name, module, base_layer, tp_plan, device_mesh))

    if not tp_lora_modules:
        return

    from transformers.integrations.tensor_parallel import (
        ALL_PARALLEL_STYLES,
        ColwiseParallel,
        EmbeddingParallel,
        RowwiseParallel,
    )

    should_check = True
    prefix_to_remove = None
    prefix_to_add = None
    adapter_name_in_key = ""

    possible_prefixes = ["base_model.model.", "base_model."]

    for name, module, base_layer, tp_plan, device_mesh in tp_lora_modules:
        device = base_layer.weight.device

        # One time check to make sure we are adding / removing a potential prefix to get the proper key in the state
        # dict. Same thing for the adapter name.
        if should_check:
            for key in state_dict:
                if adapter_name in key:
                    adapter_name_in_key = f".{adapter_name}"
                    break

            for key in state_dict:
                key_prefix = ""
                name_prefix = ""
                for p in possible_prefixes:
                    if key.startswith(p):
                        key_prefix = p
                        break
                for p in possible_prefixes:
                    if name.startswith(p):
                        name_prefix = p
                        break
                if key_prefix != name_prefix:
                    prefix_to_add = key_prefix
                    prefix_to_remove = name_prefix
                    break

            should_check = False

        if prefix_to_remove:
            name = name.removeprefix(prefix_to_remove)
        if prefix_to_add:
            name = prefix_to_add + name

        # We create and initialize the TensorParallelLayer on the fly,
        # and we set the `empty_param` attribute depending on the proper
        # state dict key to shard.
        # This attribute is used by the sharding logic for shape reference,
        # it must be of the same shape as the parameter to shard.
        tp_layer = copy.deepcopy(ALL_PARALLEL_STYLES[tp_plan])
        tp_layer.device_mesh = device_mesh
        tp_layer.rank = device_mesh.get_local_rank()

        weight = None
        sharded = None
        if isinstance(tp_layer, ColwiseParallel):
            key = f"{name}.lora_B{adapter_name_in_key}.weight"
        elif isinstance(tp_layer, RowwiseParallel):
            key = f"{name}.lora_A{adapter_name_in_key}.weight"
        elif isinstance(tp_layer, EmbeddingParallel):
            # The state dict can contain the original base embedding weights if `save_embedding_layers` is
            # set to `True` and the embedding layer is targeted. In that case, we need to shard those
            # weights as well.
            embedding_key = f"{name}.base_layer.weight"
            if embedding_key in state_dict:
                tp_layer.empty_param = state_dict[embedding_key]
                state_dict[embedding_key] = tp_layer.shard_tensor(state_dict[embedding_key], device=device)
            key = f"{name}.lora_embedding_A{adapter_name_in_key}"
            # We transpose the lora_embedding_A weights because they are of shape (rank, num_embeddings) in
            # the state dict
            weight = state_dict[key].T
            tp_layer.empty_param = weight
            sharded = tp_layer.shard_tensor(weight, device=device)
            # We transpose back because LoraEmbedding expects the weights to be of shape (rank, num_embeddings)
            sharded = sharded.T
        else:
            raise TypeError(f"Unknown tensor parallel plan {tp_plan} for {module.__class__.__name__}.")

        if weight is None:
            weight = state_dict[key]
        if sharded is None:
            tp_layer.empty_param = weight
            sharded = tp_layer.shard_tensor(weight, device=device)

        tp_layer.empty_param = weight
        state_dict[key] = sharded


def set_peft_model_state_dict(
    model,
    peft_model_state_dict,
    adapter_name="default",
    ignore_mismatched_sizes: bool = False,
    low_cpu_mem_usage: bool = False,
) -> namedtuple:
    """
    Set the state dict of the PEFT model.

    Given a PEFT `state_dict` (as returned by [`get_peft_model_state_dict`]), insert the weights into the model. The
    model needs to have the PEFT adapters already in place (e.g. via [`inject_adapter_in_model`]).

    Setting the adapter weights also takes care of re-inserting the adapter name. This name may be a different name
    than the one originally used to train the adapter.

    Args:
        model ([`PeftModel`]):
            The Peft model.
        peft_model_state_dict (`dict`):
            The state dict of the Peft model.
        adapter_name (`str`, *optional*, defaults to `"default"`):
            The name of the adapter whose state dict should be set.
        ignore_mismatched_sizes (`bool`, *optional*, defaults to `False`):
            Whether to ignore mismatched sizes in the state dict.
        low_cpu_mem_usage (`bool`, `optional`, defaults to `False`):
            This argument must be `True` if the `model` was loaded with adapter weights on the meta device, e.g. after
            calling `inject_adapter_in_model` with `low_cpu_mem_usage=True`. Otherwise, leave it as `False`.

    Returns:
        load_result (`_IncompatibleKeys`)
            A named tuple with `missing_keys` and `unexpected_keys` fields.

    """
    config = model.peft_config[adapter_name]
    state_dict = peft_model_state_dict.copy()
    if config.peft_type not in PEFT_TYPE_TO_TUNER_MAPPING:
        raise ValueError(f"Unknown PEFT type passed: {config.peft_type}")

    is_like_transformers_model = hasattr(getattr(model, "config", None), "model_type")
    if is_like_transformers_model:
        # apply transformers v5 weight conversion to the state_dict, if necessary
        from peft.utils.transformers_weight_conversion import convert_peft_adapter_state_dict_for_transformers

        state_dict = convert_peft_adapter_state_dict_for_transformers(
            model=model,
            peft_config=config,
            adapter_state_dict=state_dict,
            adapter_name=adapter_name,
        )

    # handle auxiliary training wrappers such as ModulesToSaveWrapper and TrainableTokensWrapper by getting each of
    # them and translating saved state dict key (which does not include the adapter name) to loaded state dict key
    # (which includes the adapter name).
    for name, module in model.named_modules():
        if isinstance(module, AuxiliaryTrainingWrapper):
            # Not every module has a 1:1 mapping. ModulesToSaveWrapper, for example, removes the
            # `modules_to_save.{adapter_name}.` prefix. This prefix must be restored when loading the model from the
            # saved state dict which is why we fetch a load key map from the wrapper.
            key_map = module.adapter_state_dict_load_map(adapter_name)
            name = remove_torch_wrapper_names(name)
            for k in key_map:
                lookup_key = f"{name}.{k}"
                store_key = f"{name}.{key_map[k]}"

                state_dict[store_key] = peft_model_state_dict[lookup_key]

                # Delete the saved key after translating it to the wrapper's load key.
                del state_dict[lookup_key]

    # Remapping the keys of the loaded state_dict to fit the model is method-specific and thus delegated to the tuner
    # class, see BaseTuner._remap_adapter_state_dict_for_load for the default implementation.
    tuner_cls = PEFT_TYPE_TO_TUNER_MAPPING[config.peft_type]
    peft_model_state_dict = tuner_cls._remap_adapter_state_dict_for_load(
        model=model, config=config, adapter_name=adapter_name, state_dict=state_dict
    )

    # Updating the state dict for Transformers weight conversion with convert_peft_adapter_state_dict_for_transformers
    # can introduce the base model prefix, but when loading the state_dict directly into the model (i.e. no PeftModel,
    # e.g. when using set_peft_model_state_dict), there is no prefix.
    prefix = "base_model.model."
    requires_prefix = any(remove_torch_wrapper_names(n).startswith(prefix) for n, _ in model.named_parameters())
    if not requires_prefix:
        peft_model_state_dict = {k.removeprefix(prefix): v for k, v in peft_model_state_dict.items()}

    peft_model_state_dict, mismatched_keys = _find_mismatched_keys(
        model, peft_model_state_dict, ignore_mismatched_sizes=ignore_mismatched_sizes
    )
    if is_transformers_dtensor_tp:
        peft_model_state_dict = _reshard_dtensor_values_for_load(model, peft_model_state_dict)
    if low_cpu_mem_usage:
        # assign=True swaps the checkpoint tensor object into the module, so anything it
        # loads takes the checkpoint's dtype and device instead of the model's. That is
        # what makes the fast path fast for freshly injected adapter weights, which live
        # on meta until they are replaced. It is wrong for every other key the checkpoint
        # can carry: modules_to_save weights, and the base weights that
        # save_embedding_layers writes in when the adapter targets an embedding. Those
        # already exist as real tensors on the model, so record what they were and put it
        # back for exactly the entries that changed.
        expected_dtype_device = {}
        for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
            if name in peft_model_state_dict and tensor.device.type != "meta":
                expected_dtype_device[name] = (tensor.dtype, tensor.device)

        load_result = model.load_state_dict(peft_model_state_dict, strict=False, assign=True)

        for name, (dtype, device) in expected_dtype_device.items():
            module_name, _, attr = name.rpartition(".")
            tensor = getattr(model.get_submodule(module_name), attr)
            if tensor.dtype != dtype or tensor.device != device:
                tensor.data = tensor.data.to(device=device, dtype=dtype)

        # ensure that the correct device is set
        for module in model.modules():
            if hasattr(module, "_move_adapter_to_device_of_base_layer"):
                module._move_adapter_to_device_of_base_layer(adapter_name)
            if hasattr(module, "_sync_fsdp_lora_weights"):
                module._sync_fsdp_lora_weights(adapter_name)
    else:
        load_result = model.load_state_dict(peft_model_state_dict, strict=False)

    if config.is_prompt_learning:
        # The state of prompt learning methods lives on the prompt encoder, so it is not covered by
        # model.load_state_dict above and needs to be loaded explicitly.
        model.prompt_encoder[adapter_name]._load_adapter_state_dict(peft_model_state_dict)

    if mismatched_keys:
        # see https://github.com/huggingface/transformers/blob/09f9f566de83eef1f13ee83b5a1bbeebde5c80c1/src/transformers/modeling_utils.py#L4039
        mismatched_warning = "\n".join(
            [
                f"- {key}: found shape {shape1} in the checkpoint and {shape2} in the model instantiated"
                for key, shape1, shape2 in mismatched_keys
            ]
        )
        msg = (
            f"Some weights of {model.__class__.__name__} were not initialized from the model checkpoint "
            f"and are being ignored because you passed `ignore_mismatched_sizes=True`: {mismatched_warning}."
        )
        warnings.warn(msg)
    return load_result


def load_peft_weights(
    model_id: str, device: Optional[str] = None, key_mapping: Optional[dict[str, str]] = None, **hf_hub_download_kwargs
) -> dict:
    r"""
    A helper method to load the PEFT weights from the HuggingFace Hub or locally

    Args:
        model_id (`str`):
            The local path to the adapter weights or the name of the adapter to load from the HuggingFace Hub.
        device (`str`):
            The device to load the weights onto.
        key_mapping (dict, *optional*, defaults to None)
            Extra mapping of PEFT `state_dict` keys applied before loading the `state_dict`. When this mapping is
            applied, the PEFT-specific `"base_model.model"` prefix is removed beforehand and the adapter name (e.g.
            `"default"`) is not inserted yet. Only pass this argument if you know what you're doing.
        hf_hub_download_kwargs (`dict`):
            Additional arguments to pass to the `hf_hub_download` method when loading from the HuggingFace Hub.
    """
    path = (
        os.path.join(model_id, hf_hub_download_kwargs["subfolder"])
        if hf_hub_download_kwargs.get("subfolder", None) is not None
        else model_id
    )

    if device is None:
        device = infer_device()

    def get_hub_filename(use_safetensors=True):
        # the subfolder is not prepended, as hf_hub_download receives it via hf_hub_download_kwargs
        return SAFETENSORS_WEIGHTS_NAME if use_safetensors else WEIGHTS_NAME

    if "user_agent" not in hf_hub_download_kwargs:
        hf_hub_download_kwargs["user_agent"] = http_user_agent()

    if os.path.exists(os.path.join(path, SAFETENSORS_WEIGHTS_NAME)):
        filename = os.path.join(path, SAFETENSORS_WEIGHTS_NAME)
        use_safetensors = True
    elif os.path.exists(os.path.join(path, WEIGHTS_NAME)):
        filename = os.path.join(path, WEIGHTS_NAME)
        use_safetensors = False
    elif huggingface_hub.constants.HF_HUB_OFFLINE:
        # if in offline mode, check if we can find the adapter file locally
        hub_filename = get_hub_filename(use_safetensors=True)
        hf_hub_download_kwargs.pop("local_files_only", None)
        try:
            filename = hf_hub_download(model_id, hub_filename, local_files_only=True, **hf_hub_download_kwargs)
            use_safetensors = True
        except LocalEntryNotFoundError:
            # Could not find safetensors, try pickle. If this also fails, it's fine to let the error be raised here, as
            # it means that the user tried to load a non-cached model in offline mode.
            hub_filename = get_hub_filename(use_safetensors=False)
            filename = hf_hub_download(model_id, hub_filename, local_files_only=True, **hf_hub_download_kwargs)
            use_safetensors = False
    else:
        token = hf_hub_download_kwargs.get("token", None)
        if token is None:
            token = hf_hub_download_kwargs.get("use_auth_token", None)

        hub_filename = get_hub_filename(use_safetensors=True)
        subfolder = hf_hub_download_kwargs.get("subfolder", None)
        if subfolder:
            # file_exists has no subfolder argument; like hf_hub_download, join with "/" since this is a Hub path
            hub_filename = f"{subfolder}/{hub_filename}"
        has_remote_safetensors_file = file_exists(
            repo_id=model_id,
            filename=hub_filename,
            revision=hf_hub_download_kwargs.get("revision", None),
            repo_type=hf_hub_download_kwargs.get("repo_type", None),
            token=token,
        )
        use_safetensors = has_remote_safetensors_file

        if has_remote_safetensors_file:
            # Priority 1: load safetensors weights
            filename = hf_hub_download(
                model_id,
                SAFETENSORS_WEIGHTS_NAME,
                **hf_hub_download_kwargs,
            )
        else:
            try:
                filename = hf_hub_download(model_id, WEIGHTS_NAME, **hf_hub_download_kwargs)
            except EntryNotFoundError:
                raise ValueError(
                    f"Can't find weights for {model_id} in {model_id} or in the Hugging Face Hub. "
                    f"Please check that the file {WEIGHTS_NAME} or {SAFETENSORS_WEIGHTS_NAME} is present at {model_id}."
                )

    if use_safetensors:
        if hasattr(torch.backends, "mps") and (device == torch.device("mps")):
            adapters_weights = safe_load_file(filename, device="cpu")
        else:
            try:
                adapters_weights = safe_load_file(filename, device=device)
            except SafetensorError as exc:
                # safetensors raises "device <device> is invalid" for device types it doesn't support, e.g. out-of-tree
                # accelerators like "neuron" or "tpu" returned by `infer_device` (see safetensors#988). It doesn't
                # expose the supported types, so instead of hard-coding a list that would go out of date, load to CPU
                # only when safetensors rejects the device; `set_peft_model_state_dict` then moves the weights to the
                # adapter layers' device, as for MPS. Other errors (e.g. a corrupt file) are raised. Needed even once
                # safetensors supports these devices, for older safetensors versions.
                message = str(exc)
                if not (message.startswith("device ") and message.endswith(" is invalid")):
                    raise
                adapters_weights = safe_load_file(filename, device="cpu")
    else:
        adapters_weights = torch.load(filename, map_location=torch.device(device), weights_only=True)

    if not key_mapping:
        remapped_adapters_weights = adapters_weights
    else:
        # See discussion in https://github.com/huggingface/transformers/pull/38627
        # Remap adapter weight names according to the provided key_mapping.
        remapped_adapters_weights = {}
        for key, val in adapters_weights.items():
            if key.startswith("base_model.model."):
                prefix = "base_model.model."
            elif key.startswith("base_model."):
                prefix = "base_model."
            else:
                raise ValueError(
                    "An error occurred while trying to load a PEFT state_dict with key_mapping. This should not "
                    "happen. Please open an issue on https://github.com/huggingface/peft/issues and report the error."
                )

            key = key.removeprefix(prefix)  # the key map assumes that there is no prefix
            for pattern, replacement in key_mapping.items():
                key_new, n_replace = re.subn(pattern, replacement, key)
                # Early exit of the loop
                if n_replace > 0:
                    key = key_new
                    break
            key_with_prefix = f"{prefix}{key}"
            remapped_adapters_weights[key_with_prefix] = val

    return remapped_adapters_weights


def _get_adapter_state_dict_key_prefixes(model) -> set[str]:
    """Collect state dict key prefixes for adapter parameters by inspecting the module tree.

    For ``BaseTunerLayer`` modules every parameter/buffer is adapter-specific except those under ``base_layer`` (the
    wrapped original module), so we collect every immediate child/parameter/buffer other than ``base_layer``. For
    ``AuxiliaryTrainingWrapper`` modules it queries ``adapter_state_dict_load_map`` (the canonical source of adapter
    keys) for each registered adapter, and falls back to ``other_param_names`` for non-saveable adapter attributes.
    """
    from peft.tuners.tuners_utils import BaseTunerLayer

    adapter_key_prefixes: set[str] = set()
    for module_name, module in model.base_model.model.named_modules():
        module_name = remove_torch_wrapper_names(module_name)
        if isinstance(module, AuxiliaryTrainingWrapper):
            # Use adapter_state_dict_load_map to get the actual state dict keys owned by
            # each adapter
            for adapter_name in module._adapters:
                load_map = module.adapter_state_dict_load_map(adapter_name)
                for state_dict_key in load_map.values():
                    prefix = f"{module_name}.{state_dict_key}" if module_name else state_dict_key
                    adapter_key_prefixes.add(prefix)
            for attr_name in module.other_param_names:
                prefix = f"{module_name}.{attr_name}" if module_name else attr_name
                adapter_key_prefixes.add(prefix)
        elif isinstance(module, BaseTunerLayer):
            # Everything on a tuner layer belongs to the adapter except the wrapped ``base_layer``. We enumerate the
            # immediate children/parameters/buffers instead of relying on ``adapter_layer_names`` because some adapter
            # parameters are registered dynamically and are not part of that static list (e.g. DoRA's
            # ``lora_magnitude_vector``).
            adapter_attr_names = (
                [name for name, _ in module.named_children()]
                + [name for name, _ in module.named_parameters(recurse=False)]
                + [name for name, _ in module.named_buffers(recurse=False)]
            )
            for attr_name in adapter_attr_names:
                if attr_name == "base_layer":
                    continue
                prefix = f"{module_name}.{attr_name}" if module_name else attr_name
                adapter_key_prefixes.add(prefix)
    return adapter_key_prefixes


def _is_adapter_key(key: str, adapter_key_prefixes: set[str]) -> bool:
    """Check if a state dict key belongs to an adapter parameter."""
    return any(key == pfx or key.startswith(pfx + ".") for pfx in adapter_key_prefixes)


def _peft_key_to_original_key(model, peft_key: str) -> str:
    """Transform a PEFT state dict key to its original base model key.

    Walks the module tree to strip wrapper infixes (``base_layer``, ``original_module``, and internal tuner modules
    like ``token_adapter`` inside ``AuxiliaryTrainingWrapper``).

    We walk the module tree rather than relying on a purely string-based transform (e.g. removing every
    ``.base_layer.``/``.original_module.`` substring): the same token can legitimately be part of an original module
    name and the infixes that need stripping depend on the *type* of the enclosing module (``BaseTunerLayer`` vs.
    ``AuxiliaryTrainingWrapper`` vs. a regular module). By resolving each path component against the live module via
    ``getattr`` we can check ``isinstance`` at every level and only strip a segment when it is genuinely a
    PEFT-injected infix, which keeps this correct across the different (and weight-sharing) tuner structures.
    """
    from peft.tuners.tuners_utils import BaseTunerLayer

    parts = peft_key.split(".")
    original_parts: list[str] = []
    current = model.base_model.model

    for part in parts:
        if current is None:
            # Already past the module tree (e.g. nested parameter names)
            original_parts.append(part)
            continue

        child = getattr(current, part, None)
        if child is None or not isinstance(child, torch.nn.Module):
            # Parameter/buffer name - keep it
            original_parts.append(part)
            current = None
        elif part == "base_layer" and isinstance(current, BaseTunerLayer):
            # Skip the base_layer infix inside a tuner
            current = child
        elif part == "original_module" and isinstance(current, AuxiliaryTrainingWrapper):
            # Skip the original_module infix inside a wrapper
            current = child
        elif isinstance(child, BaseTunerLayer) and isinstance(current, AuxiliaryTrainingWrapper):
            # Internal tuner inside a wrapper (e.g. token_adapter in TrainableTokensWrapper) - skip
            current = child
        elif isinstance(child, (BaseTunerLayer, AuxiliaryTrainingWrapper)):
            # Tuner/wrapper that replaces an original module (e.g. LoRA at q_proj) - keep name
            original_parts.append(part)
            current = child
        else:
            # Regular module - keep name
            original_parts.append(part)
            current = child

    return ".".join(original_parts)


def get_base_model_state_dict(model) -> dict[str, torch.Tensor]:
    """Return the state dict of the base model with the original model keys.

    Extracts the base model's parameters from a PEFT-wrapped model, removing PEFT-specific key modifications and
    filtering out adapter-specific parameters.

    Args:
        model: A ``PeftModel`` instance.

    Returns:
        The base model's state dict with original keys (without PEFT modifications).
    """
    # For prompt learning methods the base model structure is not modified, so the state
    # dict already uses the original keys and contains no adapter-injected parameters.
    if model._is_prompt_learning:
        return dict(model.base_model.state_dict())

    state_dict = model.base_model.model.state_dict()
    adapter_key_prefixes = _get_adapter_state_dict_key_prefixes(model)

    result: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if _is_adapter_key(key, adapter_key_prefixes):
            continue
        result[_peft_key_to_original_key(model, key)] = value

    return result


def set_base_model_state_dict(
    model,
    state_dict: dict[str, torch.Tensor],
    strict: bool = True,
):
    """Load a state dict with original model keys into a PEFT-wrapped model.

    Takes a state dict keyed by the original (pre-PEFT) model key names and loads it into the base model, automatically
    translating keys to account for PEFT wrapper infixes (``base_layer``, ``original_module``, etc.).

    This is the counterpart to :func:`get_base_model_state_dict` and is useful for scenarios like loading base model
    weights after FSDP wrapping.

    Args:
        model: A ``PeftModel`` instance.
        state_dict: The state dict with original model keys to load.
        strict: Whether to strictly enforce that the keys match.  If ``True``,
            raises ``RuntimeError`` on missing or unexpected keys.

    Returns:
        A ``namedtuple`` with ``missing_keys`` and ``unexpected_keys`` fields.
    """
    _IncompatibleKeys = namedtuple("IncompatibleKeys", ["missing_keys", "unexpected_keys"])

    # For prompt learning methods the base model structure is not modified, so the state
    # dict already uses the original keys and contains no adapter-injected parameters.
    if model._is_prompt_learning:
        return model.base_model.load_state_dict(state_dict, strict=strict)

    current_state_dict = model.base_model.model.state_dict()
    adapter_key_prefixes = _get_adapter_state_dict_key_prefixes(model)

    # Build mapping: original_key → peft_key
    original_to_peft_key: dict[str, str] = {}
    for peft_key in current_state_dict.keys():
        if _is_adapter_key(peft_key, adapter_key_prefixes):
            continue
        original_to_peft_key[_peft_key_to_original_key(model, peft_key)] = peft_key

    peft_state_dict: dict[str, torch.Tensor] = {}
    unexpected_keys: list[str] = []

    for original_key, value in state_dict.items():
        if original_key in original_to_peft_key:
            peft_state_dict[original_to_peft_key[original_key]] = value
        else:
            unexpected_keys.append(original_key)

    missing_keys = [k for k in original_to_peft_key if k not in state_dict]

    if strict and (missing_keys or unexpected_keys):
        error_msgs: list[str] = []
        if missing_keys:
            error_msgs.append(f"Missing key(s) in state_dict: {missing_keys}")
        if unexpected_keys:
            error_msgs.append(f"Unexpected key(s) in state_dict: {unexpected_keys}")
        raise RuntimeError("Error(s) in loading state_dict:\n\t" + "\n\t".join(error_msgs))

    model.base_model.model.load_state_dict(peft_state_dict, strict=False)
    return _IncompatibleKeys(missing_keys=missing_keys, unexpected_keys=unexpected_keys)
