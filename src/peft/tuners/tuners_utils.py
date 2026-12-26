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
import dataclasses
import os
import re
import textwrap
import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextlib import contextmanager, nullcontext
from typing import Any, Optional, Union, overload

import torch
from accelerate.hooks import AlignDevicesHook
from accelerate.utils import named_module_tensors, offload_state_dict
from torch import nn
from tqdm import tqdm
from transformers import PreTrainedModel
from transformers.pytorch_utils import Conv1D

from peft.mapping import PEFT_TYPE_TO_PREFIX_MAPPING
from peft.utils import INCLUDE_LINEAR_LAYERS_SHORTHAND, UPCAST_DTYPES
from peft.utils.constants import (
    DUMMY_MODEL_CONFIG,
    DUMMY_TARGET_MODULES,
    EMBEDDING_LAYER_NAMES,
    MIN_TARGET_MODULES_FOR_OPTIMIZATION,
    SEQ_CLS_HEAD_NAMES,
)
from peft.utils.error import NoMatchingPeftModuleError
from peft.utils.integrations import TpMeshDimRegistry, init_empty_weights, remove_torch_wrapper_names
from peft.utils.other import (
    AuxiliaryTrainingWrapper,
    ModulesToSaveWrapper,
    _get_module_names_tied_with_embedding,
    _set_adapter,
    _set_layer_requires_grad,
    is_gptqmodel_quant_linear,
    match_target_against_key,
    set_additional_trainable_modules,
)
from peft.utils.peft_types import PeftType, TaskType
from peft.utils.quantization_utils import QuantizationBackend
from peft.utils.runtime_checks import move_runtime_checks, remove_runtime_checks
from peft.utils.warning import PeftWarning

from ..config import PeftConfig
from ..utils import _get_submodules
from ._buffer_dict import BufferDict


warn_msg_weight_tying = (
    "Model has `tie_word_embeddings=True` and a tied layer is part of the adapter, "
    "but no implementation exists to tie the adapters. "
    "This can lead to complications, for example when merging the adapter "
    "or converting your model to formats other than safetensors. "
    "Check the discussion here: https://github.com/huggingface/peft/issues/2777"
)
_torch_supports_distributed = torch.distributed.is_available()


@contextmanager
def onload_layer(layer):
    r"""
    A utility for modifying a module containing one or more tuners and a base layer, any of which are offloaded to the
    CPU or disk. Moves a module's sub-modules to the execution device before some action is performed, after that the
    base layer state dictionary is re-assigned (if that layer was offloaded to the disk) and finally the parameters are
    offloaded.

    If the module has no offloaded sub-modules, this function does nothing.

    Args:
        layer ('torch.nn.Module'):
            layer with tuners to be merged
    """

    offloaded_modules = []
    for name, module in layer.named_modules():
        if name in ["", "base_layer"]:
            continue
        if hasattr(module, "_hf_hook") and isinstance(module._hf_hook, AlignDevicesHook) and module._hf_hook.offload:
            module._hf_hook.pre_forward(module)
            offloaded_modules.append(module)

    base_layer_offload = False
    if hasattr(layer, "base_layer") and (
        hasattr(layer.base_layer, "_hf_hook")
        and isinstance(layer.base_layer._hf_hook, AlignDevicesHook)
        and layer.base_layer._hf_hook.offload
    ):
        # check if the base layer is disk-offloaded (must contain a 'dataset' and an offload index)
        if torch.device("meta") in layer.base_layer._hf_hook.original_devices.values() and hasattr(
            layer.base_layer._hf_hook.weights_map, "dataset"
        ):
            # find the disk-offload index (maps modules to safetensors) from the `dataset` (OffloadedWeightsLoader object)
            index = layer.base_layer._hf_hook.weights_map.dataset.index
            module_name = next(iter(dict(layer.base_layer._hf_hook.weights_map.dataset).keys()))  # any module will do
            file_name = index[module_name]["safetensors_file"]
            base_name_arr = []
            # get effective dir name
            for i in os.path.split(file_name):
                if "--" in i:
                    base_name_arr.append(i)
                    break
                base_name_arr.append(i)
            base_name = os.path.join(*base_name_arr)
            safetensors_filename = base_name + "-merged"
        layer.base_layer._hf_hook.pre_forward(layer.base_layer)
        base_layer_offload = True

    yield

    for module in offloaded_modules:
        module._hf_hook.post_forward(module, torch.tensor([]))

    if base_layer_offload:
        # re-make weights map (must be on cpu to send params to the disk via memmap if disk offload)
        layer.base_layer._hf_hook.weights_map = {
            name: param.to("cpu") for name, param in named_module_tensors(layer.base_layer)
        }
        # offload weights map to disk if original device is the disk
        if torch.device("meta") in layer.base_layer._hf_hook.original_devices.values() and hasattr(
            layer.base_layer._hf_hook.weights_map, "dataset"
        ):
            # rewrite directory with merged weights
            offload_state_dict(safetensors_filename, layer.base_layer._hf_hook.weights_map)
        layer.base_layer._hf_hook.post_forward(layer.base_layer, torch.tensor([]))


def _check_lora_target_modules_mamba(peft_config: PeftConfig, model: nn.Module, target_name: str):
    """
    Prevent applying LoRA to incompatible modules in specific architectures (e.g., Mamba).
    """

    lora_like_types = {"LORA", "ADALORA", "XLORA", "RANDLORA"}
    incompatible_modules = {"out_proj", "conv1d"}
    mamba_model_types = {"falcon_h1", "mamba", "mamba2", "falcon_mamba", "nemotron_h"}

    if (
        peft_config.peft_type in lora_like_types
        and hasattr(model, "config")
        and getattr(model.config, "model_type", None) in mamba_model_types
    ):
        if target_name in incompatible_modules:
            raise ValueError(
                f"[PEFT:{peft_config.peft_type}] Module '{target_name}' is incompatible with Mamba-based models "
                f"(model_type='{model.config.model_type}'). Incompatible modules: {incompatible_modules}. "
                "Please remove it from `target_modules` to avoid compatibility issues."
            )


def _get_in_out_features(module: nn.Module) -> tuple[int, int] | tuple[None, None]:
    """
    Get the in_features and out_features of the layer.

    Returns in_features and out_features as a tuple. If they cannot be determined, return a tuple of None and None.
    This function covers a broad range of layers, some of which the caller might not support. Therefore, just because
    this function returns a valid result does not imply that the layer type is supported.
    """
    if isinstance(module, (nn.Linear, nn.Embedding)):
        if isinstance(module, nn.Embedding):
            in_features, out_features = module.num_embeddings, module.embedding_dim
        else:
            in_features, out_features = module.in_features, module.out_features
        if _torch_supports_distributed and isinstance(module.weight, torch.distributed.tensor.DTensor):
            # Transformers TP initializes full-shaped adapters and shards them with the TP hooks afterwards.
            # Without a Transformers TP plan, only registered TP mesh dimensions use the local shard shape.
            # All other meshes use the full shape, as FSDP2 gathers the base weight before the forward.
            has_tp_dim = any(
                TpMeshDimRegistry.is_registered(name) for name in module.weight.device_mesh.mesh_dim_names or ()
            )
            if has_tp_dim and getattr(module, "_hf_tp_plan", None) is None:
                if isinstance(module, nn.Embedding):
                    in_features, out_features = module.weight.to_local().shape
                else:
                    out_features, in_features = module.weight.to_local().shape
    elif isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        in_features, out_features = module.in_channels, module.out_channels
    elif isinstance(module, Conv1D):
        in_features, out_features = (
            module.weight.ds_shape if hasattr(module.weight, "ds_shape") else module.weight.shape
        )
    elif isinstance(module, nn.MultiheadAttention):
        if not module._qkv_same_embed_dim:
            raise ValueError("Only same dim for query/key/value is supported as of now for MultiheadAttention.")
        in_features, out_features = module.embed_dim, 3 * module.embed_dim
    elif hasattr(module, "infeatures") and hasattr(module, "outfeatures"):
        # QuantLinear
        in_features, out_features = module.infeatures, module.outfeatures
    elif hasattr(module, "input_size") and hasattr(module, "output_size"):
        # Megatron ColumnParallelLinear,RowParallelLinear
        in_features, out_features = module.input_size, module.output_size
    elif module.__class__.__name__ == "Linear" or module.__class__.__name__ == "LayerNormLinear":
        # TransformerEngine
        in_features, out_features = module.in_features, module.out_features
    elif module.__class__.__name__ == "LayerNormMLP":
        # TransformerEngine
        ln_weight = module.layer_norm_weight
        ln_size = ln_weight.shape[0]
        in_features, out_features = ln_size, ln_size
    elif hasattr(module, "codebooks") and module.__class__.__name__ == "QuantizedLinear":
        # TODO: Remove AQLM layer handling in PEFT v1.2.
        in_features, out_features = module.in_features, module.out_features
    elif is_gptqmodel_quant_linear(module):
        # GPT-QModel quantized linears
        in_features, out_features = module.in_features, module.out_features
    elif module.__class__.__name__ == "EetqLinear":
        # TODO: Remove EETQ layer handling in PEFT v1.2.
        if hasattr(module, "in_features"):
            # Eetq layers
            in_features, out_features = module.in_features, module.out_features
        else:
            # Transformers Eetq layers
            # https://github.com/huggingface/transformers/blob/c220ea9ecee9231927a47d97a63d5604a09d4c63/src/transformers/integrations/eetq.py#L74
            in_features, out_features = module.weight.shape
    elif hasattr(module, "W_q") and module.__class__.__name__ == "HQQLinear":
        # TODO: Remove HQQ layer handling in PEFT v1.2.
        in_features, out_features = module.in_features, module.out_features
    elif module.__class__.__name__ == "PatchedLinear":
        # INC layers
        in_features, out_features = module.in_features, module.out_features
    else:
        # possibly support user provided custom layer types using dynamic dispatch
        if hasattr(module, "in_features") and hasattr(module, "out_features"):
            in_features, out_features = module.in_features, module.out_features
        else:
            in_features, out_features = None, None
        warnings.warn(f"Unsupported layer type '{type(module)}' encountered, proceed at your own risk.", UserWarning)
    return in_features, out_features


def _raise_target_parameter_target_module_collision(module_name: str, module: nn.Module) -> None:
    raise ValueError(
        f"Trying to wrap an `nn.Parameter` of layer '{module_name}' of type "
        f"{type(module).__name__}, which is not a valid target. Make sure that this layer is not "
        "also targeted with `target_modules`. For some models, PEFT will do this automatically, "
        "try setting `target_modules=[]` to prevent it."
    )


def _extend_unique(existing: list[str], new_names: list[str]) -> None:
    """
    Append the entries of new_names that are missing from existing, preserving order.

    The membership check uses a set, as repeated `in` checks on a list could become expensive for large models.
    """
    seen = set(existing)
    for name in new_names:
        if name not in seen:
            existing.append(name)
            seen.add(name)


class BaseTuner(nn.Module, ABC):
    r"""
    A base tuner model that provides the common methods and attributes for all tuners that are injectable into a
    torch.nn.Module

    For adding a new Tuner class, one needs to overwrite the following methods:

    - **_prepare_adapter_config**:
        A private method to eventually prepare the adapter config, for example in case the field `target_modules` is
        missing.
    - **_create_and_replace**:
        A private method to create and replace the target module with the adapter module.
    - **_check_target_module_exists**:
        A private helper method to check if the passed module's key name matches any of the target modules in the
        adapter_config.

    The easiest is to check what is done in the `peft.tuners.lora.LoraModel` class.

    Attributes:
        model (`torch.nn.Module`):
            The model to which the adapter tuner layers will be attached.
        forward (`Callable`):
            The forward method of the model.
        peft_config (`Union[`PeftConfig`, dict[str, PeftConfig]]`):
            The adapter configuration object, it should be a dictionary of `str` to `PeftConfig` objects. One can also
            pass a PeftConfig object and a new adapter will be created with the default name `adapter` or create a new
            dictionary with a key `adapter_name` and a value of that peft config.
        config (`dict[str, Any]`):
            The model configuration object, it should be a dictionary of `str` to `Any` objects.
        targeted_module_names (`list[str]`):
            The list of module names that were actually adapted. Can be useful to inspect if you want to quickly
            double-check that the `config.target_modules` were specified correctly.
        targeted_parameter_names (`list[str]`):
            The list of parameter names that were actually adapted. Can be useful to inspect if you want to quickly
            double-check that the `config.target_parameters` were specified correctly.
        prefix (`str`)
            The PEFT-method specific unique prefix. E.g. `"lora_"` for LoRA.
    """

    # Required attributes for child classes:

    # Whether the tuner stores adapter state shared between multiple injected layers. Direct injection returns only the
    # wrapped model, so tuners with shared state cannot be used through `inject_adapter_in_model`.
    uses_shared_state: bool = False

    # The unique prefix for this PEFT method, e.g. 'lora_' for LoRA.
    prefix: str
    # The class of the tuner layer, e.g. `LoraLayer` for LoRA.
    tuner_layer_cls: type[BaseTunerLayer]
    # The default target modules for various transformers model architectures, like Llama. This is useful to allow users
    # to skip specifying the `target_modules` in the config of the PEFT method. The default is often something like
    # `{'llama': ['q_proj', 'v_proj'], ...}`.
    target_module_mapping: dict[str, list[str]]

    def __init__(
        self,
        model,
        peft_config: Union[PeftConfig, dict[str, PeftConfig]],
        adapter_name: str,
        low_cpu_mem_usage: bool = False,
        state_dict: Optional[dict[str, torch.Tensor]] = None,
    ) -> None:
        super().__init__()

        self.model = model
        self.targeted_module_names: list[str] = []
        self.targeted_parameter_names: list[str] = []

        # For advanced developers, if you want to attach multiple adapters to your
        # model, just add a `peft_config` dict attribute to your model.
        if not hasattr(self, "peft_config"):
            self.peft_config = {adapter_name: peft_config} if isinstance(peft_config, PeftConfig) else peft_config
        else:
            warnings.warn(
                "Already found a `peft_config` attribute in the model. This will lead to having multiple adapters"
                " in the model. Make sure to know what you are doing!"
            )
            if isinstance(peft_config, PeftConfig):
                self.peft_config[adapter_name] = peft_config
            else:
                # user is adding a dict of PeftConfigs
                self.peft_config.update(peft_config)

        self.active_adapter: str | list[str] = adapter_name
        self._pre_injection_hook(self.model, self.peft_config[adapter_name], adapter_name)
        if peft_config != PeftType.XLORA or peft_config[adapter_name] != PeftType.XLORA:
            self.inject_adapter(self.model, adapter_name, low_cpu_mem_usage=low_cpu_mem_usage, state_dict=state_dict)

        self._post_injection_hook(self.model, self.peft_config[adapter_name], adapter_name)

        # Copy the peft_config in the injected model.
        self.model.peft_config = self.peft_config

    @property
    def active_adapters(self) -> list[str]:
        if isinstance(self.active_adapter, str):
            return [self.active_adapter]
        # is already a list of str
        return self.active_adapter

    def forward(self, *args: Any, **kwargs: Any):
        return self.model(*args, **kwargs)

    def _pre_injection_hook(self, model: nn.Module, config: PeftConfig, adapter_name: str) -> None:
        r"""
        A hook to be called before the adapter is injected into the model. This method can be overridden by child
        classes to perform any pre-injection operations.

        Args:
            model (`nn.Module`):
                The model to be adapted.
            config (`PeftConfig`):
                The adapter config.
            adapter_name (`str`):
                The adapter name.
        """

    def _post_injection_hook(self, model: nn.Module, config: PeftConfig, adapter_name: str) -> None:
        r"""
        A hook to be called after the adapter is injected into the model. This method can be overridden by child
        classes to perform any post-injection operations.

        Args:
            model (`nn.Module`):
                The model to be adapted.
            config (`PeftConfig`):
                The adapter config.
            adapter_name (`str`):
                The adapter name.
        """

    def _prepare_adapter_config(self, peft_config: PeftConfig, model_config: dict) -> PeftConfig:
        r"""
        A private method to prepare the adapter config.

        For transformers based models, if `peft_config.target_modules` is None, for some model architectures, we can
        automatically infer the target modules from the `TRANSFORMERS_MODELS_TO_XXX_TARGET_MODULES_MAPPING`.

        Args:
            peft_config (`PeftConfig`):
                The adapter config.
            model_config (`dict`):
                The transformers model config, that config should contain the `model_type` key.

        Returns:
            peft_config (`PeftConfig`):
                The PEFT config with updated `target_modules`.

        Raises:
            ValueError:
                Raises an error if the model type was not recognized.
        """
        if peft_config.target_modules is None:
            target_modules = self.target_module_mapping.get(model_config["model_type"])
            if target_modules is None:
                raise ValueError("Please specify `target_modules` in `peft_config`")
            if isinstance(target_modules, str):
                peft_config.target_modules = target_modules
            else:
                peft_config.target_modules = set(target_modules)
        return peft_config

    def _prepare_model(self, peft_config: PeftConfig, model: nn.Module):
        r"""
        A private method to modify the model structure before adapter is applied.

        See `peft.tuner.lora.LoraModel._prepare_model` for an example.

        Args:
            peft_config (`PeftConfig`):
                The prepared adapter config.
            model (`nn.Module`):
                The model that is going to be adapted.
        """

    @staticmethod
    def _check_tied_module_exists(peft_config: PeftConfig, key: str) -> bool | re.Match[str] | None:
        """
        A helper method to check if the passed module's key name matches any of the tied modules

        Args:
            peft_config (`PeftConfig`):
                A config to match target modules from.
            key (`str`):
                A key to search any matches in config.

        Returns:
            `bool`
                True if key matches any tied modules from config, False if no match found.
        """
        target_modules_to_tie = getattr(peft_config, "target_modules_to_tie", []) or []
        return key in target_modules_to_tie or any(
            key.endswith(f".{target_key}") for target_key in target_modules_to_tie
        )

    @staticmethod
    def _check_target_module_exists(peft_config: PeftConfig, key: str) -> bool | re.Match[str] | None:
        """
        A helper method to check if the passed module's key name matches any of the target modules in the
        adapter_config.

        Args:
            peft_config (`PeftConfig`):
                A config to match target modules from.
            key (`str`):
                A key to search any matches in config.

        Returns:
            `bool` | `re.Match[str]` | `None`:
                True or re.Match object if key matches any target modules from config, False or None if no match found.
        """
        return check_target_module_exists(peft_config, key)

    @abstractmethod
    def _create_and_replace(
        self,
        peft_config: PeftConfig,
        adapter_name: str,
        target: nn.Module,
        target_name: str,
        parent: nn.Module,
        current_key: str,
        parameter_name: Optional[str] = None,
    ) -> None:
        r"""
        Inplace replacement of the target module with the adapter layer. This method needs to be overridden by all the
        tuner classes.

        Check `peft.tuners.lora.LoraModel._create_and_replace` for an example.

        Args:
            peft_config (`PeftConfig`):
                The adapter config.
            adapter_name (`str`):
                The adapter name.
            target (`nn.Module`):
                The target module.
            target_name (`str`):
                The target module's name.
            parent (`nn.Module`):
                The parent module.
            current_key (`str`):
                The key of the current target being adapted.
            parameter_name (`str`, *optional*)
                If, and only if, an `nn.Parameter` is being targeted, this is the name of the parameter.
        """
        ...

    def _mark_only_adapters_as_trainable(self, model: nn.Module) -> None:
        """
        A helper method to mark only the adapter layers as trainable (i.e. module.requires_grad = False).
        """
        # The adapter parameters are determined structurally by visiting the tuner layers instead of matching the
        # parameter names against self.prefix, so that a base model module whose name happens to contain the prefix is
        # not treated as an adapter module.
        adapter_prefixes = _get_tuner_state_dict_key_prefixes(model)
        aux_module_names = {n for n, m in model.named_modules() if isinstance(m, AuxiliaryTrainingWrapper)}
        for n, p in model.named_parameters():
            # the prefixes are made to match the state_dict keys, which don't contain the torch wrapper names
            if _is_key_under_prefixes(remove_torch_wrapper_names(n), adapter_prefixes):
                continue
            if _is_key_under_prefixes(n, aux_module_names):
                # auxiliary modules like ModulesToSaveWrapper manage the requires_grad state of their parameters
                # themselves
                continue
            p.requires_grad = False

        for active_adapter in self.active_adapters:
            bias = getattr(self.peft_config[active_adapter], "bias", "none")
            if bias == "none":
                continue

            if bias == "all":
                for n, p in model.named_parameters():
                    if (n == "bias") or n.endswith(".bias"):
                        p.requires_grad = True
            elif bias.endswith("_only"):  # e.g. "lora_only" or "boft_only"
                for m in model.modules():
                    if isinstance(m, self.tuner_layer_cls) and hasattr(m, "bias") and m.bias is not None:
                        m.bias.requires_grad = True
            else:
                raise NotImplementedError(f"Requested bias: {bias}, is not implemented.")

        for module in model.modules():
            if isinstance(module, self.tuner_layer_cls):
                module._freeze_non_trainable_peft_weights()

    def _get_adapter_modules_training(self, model: nn.Module) -> list[tuple[nn.Module, bool]]:
        """Return `(adapter_module, training)` pairs for adapter-owned module roots in `model`.

        The saved state is only the root module's state. Restoring it with `Module.train` also updates all descendants,
        so a subtree with manually mixed training states is normalized to the root state.
        """
        adapter_modules_training = []
        for module in model.modules():
            if not isinstance(module, (BaseTunerLayer, AuxiliaryTrainingWrapper)):
                continue

            for name in module.adapter_layer_names + module.other_param_names:
                try:
                    module_dict = module.get_submodule(name)
                except AttributeError:
                    continue
                if not isinstance(module_dict, nn.ModuleDict):
                    continue
                adapter_modules_training.extend(
                    (adapter_module, adapter_module.training) for adapter_module in module_dict.values()
                )
        return adapter_modules_training

    @staticmethod
    def _restore_adapter_modules_training(adapter_modules_training: list[tuple[nn.Module, bool]]) -> None:
        for adapter_module, training in adapter_modules_training:
            adapter_module.train(training)

    def _enable_adapter_layers(self, enabled: bool = True) -> None:
        for module in self.model.modules():
            if isinstance(module, (BaseTunerLayer, AuxiliaryTrainingWrapper)):
                module.enable_adapters(enabled)

    def disable_adapter_layers(self) -> None:
        """
        Disable all adapters in-place.

        When disabling all adapters, the model output corresponds to the output of the base model.
        """
        # TODO: deprecate in favor of enable_adapters
        for active_adapter in self.active_adapters:
            bias_val = getattr(self.peft_config[active_adapter], "bias", "none")
            if bias_val != "none":
                msg = (
                    f"Careful, disabling adapter layers with bias configured to be '{bias_val}' does not produce the "
                    "same output as the base model would without adaption."
                )
                warnings.warn(msg)
        self._enable_adapter_layers(enabled=False)

    def enable_adapter_layers(self) -> None:
        """
        Enable all adapters in-place
        """
        # TODO: deprecate in favor of enable_adapters
        self._enable_adapter_layers(enabled=True)

    def delete_adapter(self, adapter_name: str) -> None:
        """
        Deletes an existing adapter.

        Args:
            adapter_name (str): Name of the adapter to be deleted.
        """
        if adapter_name not in list(self.peft_config.keys()):
            raise ValueError(f"Adapter {adapter_name} does not exist")
        _check_adapters_not_merged(self.model, adapter_name)
        del self.peft_config[adapter_name]

        new_adapter = delete_adapter(
            model=self.model, adapter_name=adapter_name, prefix=self.prefix, layer_cls=self.tuner_layer_cls
        )
        self.active_adapter = new_adapter or []

    def set_requires_grad(self, adapter_names: str | Sequence[str], requires_grad: bool = True) -> None:
        """
        Enable or disable gradients on the given adapter(s).

        Args:
            adapter_names (`str` or `Sequence[str]`):
                The name of the adapter(s) whose gradients should be enabled/disabled.
            requires_grad (`bool`, *optional*)
                Whether to enable (`True`, default) or disable (`False`).
        """
        set_requires_grad(self.model, adapter_names=adapter_names, requires_grad=requires_grad)

    def _check_new_adapter_config(self, config: PeftConfig) -> None:
        """
        A helper method to check the config of a new adapter being added.

        Raise a ValueError if there is something wrong with the config or if it conflicts with existing adapters.

        """
        if len(self.peft_config) <= 1:
            return

        # It is assumed that the config was added to self.peft_config *before* calling this check. We should thus never
        # encounter the error below. Still, it is better to verify this, or else subsequent checks could be incorrect.
        if not any(conf is config for conf in self.peft_config.values()):
            raise ValueError(
                "_check_new_peft_config was called incorrectly, this should not happen. Please open an issue and "
                "report the error: https://github.com/huggingface/peft/issues"
            )

        bias_values = [getattr(conf, "bias", "none") for conf in self.peft_config.values()]
        if sum(bias_value != "none" for bias_value in bias_values) > 1:
            raise ValueError(
                f"{self.__class__.__name__} supports only 1 adapter with bias. When using multiple adapters, "
                "set bias to 'none' for all adapters."
            )

    def _cast_adapter_dtype(self, adapter_name: str, autocast_adapter_dtype: bool = True) -> None:
        """
        A helper method to cast the adapter weights to the correct dtype.

        Currently, this only upcasts float16 and bfloat16 to float32.

        Args:
            adapter_name (`str`):
                The adapter name.
            autocast_adapter_dtype (`bool`, *optional*):
                Whether to autocast the adapter dtype. Defaults to `True`.

        """
        cast_adapter_dtype(self.model, adapter_name=adapter_name, autocast_adapter_dtype=autocast_adapter_dtype)

    def _check_merge_allowed(self, adapter_names: Optional[list[str]] = None):
        """Helper method to check whether the adapter can be merged.

        Raise a ValueError if it is not possible to merge the adapter with the given configuration.

        Args:
            adapter_names (`list[str]`, *optional*):
                The names of the adapters that will be merged. If `None`, the active adapters will be merged.
        """
        example_code = textwrap.dedent(
            """
            ```python
            from transformers import AutoModelForCausalLM

            # Load original tied model
            model = AutoModelForCausalLM.from_pretrained("google/gemma-2-2b-it", tie_word_embeddings=False)

            # Set the randomly initialized lm_head to the previously tied embeddings
            model.lm_head.weight.data = model.model.embed_tokens.weight.data.clone()

            # Save the untied model
            untied_model_dir = "dir/for/untied/model"
            model.save_pretrained(untied_model_dir)
            model.config.save_pretrained(untied_model_dir)

            # Now use the original model but in untied format
            model = AutoModelForCausalLM.from_pretrained(untied_model_dir)
            ```
            """
        )
        tied_target_modules = self._get_tied_target_modules(self.model)
        if tied_target_modules:
            warnings.warn(
                f"Model with `tie_word_embeddings=True` and the {tied_target_modules=} are part of the adapter. "
                "This can lead to complications. "
                "You can opt to merge the adapter after cloning the weights (to untie the embeddings). "
                "You can untie the embeddings by loading the model with `tie_word_embeddings=False`. For example:"
                + example_code
            )

        # A parametrized tensor is recomputed on every access, so merging into it would be silently lost. Check all
        # layers before merging, so that the model is not left half-merged when one of them is parametrized.
        parametrized_targets = {}
        named_modules = list(self.model.named_modules())
        module_names = {id(module): name for name, module in named_modules}
        for module_name, module in named_modules:
            if not isinstance(module, BaseTunerLayer):
                continue
            available_adapters = module._all_available_adapter_names()
            adapters_to_merge = module.active_adapters if adapter_names is None else adapter_names
            adapters_to_merge = [
                name for name in adapters_to_merge if name in available_adapters and name not in module.merged_adapters
            ]
            if not adapters_to_merge:
                continue

            base_layer = module.get_base_layer()
            for target in module.get_merge_targets(adapters_to_merge):
                if nn.utils.parametrize.is_parametrized(base_layer, target):
                    # nested tuner layers share a base layer, so only report each tensor once
                    base_layer_name = module_names.get(id(base_layer), module_name)
                    parametrized_targets.setdefault((id(base_layer), target), f"`{base_layer_name}.{target}`")

        if parametrized_targets:
            raise ValueError(
                "Cannot merge the adapters because the following tensors that they would be merged into are "
                f"parametrized: {', '.join(parametrized_targets.values())}. A parametrized tensor is recomputed on "
                "every access, so the merge would be silently lost. Remove the parametrizations first, e.g. with "
                "`torch.nn.utils.parametrize.remove_parametrizations(module, tensor_name, leave_parametrized=True)`."
            )

    def _unload_and_optionally_merge(
        self,
        merge: bool = True,
        progressbar: bool = False,
        safe_merge: bool = False,
        adapter_names: Optional[list[str]] = None,
    ) -> None:
        merged_before_unload = False
        if merge:
            self._check_merge_allowed(adapter_names=adapter_names)
            if adapter_names:
                # Reject ambiguous saved-module selections before merging or unloading any layers.
                for module in self.model.modules():
                    if isinstance(module, ModulesToSaveWrapper):
                        module.check_set_adapter(adapter_names)
            # Merge first so tied embeddings can be coordinated once, then unload the already merged layers.
            self._merge_tuner_layers(adapter_names=adapter_names, safe_merge=safe_merge)
            merged_before_unload = True

        # visit all modules except those inside tuner layers (e.g. lora_A), note that the tuner layers themselves must
        # be part of the list, as they are the ones being unloaded; a module lies inside a tuner layer if its parent
        # module or any ancestor thereof is a tuner layer
        tuner_layer_names = {key for key, module in self.model.named_modules() if isinstance(module, BaseTunerLayer)}
        key_list = [
            key
            for key, _ in self.model.named_modules()
            if not _is_key_under_prefixes(key.rpartition(".")[0], tuner_layer_names)
        ]
        desc = "Unloading " + ("and merging " if merge else "") + "model"
        for key in tqdm(key_list, disable=not progressbar, desc=desc):
            try:
                parent, target, target_name = _get_submodules(self.model, key)
            except AttributeError:
                continue
            with onload_layer(target):
                if hasattr(target, "unload_and_optionally_merge_module"):
                    # if layers have special unloading method, like MultiheadAttention, use that
                    unloaded_module = target.unload_and_optionally_merge_module(
                        merge=merge, safe_merge=safe_merge, adapter_names=adapter_names
                    )
                    self._replace_module(parent, target_name, unloaded_module, target)
                elif hasattr(target, "base_layer"):
                    if merge and not merged_before_unload:
                        target.merge(safe_merge=safe_merge, adapter_names=adapter_names)
                    self._replace_module(parent, target_name, target.get_base_layer(), target)

        # Clean up peft_config from the model since all PEFT modules have been removed.
        # This prevents spurious warnings when re-wrapping the model with get_peft_model().
        if hasattr(self.model, "peft_config"):
            del self.model.peft_config

        # If embeddings have diverged (e.g. after vocab resize), fix config to match actual state.
        if merge:
            model_config = self.get_model_config(self.model)
            if model_config.get("tie_word_embeddings"):
                try:
                    out_emb = self.model.get_output_embeddings()
                    in_emb = self.model.get_input_embeddings()
                    if (out_emb is not None) and (in_emb is not None):
                        out_w = getattr(out_emb, "weight", None)
                        in_w = getattr(in_emb, "weight", None)
                        if (out_w is not None) and (in_w is not None) and (out_w.data_ptr() != in_w.data_ptr()):
                            self.model.config.tie_word_embeddings = False
                            warnings.warn(
                                "Input and output embeddings are no longer tied after merging. "
                                "Setting `tie_word_embeddings=False` in the model config."
                            )
                except (NotImplementedError, AttributeError):
                    pass

        return self.model

    def merge_and_unload(
        self, progressbar: bool = False, safe_merge: bool = False, adapter_names: Optional[list[str]] = None
    ) -> torch.nn.Module:
        r"""
        This method merges the adapter layers into the base model.

        This is needed if someone wants to use the base model as a standalone model. The returned model has the same
        architecture as the original base model.

        It is important to assign the returned model to a variable and use it, this is not an in-place operation!

        Args:
            progressbar (`bool`):
                whether to show a progressbar indicating the unload and merge process (default: False).
            safe_merge (`bool`):
                whether to activate the safe merging check to check if there is any potential Nan in the adapter
                weights.
            adapter_names (`List[str]`, *optional*):
                The list of adapter names that should be merged. If None, all active adapters will be merged. Defaults
                to `None`.

        Example:

        ```py
        >>> from transformers import AutoModelForCausalLM
        >>> from peft import PeftModel

        >>> model_id = ...
        >>> base_model = AutoModelForCausalLM.from_pretrained(model_id)
        >>> peft_model_id = ...
        >>> model = PeftModel.from_pretrained(base_model, peft_model_id)
        >>> merged_model = model.merge_and_unload()
        ```
        """
        model = self._unload_and_optionally_merge(
            progressbar=progressbar, safe_merge=safe_merge, adapter_names=adapter_names
        )
        remove_runtime_checks(self.model)
        return model

    def unload(self) -> torch.nn.Module:
        """
        Return the base model by removing all the PEFT modules.

        It is important to assign the returned model to a variable and use it, this is not an in-place operation!
        """
        model = self._unload_and_optionally_merge(merge=False)
        remove_runtime_checks(self.model)
        return model

    def _check_target_module_compatiblity(self, peft_config: PeftConfig, model: nn.Module, target_name: str):
        """
        Prevent applying LoRA to incompatible modules in specific architectures (e.g., Mamba).
        """
        _check_lora_target_modules_mamba(peft_config, model, target_name)

    def _create_and_replace_parameter(
        self, peft_config, adapter_name, target, target_name, parent, current_key
    ) -> None:
        raise NotImplementedError(f"{self.__class__.__name__} does not support targeting nn.Parameter.")

    def inject_adapter(
        self,
        model: nn.Module,
        adapter_name: str,
        autocast_adapter_dtype: bool = True,
        low_cpu_mem_usage: bool = False,
        state_dict: Optional[dict[str, torch.Tensor]] = None,
    ) -> None:
        r"""
        Creates adapter layers and replaces the target modules with the adapter layers. This method is called under the
        hood by `peft.mapping.get_peft_model` if a non-prompt tuning adapter class is passed.

        The corresponding PEFT config is directly retrieved from the `peft_config` attribute of the BaseTuner class.

        Args:
            model (`nn.Module`):
                The model to be tuned.
            adapter_name (`str`):
                The adapter name.
            autocast_adapter_dtype (`bool`, *optional*):
                Whether to autocast the adapter dtype. Defaults to `True`.
            low_cpu_mem_usage (`bool`, `optional`, defaults to `False`):
                Create empty adapter weights on meta device. Useful to speed up the loading process.
            state_dict (`dict`, *optional*, defaults to `None`)
                If a state_dict is passed here, the adapters will be injected based on the entries of the state_dict.
                This can be useful when the exact `target_modules` of the PEFT method is unknown, for instance because
                the checkpoint was created without meta data. Note that the values from the state_dict are not used,
                only the keys are used to determine the correct layers that should be adapted.

        """
        ###################################
        # PREPARATION OF MODEL AND CONFIG #
        ###################################
        is_transformers_like_model = hasattr(getattr(model, "config", None), "model_type")
        if is_transformers_like_model:
            # For Transformers v5, some architectures were changed compared to v4, e.g. the MoE layers of Mixtral. To
            # still make it possible to load adapters trained with v4, we have to update the PEFT config so that the
            # right layers are targeted. Call this first and overwrite the peft_config to be sure that changes are
            # applied.
            from peft.utils.transformers_weight_conversion import (
                convert_peft_config_for_transformers,
                get_model_conversion_mapping,
            )

            weight_conversions = get_model_conversion_mapping(model)
            convert_peft_config_for_transformers(
                self.peft_config[adapter_name],
                model=model,
                conversions=weight_conversions,
            )

        peft_config = self.peft_config[adapter_name]
        excluded_modules = []
        unmatched_modules = []
        targeted_modules_from_peft_config: list[str] = []  # only relevant if state_dict is passed
        targets_to_tie: list[str] = []
        # Modules/parameters targeted by *this* adapter are collected locally and only merged into
        # self.targeted_module_names / self.targeted_parameter_names (deduplicated) after the checks below passed.
        targeted_module_names: list[str] = []
        targeted_parameter_names: list[str] = []
        # Note: If possible, all checks should be performed *at the start of this method*.
        # This way, we can raise early if something goes wrong, without leaving the model
        # in a bad (half-initialized) state.
        self._check_new_adapter_config(peft_config)

        self._check_tied_modules(model, peft_config)

        model_config = self.get_model_config(model)

        peft_config = self._prepare_adapter_config(peft_config, model_config)

        self._prepare_model(peft_config, model)

        if getattr(peft_config, "target_parameters", []) and state_dict:
            raise ValueError(
                "Trying to inject a PEFT adapter from a state_dict but the PEFT config uses `target_parameters`. This "
                "is not supported -- when using `target_parameters`, please inject the adapter without the state_dict."
            )

        named_modules = list(model.named_modules())
        key_list = [key for key, _ in named_modules]

        # Adding an adapter must not change the trainability of parameters that were already present. Some tuners
        # create their new adapter parameters before calling this method, so exclude those from the snapshot.
        existing_adapter_prefixes = []
        mapping_existing_parameter_requires_grad = []
        # Adapter creation calls set_adapter as part of its housekeeping. Preserve existing adapter module modes
        # because the new adapter's inference_mode must not change the behavior of adapters that were already present.
        existing_adapter_modules_training = self._get_adapter_modules_training(model)
        seen_parameters = set()
        for key, module in named_modules:
            if isinstance(module, BaseTunerLayer):
                existing_adapter_prefixes.append(key + ".")
            for parameter_name, parameter in module.named_parameters(recurse=False):
                full_name = f"{key}.{parameter_name}" if key else parameter_name
                if id(parameter) in seen_parameters:
                    continue
                seen_parameters.add(id(parameter))
                if f".{adapter_name}." not in full_name and not full_name.endswith(f".{adapter_name}"):
                    mapping_existing_parameter_requires_grad.append((parameter, parameter.requires_grad))

        if not existing_adapter_prefixes:
            # The first injection should freeze the base model instead of restoring its default trainability.
            mapping_existing_parameter_requires_grad = []

        uses_dummy_target_modules = getattr(peft_config, "target_modules", None) == DUMMY_TARGET_MODULES
        if uses_dummy_target_modules:
            # dummy adapter, we allow not matching any module
            named_modules = []
            key_list = []

        # update peft_config.target_modules if required
        peft_config = _maybe_include_all_linear_layers(peft_config, model)

        # This is an optimization to reduce the number of entries in the target_modules list. The reason is that in some
        # circumstances, target_modules can contain hundreds of entries. Since each target module is checked against
        # each module of the net (which can be thousands), this can become quite expensive when many adapters are being
        # added. Often, the target_modules can be condensed in such a case, which speeds up the process.
        # A context in which this can happen is when diffusers loads non-PEFT LoRAs. As there is no meta info on
        # target_modules in that case, they are just inferred by listing all keys from the state_dict, which can be
        # quite a lot. See: https://github.com/huggingface/diffusers/issues/9297
        # As there is a small chance for undiscovered bugs, we apply this optimization only if the list of
        # target_modules is sufficiently big.
        # We also exclude IA³ from this optimization. This is because IA³ has both target_modules and
        # feedforward_modules, which are coupled (the latter must be a subset). It would be possible to change the logic
        # to keep both in sync, but it's not quite trivial and probably not worth the effort. See #2429.
        if (
            isinstance(peft_config.target_modules, (list, set))
            and (len(peft_config.target_modules) >= MIN_TARGET_MODULES_FOR_OPTIMIZATION)
            and (peft_config.peft_type != PeftType.IA3)
        ):
            suffixes = tuple("." + suffix for suffix in peft_config.target_modules)
            names_no_target = [
                name for name in key_list if (name not in peft_config.target_modules) and not name.endswith(suffixes)
            ]
            new_target_modules = _find_minimal_target_modules(peft_config.target_modules, names_no_target)
            if len(new_target_modules) < len(peft_config.target_modules):
                peft_config.target_modules = new_target_modules

        ###############################
        # MATCHING & CREATING MODULES #
        ###############################

        # TODO: check if this the most robust way
        module_names: set[str] = set()
        if state_dict is not None:
            prefix = PEFT_TYPE_TO_PREFIX_MAPPING[peft_config.peft_type]
            # Find the module name from the state_dict. Also defensively remove '_orig_mod.', which might be inserted if
            # the model was torch.compiled beforehand
            module_names = {k.rsplit("." + prefix, 1)[0].removeprefix("_orig_mod.") for k in state_dict}

        # Discover all targets before mutating the model. This ensures that a late validation error, such as an
        # incompatible target module, cannot leave earlier targets partially injected.
        module_names_to_inject: list[str] = []
        for key, module in named_modules:
            if not key:
                continue

            # It is possible that we're adding an additional adapter, so if we encounter a key that clearly belongs to a
            # previous adapter we can skip here since we don't want to interfere with adapter internals. These are
            # adapter internals rather than user-excluded modules, so they are not added to excluded_modules.
            if any(key.startswith(adapter_key) for adapter_key in existing_adapter_prefixes):
                continue

            if state_dict is None:
                # normal mechanism: match the modules using the peft_config
                result = self._check_target_module_exists(peft_config, key)
                # If the module is a tied layer, then we skip injecting
                # any adapter here and tie it later to the adapter of the source layer.
                # In this loop we only add adapters to the source layer (eg: embed_tokens)
                # Only applicable if `ensure_weight_tying = True` for LoraConfig
                if self._check_tied_module_exists(peft_config, key):
                    targets_to_tie.append(key)
                    continue
                if isinstance(result, _ExcludedModule):
                    excluded_modules.append(key)
                elif not result:
                    unmatched_modules.append(key)
                else:
                    targeted_module_names.append(key)
                    module_names_to_inject.append(key)
            else:
                # defensively remove _orig_mod prefix in case the model is compiled
                key = key.removeprefix("_orig_mod.")
                # use the state_dict to match modules instead
                if key not in module_names:
                    unmatched_modules.append(key)
                else:
                    # If the module is a tied layer, then we skip injecting
                    # any adapter here and tie it later to the adapter of the source layer.
                    # In this loop we only add adapters to the source layer (eg: embed_tokens)
                    # Only applicable if `ensure_weight_tying = True` for LoraConfig
                    if self._check_tied_module_exists(peft_config, key):
                        targets_to_tie.append(key)
                        continue
                    targeted_module_names.append(key)
                    module_names_to_inject.append(key)

                # still record what would have been matched via the config so that the two results can be compared
                if self._check_target_module_exists(peft_config, key):
                    targeted_modules_from_peft_config.append(key)

        # Validate every discovered target while the model is still untouched. In particular, this catches
        # architecture-specific incompatibilities before any adapter layer is created.
        for key in module_names_to_inject + targets_to_tie:
            _, _, target_name = _get_submodules(model, key)
            self._check_target_module_compatiblity(peft_config, model, target_name)

        if getattr(peft_config, "target_parameters", []):
            # Validate potential collisions between targeted parameter names and targeted module names.
            target_parameter_names = set(peft_config.target_parameters)
            for module_name in module_names_to_inject + targets_to_tie:
                module = model.get_submodule(module_name)
                for parameter_name, _ in module.named_parameters(recurse=False):
                    key = f"{module_name}.{parameter_name}"
                    if (key in target_parameter_names) or any(
                        key.endswith(f".{target_name}") for target_name in target_parameter_names
                    ):
                        _raise_target_parameter_target_module_collision(module_name, module)

        if getattr(peft_config, "target_parameters", []):
            # Note: We don't need to check for no state_dict being passed, since we already checked this earlier.
            targeted_parameter_names = self._inject_parameters(
                peft_config=peft_config, model=model, adapter_name=adapter_name, low_cpu_mem_usage=low_cpu_mem_usage
            )

        # Keep tied targets after regular targets.
        targeted_module_names.extend(targets_to_tie)

        ####################
        # CHECK FOR ERRORS #
        ####################

        if state_dict is not None:
            # in case that the state_dict was used as source of truth and it resulted in different outcomes than what
            # would have been matched with the PEFT config, warn the user about that.
            targeted_set_from_peft_config = set(targeted_modules_from_peft_config)
            targeted_set_from_state_dict = set(targeted_module_names)
            diff_peft_config = targeted_set_from_peft_config - targeted_set_from_state_dict
            diff_state_dict = targeted_set_from_state_dict - targeted_set_from_peft_config
            warning_msg = ""
            if diff_peft_config or diff_state_dict:
                warning_msg = (
                    "While injecting the PEFT adapters, an inconsistency was discovered between the PEFT config and "
                    "the provided state_dict. This is not necessarily an issue and can be ignored if this was the "
                    "intent. "
                )
            if diff_peft_config:
                warning_msg += (
                    f"The PEFT config contained these additional target modules: {sorted(diff_peft_config)}. "
                )
            if diff_state_dict:
                warning_msg += f"The state_dict contained these additional target modules: {sorted(diff_state_dict)}. "
            if warning_msg:
                warnings.warn(warning_msg, RuntimeWarning)

        if not targeted_module_names and not targeted_parameter_names and not uses_dummy_target_modules:
            if excluded_modules and not unmatched_modules:
                # All targeted modules were excluded
                raise NoMatchingPeftModuleError(
                    "All modules were excluded. This is likely unintended. "
                    "Check your `target_modules`, `exclude_modules` and `modules_to_save` configuration."
                )
            elif not excluded_modules and unmatched_modules and not peft_config.target_modules:
                raise NoMatchingPeftModuleError(
                    "No `target_modules` passed but also no `target_parameters` found. Please check the values for "
                    "these arguments."
                )
            elif not excluded_modules and unmatched_modules:
                # None of the targeted modules matched
                error_msg = (
                    f"Target modules {peft_config.target_modules} not found in the base model. "
                    f"Please check the target modules and try again."
                )
                if getattr(peft_config, "layers_to_transform", None) is not None:
                    error_msg += f" Note: You specified 'layers_to_transform': {peft_config.layers_to_transform}."
                if getattr(peft_config, "layers_pattern", None) is not None:
                    error_msg += f" You also specified 'layers_pattern': {peft_config.layers_pattern}."
                raise NoMatchingPeftModuleError(error_msg)
            else:
                # Some modules did not match and some matched but were excluded
                error_msg = (
                    "No modules were targeted for adaptation. "
                    "This might be caused by a combination of mismatched target modules and excluded modules. "
                    "Please check your `target_modules` and `exclude_modules` configuration. You may also have "
                    "only targeted modules that are marked to be saved (`modules_to_save`)."
                )
                if getattr(peft_config, "layers_to_transform", None) is not None:
                    error_msg += f" Note: You specified 'layers_to_transform': {peft_config.layers_to_transform}."
                if getattr(peft_config, "layers_pattern", None) is not None:
                    error_msg += f" You also specified 'layers_pattern': {peft_config.layers_pattern}."
                raise NoMatchingPeftModuleError(error_msg)

        elif hasattr(peft_config, "exclude_modules") and peft_config.exclude_modules and not excluded_modules:
            # exclude_modules was passed but was not used
            warnings.warn(
                f"You have passed exclude_modules={peft_config.exclude_modules} but no modules were excluded. "
                "Please check that exclude_modules was set correctly."
            )

        elif not uses_dummy_target_modules:
            # If we landed here, it means that at least one module or parameter was adapted, so let's not raise an
            # error. However, let's warn the user if it seems like
            # - they wanted to match a module but there was no match
            # - they wanted to match a parameter but there was no match
            if peft_config.target_modules and not targeted_module_names:
                warnings.warn(
                    f"target_modules={peft_config.target_modules} were set but no module was matched.", RuntimeWarning
                )
            elif getattr(peft_config, "target_parameters", []) and not targeted_parameter_names:
                warnings.warn(
                    f"target_parameters={peft_config.target_parameters} were set but no parameter was matched.",
                    RuntimeWarning,
                )

        # Warn about rank_pattern / alpha_pattern entries that matched no targeted module or parameter. The
        # matching semantics are identical to `get_pattern_key`.
        targeted_names = targeted_module_names + targeted_parameter_names
        for pattern_attr in ("rank_pattern", "alpha_pattern"):
            patterns = getattr(peft_config, pattern_attr, None)
            if not patterns:
                continue
            matched = {
                pattern_key
                for pattern_key in patterns
                if any(re.match(rf"(.*\.)?({pattern_key})$", name) for name in targeted_names)
            }
            unmatched = sorted(set(patterns) - matched)
            if unmatched:
                warnings.warn(
                    f"The following {pattern_attr} keys did not match any targeted module or parameter and were "
                    f"ignored: {unmatched}.",
                    RuntimeWarning,
                )

        # Now that the checks passed, merge this adapter's matches into the tuner-level bookkeeping. Duplicates
        # are skipped so that names stay unique when several adapters target the same modules.
        _extend_unique(self.targeted_module_names, targeted_module_names)
        _extend_unique(self.targeted_parameter_names, targeted_parameter_names)

        # Only mutate the model after all target discovery and validation has completed. The module names were
        # collected from the pre-injection module tree, so newly created adapter modules cannot be targeted recursively.
        for key in module_names_to_inject:
            parent, target, target_name = _get_submodules(model, key)
            ctx = init_empty_weights if low_cpu_mem_usage else nullcontext
            with ctx():
                self._create_and_replace(peft_config, adapter_name, target, target_name, parent, current_key=key)

        for key in targets_to_tie:
            parent, target, target_name = _get_submodules(model, key)
            ctx = init_empty_weights if low_cpu_mem_usage else nullcontext
            with ctx():
                self._create_and_replace(peft_config, adapter_name, target, target_name, parent, current_key=key)

        ################
        # HOUSEKEEPING #
        ################

        # It's important to set the adapter here (again), because otherwise it can happen that if a 2nd adapter is
        # added, and it targets different layer(s) than the first adapter (which is active), then those different
        # layers will be activated, which we don't want.
        self.set_adapter(self.active_adapters, inference_mode=peft_config.inference_mode)
        self._mark_only_adapters_as_trainable(model)

        set_additional_trainable_modules(
            model=model,
            peft_config=peft_config,
            model_config=BaseTuner.get_model_config(self),
            adapter_name=adapter_name,
            activate_adapter=adapter_name in self.active_adapters,
        )

        # Restore existing adapter training state after housekeeping, then initialize the newly added adapter from its config.
        self._restore_adapter_modules_training(existing_adapter_modules_training)
        for module in model.modules():
            if isinstance(module, BaseTunerLayer):
                module.set_training(adapter_name, not peft_config.inference_mode)

        for parameter, requires_grad in mapping_existing_parameter_requires_grad:
            parameter.requires_grad = requires_grad

        # the new adapter may have wrapped a module that a runtime check observes, the check must see the outermost module
        move_runtime_checks(model)

    def _inject_parameters(
        self, peft_config: PeftConfig, model: nn.Module, adapter_name: str, low_cpu_mem_usage: bool
    ) -> list[str]:
        """Inject layers based on peft_config.target_modules"""
        targeted_parameter_names: list[str] = []

        def strip_base_layer_from_name(module_name):
            # It is possible that the layer is already a PEFT layer and needs updating with a new adapter. In this case,
            # the name of parameter would be something like `model.layers.0.experts.base_layer.weight`, i.e. there is a
            # "base_layer" inserted in the name. We need to remove that, otherwise we won't be able to match correctly
            # (in this case, "experts.weight" would not match).
            name = ".base_layer"
            while name in module_name:
                prefix, _, suffix = module_name.rpartition(name)
                module_name = prefix + suffix
            return module_name

        def find_existing_param_wrapper(module, parameter_name):
            # When adding a further adapter, the parameter may already be wrapped by a (possibly nested) ParamWrapper
            # that was created for a previous adapter. In that case, return that wrapper so the new adapter can be added
            # to it (via update_layer) instead of nesting yet another wrapper.
            while isinstance(module, BaseTunerLayer) and (module.__class__.__name__ == "ParamWrapper"):
                if module.parameter_name == parameter_name:
                    return module
                module = module.base_layer
            return None

        def create_and_replace_param(module_name, key, param_name):
            # helper function to avoid duplication
            if module_name == "":
                # nn.Parameters that are registered directly on the top-level module (i.e. the module passed to
                # get_peft_model) cannot be targeted. Wrapping the parameter would require replacing the module that
                # holds it with lora.ParamWrapper, but that module is its own parent, so the wrapper ends up registered
                # as a submodule of the very module it wraps. This creates a cyclic module graph, resulting in an error.
                raise ValueError(
                    f"Targeting an nn.Parameter on the top-level module is not supported (parameter '{param_name}'). "
                )

            parent, target, target_name = _get_submodules(model, module_name)
            unwrapped_module_name = strip_base_layer_from_name(module_name)
            unwrapped_module = model.get_submodule(unwrapped_module_name)
            # use the class name for checking to avoid circular import
            if isinstance(unwrapped_module, BaseTunerLayer) and unwrapped_module.__class__.__name__ != "ParamWrapper":
                _raise_target_parameter_target_module_collision(unwrapped_module_name, target)

            short_param_name = param_name.rpartition(".")[-1]  # "foo.bar.gate_up_proj" -> "gate_up_proj"
            # If a previous adapter already wraps this parameter, reuse that wrapper instead of nesting a new one.
            existing_wrapper = find_existing_param_wrapper(unwrapped_module, short_param_name)
            if existing_wrapper is not None:
                target = existing_wrapper

            self._check_target_module_compatiblity(peft_config, model, target_name)
            ctx = init_empty_weights if low_cpu_mem_usage else nullcontext
            with ctx():
                self._create_and_replace(
                    peft_config,
                    adapter_name,
                    target,
                    target_name,
                    parent,
                    current_key=key,
                    parameter_name=short_param_name,
                )

        # TODO very simple matching, might not cover all use cases
        unsorted_target_names = set(peft_config.target_parameters)
        # As the order of matching can influence the nesting of multiple params on the same module, ensure determinism
        # by sorting.
        target_names = sorted(unsorted_target_names)
        for module_name, module in model.named_modules():
            if hasattr(module, "parametrizations"):
                # Deal with the case that the parameter is already parametrized. The issue is that we would not be able
                # to match `f"{module_name}.{param_name}"`, as the parameter is now something like
                # `module.parametrization.weight`.
                for key in target_names:
                    target_module_name, _, param_name = key.rpartition(".")
                    if target_module_name != module_name:
                        continue
                    if getattr(module, param_name, None) is None:
                        continue
                    create_and_replace_param(module_name, key, param_name)
                    targeted_parameter_names.append(key)
            else:
                # Standard case: the parameter is not already parametrized. Note, however, that the model could already
                # be nested with lora.ParamWrapper, as this is how we allow targeting multiple Parameters on the same
                # module.
                unwrapped_module_name = strip_base_layer_from_name(module_name)
                # we're interested in finding the "lowest" module that contains the parameter, hence recurse=False
                for param_name, param in module.named_parameters(recurse=False):
                    key = f"{unwrapped_module_name}.{param_name}"
                    if (key in target_names) or any(key.endswith(f".{target_key}") for target_key in target_names):
                        # Note: We use the unwrapped_module_name to check if the key matches, but we use the module_name for
                        # replacement, since we want to replace the wrapped module.
                        create_and_replace_param(module_name, key, param_name)
                        targeted_parameter_names.append(key)

        return targeted_parameter_names

    def _replace_module(self, parent, child_name, new_module, child) -> None:
        """
        Replace the sub-module of a given module with a new PEFT module.

        This also deals with device placement of the new module to be in line with the child module.

        Args:
            parent (`nn.Module`):
                The parent module on which the replacement should take place.
            child_name (`str`):
                The name of the child module to be replaced.
            new_module (`nn.Module`):
                The new PEFT module.
            child (`nn.Module`):
                The original child module that is being replaced.

        """
        setattr(parent, child_name, new_module)
        # It's not necessary to set requires_grad here, as that is handled by
        # _mark_only_adapters_as_trainable

        if isinstance(child, AuxiliaryTrainingWrapper):
            # When unloading an auxiliary wrapper like ModulesToSaveWrapper, new_module is the module returned by the
            # wrapper and there is nothing to copy over. The wrapper forwards attribute access to the active adapter's
            # copy, so copying the weight would overwrite the weight of the original module with the trained one, or
            # fail if the module has no weight, e.g. RobertaClassificationHead.
            return

        # child layer wraps the original module, unpack it
        if hasattr(child, "base_layer"):
            child = child.base_layer

        if not hasattr(new_module, "base_layer"):
            new_module.weight = child.weight
            if hasattr(child, "bias"):
                new_module.bias = child.bias

        if getattr(child, "state", None) is not None:
            if hasattr(new_module, "base_layer"):
                new_module.base_layer.state = child.state
            else:
                new_module.state = child.state
            new_module.to(child.weight.device)

        meta = torch.device("meta")
        # dispatch to correct device
        for name, module in new_module.named_modules():
            if self.prefix in name:
                if hasattr(child, "qweight"):
                    weight = child.qweight
                elif hasattr(child, "W_q"):
                    # TODO: Remove HQQ device placement in PEFT v1.2.
                    weight = child.W_q
                elif hasattr(child, "weight"):
                    weight = child.weight
                elif getattr(child, "in_proj_weight", None) is not None:  # MHA
                    weight = child.in_proj_weight
                else:
                    weight = next(child.parameters())

                if not any(p.device == meta for p in module.parameters()):
                    module.to(weight.device)

    def _pending_adapters_to_merge(self, module: BaseTunerLayer, adapter_names: Optional[list[str]]) -> list[str]:
        names = module.active_adapters if adapter_names is None else adapter_names
        available = set(module._all_available_adapter_names())
        merged = set(module.merged_adapters)
        return [name for name in names if name in available and name not in merged]

    def _iter_shared_weight_groups(self) -> list[list[tuple[str, nn.Module, nn.Module]]]:
        """Group top-level modules that share the same base weight tensor.

        Each entry is `(name, module, weight_holder)`, where `weight_holder` is the module that owns `.weight`. Tuner
        internals such as `base_layer` are skipped so a wrapped embedding is counted once.
        """
        tuner_layer_names = {key for key, module in self.model.named_modules() if isinstance(module, BaseTunerLayer)}
        groups: dict[tuple, list[tuple[str, nn.Module, nn.Module]]] = {}
        for name, module in self.model.named_modules():
            if name and _is_key_under_prefixes(name.rpartition(".")[0], tuner_layer_names):
                continue
            holder = module.get_base_layer() if isinstance(module, BaseTunerLayer) else module
            weight = getattr(holder, "weight", None)
            if not isinstance(weight, torch.Tensor) or weight.is_meta:
                continue
            # Sharded DTensors can report colliding local pointers, and tied embeddings are plain tensors.
            if getattr(weight, "device_mesh", None) is not None:
                continue
            key = (weight.data_ptr(), tuple(weight.shape), weight.dtype, weight.device)
            groups.setdefault(key, []).append((name, module, holder))
        return [group for group in groups.values() if len(group) > 1]

    def _aliases_share_merge_update(
        self,
        left: nn.Module,
        right: nn.Module,
        adapter_names: Optional[list[str]],
    ) -> bool:
        left_pending = self._pending_adapters_to_merge(left, adapter_names) if isinstance(left, BaseTunerLayer) else []
        right_pending = (
            self._pending_adapters_to_merge(right, adapter_names) if isinstance(right, BaseTunerLayer) else []
        )
        if not left_pending and not right_pending:
            return True
        if left_pending != right_pending:
            return False
        if not isinstance(left, BaseTunerLayer) or not isinstance(right, BaseTunerLayer):
            return False

        for module in (left, right):
            variants = getattr(module, "lora_variant", None) or {}
            if any(adapter in variants for adapter in left_pending) or not hasattr(module, "get_delta_weight"):
                # Variants such as DoRA keep per-layer state that is not tied with the LoRA weights.
                return False

        with onload_layer(left):
            references = {adapter: left.get_delta_weight(adapter) for adapter in left_pending}
        with onload_layer(right):
            for adapter in left_pending:
                reference = references[adapter]
                delta = right.get_delta_weight(adapter)
                if delta.shape != reference.shape:
                    return False
                if delta.dtype != reference.dtype or delta.device != reference.device:
                    delta = delta.to(device=reference.device, dtype=reference.dtype)
                if not torch.equal(delta, reference):
                    return False
        return True

    def _cluster_shared_weight_group(
        self, group: list[tuple[str, nn.Module, nn.Module]], adapter_names: Optional[list[str]]
    ) -> list[list[tuple[str, nn.Module, nn.Module]]]:
        clusters: list[list[tuple[str, nn.Module, nn.Module]]] = []
        for alias in group:
            for cluster in clusters:
                if self._aliases_share_merge_update(alias[1], cluster[0][1], adapter_names):
                    cluster.append(alias)
                    break
            else:
                clusters.append([alias])
        return clusters

    def _split_shared_weight_clusters(self, clusters: list[list[tuple[str, nn.Module, nn.Module]]]) -> None:
        holders = [holder for cluster in clusters for _, _, holder in cluster]
        canonical = holders[0].weight
        # Keep the original tensor for the first cluster and give every other cluster its own copy.
        for cluster in clusters[1:]:
            clone = nn.Parameter(canonical.detach().clone(), requires_grad=canonical.requires_grad)
            for _, _, holder in cluster:
                holder.weight = clone
        split_groups = getattr(self, "_tied_weight_split_groups", None)
        if split_groups is None:
            split_groups = []
            self._tied_weight_split_groups = split_groups
        split_groups.append(holders)
        # After the aliases no longer share a tensor, each tuner layer has to merge and unmerge on its own.
        followers = getattr(self, "_tied_merge_followers", None)
        if followers:
            for holder_group in clusters:
                for _, module, _ in holder_group:
                    followers.discard(id(module))

    def _prepare_tied_weights_for_merge(self, adapter_names: Optional[list[str]]) -> set[int]:
        """Coordinate merging of layers that share a base weight.

        Tied embeddings store one tensor for `embed_tokens` and `lm_head`. Merging each wrapper independently would
        apply the same update twice. Aliases that need the same merged weight keep sharing one tensor and apply the
        update once. Aliases that need different weights receive their own copy of the tensor.

        Returns:
            The `id`s of tuner layers that must not write the shared weight themselves.
        """
        followers: set[int] = set()
        for group in self._iter_shared_weight_groups():
            pending_tuners = [
                module
                for _, module, _ in group
                if isinstance(module, BaseTunerLayer) and self._pending_adapters_to_merge(module, adapter_names)
            ]
            if not pending_tuners:
                continue

            clusters = self._cluster_shared_weight_group(group, adapter_names)
            if len(clusters) > 1:
                self._split_shared_weight_clusters(clusters)

            for cluster in clusters:
                cluster_tuners = [
                    module
                    for _, module, _ in cluster
                    if isinstance(module, BaseTunerLayer) and self._pending_adapters_to_merge(module, adapter_names)
                ]
                if len(cluster_tuners) < 2:
                    continue
                representative = cluster_tuners[0]
                followers.update(id(tuner) for tuner in cluster_tuners if tuner is not representative)
        return followers

    def _mark_tied_follower_merged(self, module: BaseTunerLayer, adapter_names: Optional[list[str]]) -> None:
        for adapter_name in self._pending_adapters_to_merge(module, adapter_names):
            module.merged_adapters.append(adapter_name)

    def _merge_tuner_layers(
        self,
        adapter_names: Optional[list[str]] = None,
        safe_merge: bool = False,
        layers: Optional[list[BaseTunerLayer]] = None,
    ) -> None:
        stored_followers = getattr(self, "_tied_merge_followers", None)
        if stored_followers is None:
            stored_followers = set()
            self._tied_merge_followers = stored_followers
        followers = self._prepare_tied_weights_for_merge(adapter_names)
        stored_followers.update(followers)

        if layers is None:
            layers = [module for module in self.model.modules() if isinstance(module, BaseTunerLayer)]

        # Apply the shared update first, then mark the tied aliases so a failed merge cannot leave them flagged.
        for module in layers:
            if id(module) in stored_followers:
                continue
            with onload_layer(module):
                module.merge(adapter_names=adapter_names, safe_merge=safe_merge)
        for module in layers:
            if id(module) in stored_followers:
                with onload_layer(module):
                    self._mark_tied_follower_merged(module, adapter_names)

    def _retie_split_weights(self) -> None:
        for holders in getattr(self, "_tied_weight_split_groups", []):
            canonical = holders[0].weight
            for holder in holders[1:]:
                holder.weight = canonical
        self._tied_weight_split_groups = []

    def merge_adapter(self, adapter_names: Optional[list[str]] = None, safe_merge: bool = False) -> None:
        """
        This method merges the adapter layers into the base model.

        Merging adapters can lead to a speed up of the forward pass. A copy of the adapter weights is still kept in
        memory, which is required to unmerge the adapters. In order to merge the adapter weights without keeping them
        in memory, please call `merge_and_unload`.

        Once a layer has merged adapter weights, its forward pass uses only those weights. Therefore, if
        `adapter_names` does not cover all active adapters, the remaining active adapters are silently not applied,
        even though they are still reported as active. Either merge all active adapters or call `unmerge_adapter`
        first. Note that this behavior is planned to change in the v1.0 release.

        Args:
            adapter_names (`list[str]`, *optional*):
                The list of adapter names that should be merged. If `None`, all active adapters will be merged.
                Defaults to `None`.
            safe_merge (`bool`, *optional*):
                If `True`, the merge operation will be performed in a copy of the original weights and check for NaNs
                before merging the weights. This is useful if you want to check if the merge operation will produce
                NaNs. Defaults to `False`.
        """
        # TODO: update docstring about the interaction of active/merged adapters for PEFT v1.0
        # Note: The order of arguments here is:
        #   adapter_names, safe_merge
        # For layer.merge, the order is:
        #   safe_merge, adapter_names
        # This is not so nice but this method here started with only adapter_names, thus putting safe_merge first would
        # be a backwards incompatible change.
        self._check_merge_allowed(adapter_names=adapter_names)
        self._merge_tuner_layers(adapter_names=adapter_names, safe_merge=safe_merge)

    def unmerge_adapter(self):
        """
        This method unmerges all merged adapter layers from the base model.
        """
        followers = getattr(self, "_tied_merge_followers", set())
        for module in self.model.modules():
            if isinstance(module, BaseTunerLayer):
                with onload_layer(module):
                    if id(module) in followers:
                        # The shared weight was updated through the representative tied layer.
                        module.merged_adapters.clear()
                    else:
                        module.unmerge()
        self._tied_merge_followers = set()
        self._retie_split_weights()

    def set_adapter(self, adapter_name: str | list[str], inference_mode: bool = False) -> None:
        """Set the active adapter(s).

        Args:
            adapter_name (str, list[str]):
                The name(s) of the adapter(s) to set as active
            inference_mode (bool, optional):
                 Whether the activated adapter should be frozen (i.e. `requires_grad=False`). Default is False.
        """
        set_adapter(
            self.model, adapter_name=adapter_name, inference_mode=inference_mode, layer_cls=self.tuner_layer_cls
        )
        self.active_adapter = adapter_name

    @staticmethod
    def get_model_config(model: nn.Module) -> dict:
        """
        This method gets the config from a model in dictionary form. If model has not attribute config, then this
        method returns a default config.

        Args:
            model (`nn.Module`):
                Model to get the config from.
        """
        model_config = getattr(model, "config", DUMMY_MODEL_CONFIG)
        if hasattr(model_config, "to_dict"):
            model_config = model_config.to_dict()
        elif dataclasses.is_dataclass(model_config):
            model_config = dataclasses.asdict(model_config)
        return model_config

    def _get_tied_target_modules(self, model: nn.Module) -> list[str]:
        tied_target_modules = []
        model_config = self.get_model_config(model)
        if model_config.get("tie_word_embeddings"):
            for target_module in self.targeted_module_names:
                # This potentially yields false positives since we're just looking at the layer names. So if we use a
                # model that uses weight-tying of lm_head and embed_tokens, a third, unrelated, layer which is
                # unfortunately named so that it is in EMBEDDING_LAYER_NAMES will be falsely reported here as well.
                if target_module.split(".")[-1] in EMBEDDING_LAYER_NAMES:
                    tied_target_modules.append(target_module)
        return tied_target_modules

    def _get_module_names_tied_with_embedding(self) -> list[str]:
        return _get_module_names_tied_with_embedding(self)

    def _add_modules_to_save_to_tie(self, peft_config, tied_weight_keys):
        """
        This method adds modules to tie to `peft_config` so that those modules can be tied downstream. By default this
        method raises a warning, and each tuner class extending `BaseTuner` can choose to implement this.

        Check `peft.tuners.lora.LoraModel._add_modules_to_save_to_tie` for an example.
        """
        warnings.warn(warn_msg_weight_tying)

    def _add_targets_to_tie(self, peft_config, tied_weight_keys):
        """
        This method adds targets to tie to `peft_config` so that those modules can be tied downstream. By default this
        method raises a warning, and each tuner class extending `BaseTuner` can choose to implement this.

        Check `peft.tuners.lora.LoraModel._add_targets_to_tie` for an example.
        """
        warnings.warn(warn_msg_weight_tying)

    def _check_tied_modules(self, model: nn.Module, peft_config):
        """
        Checks if any of the tied layers are targeted via `modules_to_save` or `target_modules`. Updates the
        `peft_config` in place with any layers/adapters that needs to be tied
        """
        modules_to_save = set(getattr(peft_config, "modules_to_save", []) or [])
        # `EMBEDDING_LAYER_NAMES` contains only the stripped name of the module
        # eg: To get a match for model.embed_tokens, we need to extract `embed_tokens`
        is_embedding_to_save = any(m.split(".")[-1] in EMBEDDING_LAYER_NAMES for m in modules_to_save)

        raw_target_modules = getattr(peft_config, "target_modules", None)
        if isinstance(raw_target_modules, str):
            is_embedding_in_target = any(
                match_target_against_key(raw_target_modules, m) for m in EMBEDDING_LAYER_NAMES
            )
        else:
            target_modules = set(raw_target_modules or [])
            # `EMBEDDING_LAYER_NAMES` contains only the stripped name of the module
            # eg: To get a match for model.embed_tokens, we need to extract `embed_tokens`
            is_embedding_in_target = any(m.split(".")[-1] in EMBEDDING_LAYER_NAMES for m in target_modules)

        tied_weight_keys = self._get_module_names_tied_with_embedding()

        if getattr(peft_config, "ensure_weight_tying", False):
            if tied_weight_keys:
                if is_embedding_to_save:
                    self._add_modules_to_save_to_tie(peft_config, tied_weight_keys)
                elif is_embedding_in_target:
                    self._add_targets_to_tie(peft_config, tied_weight_keys)
                else:
                    warnings.warn(
                        "You have requested `ensure_weight_tying`, but no tied modules are added in either "
                        "`modules_to_save` or `target_modules`"
                    )
            else:
                warnings.warn("You have requested `ensure_weight_tying`, but no tied modules were found in the model")

        elif (is_embedding_to_save or is_embedding_in_target) and tied_weight_keys:
            if hasattr(peft_config, "ensure_weight_tying"):
                msg = (
                    "Model has `tie_word_embeddings=True` and a tied layer is part of the adapter, "
                    "but `ensure_weight_tying` is not set to True. "
                    "This can lead to complications, for example when merging the adapter "
                    "or converting your model to formats other than safetensors. "
                    "Check the discussion here: https://github.com/huggingface/peft/issues/2777"
                )
                warnings.warn(msg)
            else:
                msg = (
                    "Model has `tie_word_embeddings=True` and a tied layer is part of the adapter, "
                    "but no implementation exists to tie the adapters. "
                    "This can lead to complications, for example when merging the adapter "
                    "or converting your model to formats other than safetensors. "
                    "Check the discussion here: https://github.com/huggingface/peft/issues/2777"
                )
                warnings.warn(msg)

    def supports_lora_conversion(self, adapter_name: str = "default") -> bool:
        """
        Whether it is possible for the adapter of this model to be converted to LoRA.

        Normally, this works if the PEFT method is additive, i.e. W' = W_base + delta_weight.
        """
        return all(
            module.supports_lora_conversion() for module in self.modules() if isinstance(module, BaseTunerLayer)
        )

    ############################
    # State dict serialization #
    ############################

    # These classmethods define how the state_dict of this PEFT method is converted between the format of the model
    # (which includes the adapter name in the keys) and the format of the checkpoint (which is independent of the
    # adapter name). The conversion is split into two concerns that can be overridden independently:
    #
    # - selection: which entries belong to the given adapter and with which values they are saved
    #   (`_get_adapter_state_dict`; `_get_learnable_bias_state_dict` deals with cases like bias="all" or
    #   bias="<peft-method>_only" if the PEFT method supports that)
    # - key translation: how a single model state_dict key maps to the adapter-name-independent checkpoint key
    #   (`_remove_adapter_name_from_key`; overridden e.g. by VB-LoRA and PEANuT due to their special key formats)
    #
    # Loading (`_remap_adapter_state_dict_for_load`) builds the inverse key mapping from the very same
    # `_remove_adapter_name_from_key`, so saving and loading are symmetric by construction: a method that overrides
    # the key translation automatically loads what it saves, without having to keep two separate pieces of remapping
    # logic in sync.
    #
    # They are classmethods since they must also work with models that only have the PEFT layers injected but are not
    # themselves BaseTuner instances (see `inject_adapter_in_model`); dispatch happens via
    # `PEFT_TYPE_TO_TUNER_MAPPING` based on the PEFT type of the config. These hooks are internal API and are called
    # by `get_peft_model_state_dict` and `set_peft_model_state_dict`, which take care of the method-agnostic parts
    # (auxiliary modules, embeddings, prefix handling, etc.).

    @classmethod
    def _get_adapter_state_dict(
        cls,
        model: nn.Module,
        config: PeftConfig,
        adapter_name: str,
        state_dict: dict[str, torch.Tensor],
        unwanted_adapter_names: list[str],
    ) -> dict[str, torch.Tensor]:
        """
        Select the entries belonging to this PEFT method from the model state_dict.

        The entries are determined structurally by visiting the tuner layers of the model instead of only matching the
        key names against `cls.prefix`, so that a base model module whose name happens to contain the prefix is not
        included. The passed state_dict is already filtered to exclude the other adapters and the returned state_dict
        still contains the adapter name in its keys, it is removed later via `_remove_adapter_name_from_key`.

        Note that the returned keys still contain the adapter name. They must round-trip through
        `_remove_adapter_name_from_key`, as loading relies on that correspondence to remap the checkpoint keys back to
        the model keys. If an override renames keys beyond what `_remove_adapter_name_from_key` does (see the DoRA
        handling in LoRA, which additionally strips a ".weight" suffix), the inverse rename must be applied in
        `_remap_adapter_state_dict_for_load` before calling super().

        As an example, the returned keys could look like this:

        `['base_model.model.lin0.<peft_method_param_name>.<adapter_name>', ...]`
        """
        prefixes = _get_tuner_state_dict_key_prefixes(model)
        to_return = _filter_state_dict_by_key_prefixes(state_dict, prefixes)
        to_return.update(cls._get_learnable_bias_state_dict(model, state_dict, config))
        return to_return

    @classmethod
    def _get_learnable_bias_state_dict(
        cls, model: nn.Module, state_dict: dict[str, torch.Tensor], config: PeftConfig
    ) -> dict[str, torch.Tensor]:
        bias = getattr(config, "bias", "none")
        if bias == "none":
            return {}

        if bias == "all":
            # note: the state_dict of an FSDP model already removes the _fsdp_wrapped_module prefix, so no extra
            # handling is needed
            return {k: v for k, v in state_dict.items() if (k == "bias") or k.endswith(".bias")}

        bias_state_dict = {}
        if bias.endswith("_only"):  # e.g. 'lora_only'
            for module_name, module in model.named_modules():
                module_name = remove_torch_wrapper_names(module_name)
                if not isinstance(module, BaseTunerLayer):
                    continue
                # the bias of the targeted module is located on the base layer of the tuner layer
                bias_name = f"{module_name}.base_layer.bias" if module_name else "base_layer.bias"
                if bias_name in state_dict:
                    bias_state_dict[bias_name] = state_dict[bias_name]
        return bias_state_dict

    @classmethod
    def _remove_adapter_name_from_key(cls, key: str, adapter_name: str) -> str:
        """Map a key of the model state_dict to the corresponding key of the checkpoint state_dict, i.e. with the
        adapter name removed.

        This per-key mapping defines the correspondence between model keys and checkpoint keys and is used in both
        directions: on saving it is applied to the selected keys, on loading it is applied to the model keys to build
        the inverse mapping (see `_remap_adapter_state_dict_for_load`). It should therefore be a pure function of the
        passed key and adapter name.

        As an example, the returned keys could look like this:

        - before: `'base_model.model.lin0.<peft_method_param_name>.<adapter_name>'`
        -  after: `'base_model.model.lin0.<peft_method_param_name>'`
        """
        return _remove_adapter_name_from_state_dict_key(key, adapter_name)

    @classmethod
    def _remap_adapter_state_dict_for_load(
        cls,
        model: nn.Module,
        config: PeftConfig,
        adapter_name: str,
        state_dict: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """
        Remap the keys of a checkpoint state_dict (which is independent of the adapter name) to fit the model (whose
        keys contain the adapter name) and apply method-specific conversions.

        The mapping is built structurally by enumerating the adapter parameters of the model and computing the
        corresponding checkpoint key for each of them via `_remove_adapter_name_from_key`, guaranteeing that saving and
        loading are symmetric. Checkpoint entries with no corresponding adapter parameter (e.g. saved biases or
        embedding weights) are passed through unchanged.

        As an example, the returned keys could look like this:
        - before: `['base_model.model.lin0.<peft_method_param_name>', ...]`
        -  after: `['base_model.model.lin0.<peft_method_param_name>.<adapter_name>', ...]`
        """
        prefixes = _get_tuner_state_dict_key_prefixes(model, adapter_name=adapter_name)
        checkpoint_key_to_model_key = {}
        peft_prefix = "base_model.model."
        for model_key in _filter_state_dict_by_key_prefixes(model.state_dict(), prefixes):
            # create the reverse mapping
            checkpoint_key = cls._remove_adapter_name_from_key(model_key, adapter_name)
            checkpoint_key_to_model_key[checkpoint_key] = model_key
            if not model_key.startswith(peft_prefix):
                # The model keys only contain the prefix if the model is wrapped in a PeftModel. When the PEFT layers
                # were injected directly into the model via {get,set}_peft_model_state_dict (e.g. Transformers and
                # Diffusers integration), there is no prefix in the model. Since the checkpoint still contains it, we
                # need to add the key with the prefix present.
                checkpoint_key_to_model_key[peft_prefix + checkpoint_key] = model_key
        return {checkpoint_key_to_model_key.get(k, k): v for k, v in state_dict.items()}

    @classmethod
    def _convert_state_dict_for_initial_model(
        cls,
        peft_model,
        peft_config: PeftConfig,
        path_initial_model_for_weight_conversion: str,
        output_state_dict,
        kwargs,
    ) -> dict[str, torch.Tensor]:
        """
        Convert the state_dict of a PEFT method that mutates the base weights (like PiSSA) into an equivalent LoRA
        state_dict that can be loaded onto the unmutated base model. Only supported by PEFT methods that implement it.
        """
        raise ValueError(
            f"Passing `path_initial_model_for_weight_conversion` to `save_pretrained` is not supported for "
            f"{cls.__name__}."
        )

    def __getattr__(self, name: str) -> Any:
        """Forward missing attributes to the wrapped module."""
        try:
            return super().__getattr__(name)  # defer to nn.Module's logic
        except AttributeError:
            if name == "model":  # see #1892: prevent infinite recursion if class is not initialized
                raise
            return getattr(self.model, name)


class BasePromptEncoder(torch.nn.Module):
    """
    Base class for the encoders of prompt learning methods (e.g. prompt tuning, prefix tuning).

    Besides being a plain torch module that computes the prompt embeddings, this class defines the state dict
    serialization hooks of the prompt learning method, mirroring the corresponding hooks on `BaseTuner`. The main
    difference is that the state of prompt learning methods lives on the prompt encoder itself instead of on layers
    injected into the base model, which is also why loading is handled by the instance method
    `_load_adapter_state_dict` instead of relying on `model.load_state_dict`.
    """

    @classmethod
    def _get_adapter_state_dict(
        cls,
        model,
        config: PeftConfig,
        adapter_name: str,
        state_dict: dict[str, torch.Tensor],
        unwanted_adapter_names: list[str],
    ) -> dict[str, torch.Tensor]:
        """Return the entries belonging to this prompt learning method, note that they are not taken from the model
        state_dict but from the prompt encoder directly."""
        if config.inference_mode:
            prompt_embeddings = model.prompt_encoder[adapter_name].embedding.weight
        else:
            prompt_embeddings = model.get_prompt_embedding_to_save(adapter_name)
        return {"prompt_embeddings": prompt_embeddings}

    @classmethod
    def _remove_adapter_name_from_key(cls, key: str, adapter_name: str) -> str:
        return _remove_adapter_name_from_state_dict_key(key, adapter_name)

    @classmethod
    def _remap_adapter_state_dict_for_load(
        cls,
        model,
        config: PeftConfig,
        adapter_name: str,
        state_dict: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        # prompt learning state dict keys are stored without the adapter name, so there is nothing to remap
        return state_dict

    def _load_adapter_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Load the checkpoint state_dict (as returned by `_get_adapter_state_dict`) into this prompt encoder."""
        self.embedding.load_state_dict({"weight": state_dict["prompt_embeddings"]}, strict=True)


def _remove_adapter_name_from_state_dict_key(key: str, adapter_name: str) -> str:
    """Remove the adapter name from a model state_dict key to get the corresponding checkpoint state_dict key.

    E.g. for the key 'model.q_proj.lora_A.default.weight' and the adapter name 'default', return
    'model.q_proj.lora_A.weight'. Ensure not to replace in the middle of the key because a module happens to have the
    same name as the adapter.
    """
    if "." not in key:
        # nothing to do
        return key

    if key.endswith(f".{adapter_name}"):
        # comes from an nn.Parameter, so no .weight suffix, the adapter name is directly at the end
        return key.removesuffix(f".{adapter_name}")

    # comes from an nn.Module, i.e. the adapter name is the 2nd to last element, e.g. v_proj.lora_A.default.weight
    key, _, suffix = key.rpartition(".")  # split, e.g. v_proj.lora_A.default + weight
    key = re.sub(re.escape(f".{adapter_name}") + r"$", "", key)  # remove adapter name, e.g. v_proj.lora_A
    return f"{key}.{suffix}"  # stitch the suffix back, e.g, v_proj.lora_A.weight


def _get_tuner_state_dict_key_prefixes(model: nn.Module, adapter_name: Optional[str] = None) -> set[str]:
    """Collect the state dict key prefixes of all parameters and buffers that belong to the PEFT method.

    The prefixes are derived structurally from the model by visiting all tuner layers (everything on a tuner layer
    belongs to the PEFT method except the wrapped `base_layer`) as well as the `BaseTuner` instance itself, which can
    hold model-level containers that are shared between the layers (e.g. `vera_A`/`vera_B` of VeRA). This is more
    robust than matching key names against the method prefix, since a base model module whose name happens to contain
    the prefix does not belong to the PEFT method. Auxiliary modules like `ModulesToSaveWrapper` are not included, as
    they are handled separately (this also applies to tuner layers inside auxiliary modules, e.g. the `token_adapter`
    of a `TrainableTokensWrapper`).

    If `adapter_name` is passed, attributes that are containers keyed by the adapter name (`ModuleDict`,
    `ParameterDict`, `BufferDict`) are restricted to the entry of the given adapter.

    Example:

    ```py
    >>> model = AutoModelForCausalLM.from_pretrained("facebook/opt-125m")
    >>> model = get_peft_model(model, LoraConfig(target_modules=["all-linear"]))
    >>> sorted(_get_tuner_state_dict_key_prefixes(model))
    ['base_model.model.model.decoder.layers.0.fc1.lora_A',
     'base_model.model.model.decoder.layers.0.fc1.lora_B',
     'base_model.model.model.decoder.layers.0.fc1.lora_dropout',
     ...
     'base_model.model.model.decoder.layers.9.self_attn.v_proj.lora_embedding_A',
     'base_model.model.model.decoder.layers.9.self_attn.v_proj.lora_embedding_B',
     'base_model.model.model.decoder.layers.9.self_attn.v_proj.lora_magnitude_vector']
    ```
    """
    from ._buffer_dict import BufferDict

    def get_adapter_attr_prefixes(module: nn.Module, module_name: str) -> set[str]:
        prefixes = set()
        attr_names = (
            [n for n, _ in module.named_children()]
            + [n for n, _ in module.named_parameters(recurse=False)]
            + [n for n, _ in module.named_buffers(recurse=False)]
        )
        for attr_name in attr_names:
            if attr_name in ("base_layer", "model"):
                # skip the wrapped module, i.e. the base_layer of a tuner layer or the model of a BaseTuner
                continue
            prefix = f"{module_name}.{attr_name}" if module_name else attr_name
            child = getattr(module, attr_name)
            if (adapter_name is not None) and isinstance(child, (nn.ModuleDict, nn.ParameterDict, BufferDict)):
                if adapter_name in child:
                    prefixes.add(f"{prefix}.{adapter_name}")
            else:
                prefixes.add(prefix)
        return prefixes

    prefixes = set()
    # note: named_modules yields parents before children, so an auxiliary module is always visited before the tuner
    # layers nested inside of it
    aux_module_names = set()
    for module_name, module in model.named_modules():
        module_name = remove_torch_wrapper_names(module_name)

        if isinstance(module, AuxiliaryTrainingWrapper):
            aux_module_names.add(module_name)
        elif isinstance(module, BaseTuner) or (
            isinstance(module, BaseTunerLayer) and not _is_key_under_prefixes(module_name, aux_module_names)
        ):
            prefixes.update(get_adapter_attr_prefixes(module, module_name))
    return prefixes


def _is_key_under_prefixes(key: str, prefixes: set[str]) -> bool:
    """Check whether the key equals, or lies under, one of the given key prefixes.

    Matching respects "." boundaries, i.e. the prefix "a.b" matches the keys "a.b" and "a.b.c" but not "a.bc". The
    check runs in O(depth of the key) instead of O(number of prefixes), which matters because the number of keys and
    the number of prefixes can both scale with the model size.

    Example:

    ```py
    >>> key = "lin0.road_theta.default"
    >>> prefixes = {"lin0.road_alpha", "lin0.road_theta"}
    >>> _is_key_under_prefixes(key, prefixes)
    True

    >>> key = "lin0.base_layer.weight"
    >>> prefixes = {"lin0.road_alpha", "lin0.road_theta"}
    >>> _is_key_under_prefixes(key, prefixes)
    False
    ```
    """
    if not prefixes:
        return False

    # check the key itself and each of its ancestors, e.g. for "a.b.c" check "a.b.c", then "a.b", then "a"
    subkey = key
    while True:
        if subkey in prefixes:
            return True
        subkey, dot, _ = subkey.rpartition(".")
        if not dot:  # must be reached eventually
            return False


def _filter_state_dict_by_key_prefixes(state_dict: dict[str, Any], prefixes: set[str]) -> dict[str, Any]:
    """
    Return the entries of the general model state_dict whose entries belongs to the PEFT method, as identified by the
    prefixes.

    Example:

    ```py
    >>> prefixes
    {'lin0.road_alpha', 'lin0.road_theta'}

    >>> list(state_dict.keys())
    ['lin0.base_layer.weight', 'lin0.base_layer.bias',
     'lin0.road_theta.default', 'lin0.road_alpha.default',
     'lin1.weight', 'lin1.bias']

    >>> list(_filter_state_dict_by_key_prefixes(state_dict, prefixes))
    ['lin0.road_theta.default', 'lin0.road_alpha.default']
    ```
    """
    return {key: value for key, value in state_dict.items() if _is_key_under_prefixes(key, prefixes)}


class BaseTunerLayer(ABC):
    r"""
    A tuner layer mixin that provides the common methods and attributes for all tuners.

    Attributes:
        active_adapters (Union[List[`str`], `str`], *optional*):
            The name of the active adapter.
    """

    # All names of layers that may contain adapter (trainable) weights
    adapter_layer_names: tuple[str, ...] = ()
    # All names of other parameters that may contain adapter-related parameters
    other_param_names: tuple[str, ...] = ()
    # This dict maps from the adapter name to the layer(s) whose weights should stay frozen
    frozen_peft_weight_names: dict[str, tuple[str, ...]] = {}

    # indicates whether all adapters should be disabled
    _disable_adapters: bool = False

    # the currently active adapter(s)
    _active_adapter: str | list[str] = "default"

    # List all merged adapters
    merged_adapters: list[str] = []

    # the quantization backend used within this class, e.g. Bnb8bitBackend or None if no quantization
    quantization_backend: QuantizationBackend | None = None

    def get_base_layer(self) -> nn.Module:
        """
        (Recursively) get the base_layer.

        This is necessary for the case that the tuner layer wraps another tuner layer.

        """
        base_layer = self
        while hasattr(base_layer, "base_layer"):
            base_layer = base_layer.base_layer
        return base_layer

    def get_base_weight(self) -> torch.Tensor:
        """Return the weight of the base layer.

        This takes care of potentially dequantizing the weight if it is quantized.
        """
        if self.quantization_backend is not None:
            return self.quantization_backend.get_base_weight(self.get_base_layer())
        return self.get_base_layer().weight.data

    def set_base_weight(self, weight_data: torch.Tensor) -> None:
        """Sets the base weight of the base layer to the new tensor

        This works also with quantized weights.
        """
        if self.quantization_backend is not None:
            self.quantization_backend.set_base_weight(self, weight_data)
        else:
            self.get_base_layer().weight.data = weight_data

    def _get_embed_scale(self):
        """
        Extract embed_scale from base layer if present and valid.

        Some embedding layers (e.g., Gemma3TextScaledWordEmbedding) apply scaling to embeddings in their forward
        method. This method checks for the presence of an `embed_scale` attribute. If it exists, it is assumed to be a
        scalar. Its shape is validated accordingly.

        Returns:
            torch.Tensor or None: The embed_scale tensor if found and valid, None otherwise.
        """
        base_layer = self.get_base_layer()
        if not hasattr(base_layer, "embed_scale"):
            return None

        embed_scale = base_layer.embed_scale

        # Convert scalar values to tensors
        if isinstance(embed_scale, (int, float)):
            return torch.tensor(embed_scale, device=base_layer.weight.device, dtype=base_layer.weight.dtype)

        # Validate tensor shape - must be scalar (0-d) or 1-element tensor for proper broadcasting
        if isinstance(embed_scale, torch.Tensor):
            if embed_scale.numel() == 1:
                return embed_scale
            else:
                # Log warning but don't fail - this maintains backward compatibility
                warnings.warn(
                    f"Found embed_scale attribute with shape {embed_scale.shape}, expected scalar. "
                    "Embedding scaling will not be applied. If this is unexpected, please open an issue at "
                    "https://github.com/huggingface/peft/issues",
                    PeftWarning,
                )
                return None

        return None

    @property
    def weight(self) -> torch.Tensor:
        # This is required for some transformers code, e.g. for T5, weight is accessed as:
        #     self.wo.weight
        # where "wo" is the adapter layer.
        # https://github.com/huggingface/transformers/blob/78f6ed6c70b29c1560780e3869a7ad4c6b3d2710/src/transformers
        # /models/t5/modeling_t5.py#L292
        base_layer = self.get_base_layer()
        if hasattr(base_layer, "qweight"):
            # QuantLinear
            weight = base_layer.qweight
        else:
            # Other layers
            weight = base_layer.weight
        return weight

    @property
    def bias(self) -> torch.Tensor:
        base_layer = self.get_base_layer()
        return base_layer.bias

    def merge(self, safe_merge: bool = False, adapter_names: Optional[list[str]] = None) -> None:
        raise NotImplementedError

    def unmerge(self) -> None:
        raise NotImplementedError

    def get_merge_targets(self, adapter_names: list[str]) -> list[str]:
        """
        Return the names of the base layer parameters that merging the given adapters writes into.

        Args:
            adapter_names (`list[str]`):
                The names of the adapters to merge.

        Returns:
            `list[str]`: The names of the base layer parameters, e.g. `["weight"]`.
        """
        return ["weight"]

    @property
    def merged(self) -> bool:
        return bool(self.merged_adapters)

    @property
    def disable_adapters(self) -> bool:
        # use a property to ensure that disable_adapters is not set directly, instead use the enable_adapters method
        return self._disable_adapters

    @property
    def active_adapter(self) -> str | list[str]:
        # use a property to ensure that active_adapter is not set directly, instead use the set_adapter method
        return self._active_adapter

    @property
    def active_adapters(self):
        if isinstance(self.active_adapter, str):
            return [self.active_adapter]
        # is already a list of str
        return self.active_adapter

    def set_training(self, adapter_names: str | Sequence[str], training: bool = True) -> None:
        """
        Enable or disable training mode on the given adapter modules.

        Args:
            adapter_names (`str` or `Sequence[str]`):
                The name of the adapter(s) whose training mode should be updated.
            training (`bool`, *optional*) :
                Whether to enable (`True`, default) or disable (`False`) training mode.
        """
        if isinstance(adapter_names, str):
            adapter_names = [adapter_names]

        for adapter_name in adapter_names:
            for name in self.adapter_layer_names + self.other_param_names:
                module_dict = getattr(self, name, None)
                if isinstance(module_dict, nn.ModuleDict) and adapter_name in module_dict:
                    module_dict[adapter_name].train(training)

    def enable_adapters(self, enabled: bool) -> None:
        """Toggle the enabling and disabling of adapters

        Takes care of setting the requires_grad flag for the adapter weights.

        Args:
            enabled (bool): True to enable adapters, False to disable adapters
        """
        if enabled:
            self.set_adapter(self.active_adapters)
            self._disable_adapters = False
        else:
            # disable grads on all adapter layers
            for layer_name in self.adapter_layer_names:
                module_dict = getattr(self, layer_name)
                for layer in module_dict.values():
                    _set_layer_requires_grad(layer, False)
            self._disable_adapters = True

    def _freeze_non_trainable_peft_weights(self, adapter_names: str | Sequence[str] | None = None) -> None:
        """Freeze PEFT weights that adapter variants declare as non-trainable.

        Some variants intentionally train only a subset of their adapter weights. This method reapplies those
        declarations after code paths that may otherwise mark adapter weights as trainable, such as adapter setup or
        adapter switching.
        """
        if not self.frozen_peft_weight_names:
            return

        if adapter_names is None:
            adapter_names = self.frozen_peft_weight_names.keys()
        elif isinstance(adapter_names, str):
            adapter_names = [adapter_names]

        for adapter_name in adapter_names:
            for layer_name in self.frozen_peft_weight_names.get(adapter_name, ()):
                if layer_name not in self.adapter_layer_names:
                    continue

                module_dict = getattr(self, layer_name)
                if adapter_name not in module_dict:
                    continue

                _set_layer_requires_grad(module_dict[adapter_name], False)

    def set_adapter(self, adapter_names: str | list[str], inference_mode: bool = False) -> None:
        """Set the active adapter(s).

        Additionally, this function will set the specified adapter to trainable (i.e., requires_grad=True) unless
        inference_mode is True.

        Args:
            adapter_names (`str` or `list[str]`):
                 The name(s) of the adapter(s) to set as active.
            inference_mode (bool, optional):
                 Whether the activated adapter should be frozen (i.e. `requires_grad=False`). Default is False.
        """
        if isinstance(adapter_names, str):
            adapter_names = [adapter_names]

        # Deactivate grads on the inactive adapter and activate grads on the active adapter (if not in inference mode)
        for layer_name in self.adapter_layer_names:
            module_dict = getattr(self, layer_name)
            for key, layer in module_dict.items():
                should_require_grad = (key in adapter_names) and (not inference_mode)
                _set_layer_requires_grad(layer, should_require_grad)

        # Inference mode freezes both the adapter parameters and all adapter-specific submodules. The parent tuner
        # layer remains in its existing training/eval mode because it can host multiple adapters.
        for adapter_name in adapter_names:
            self.set_training(adapter_name, self.training and not inference_mode)

        self._freeze_non_trainable_peft_weights(adapter_names)
        self._active_adapter = adapter_names

    def _all_available_adapter_names(self) -> list[str]:
        """Return a sorted list of all available adapter names"""
        adapter_names = set()
        # Shared dictionaries in `other_param_names`, such as VeRA's projections, can contain keys for another layers'
        # adapters, so only search through `adapter_layer_names`.
        for name in self.adapter_layer_names:
            # we check each possible attribute and if it's a dict or ModuleDict, we assume that the keys are the adapter
            # names
            attr = getattr(self, name)
            if hasattr(attr, "keys"):
                adapter_names.update(attr.keys())
        return sorted(adapter_names)

    def delete_adapter(self, adapter_name: str) -> None:
        """
        Delete an adapter from the layer

        This should be called on all adapter layers, or else we will get an inconsistent state.

        This method will also set a new active adapter if the deleted adapter was an active adapter. It is important
        that the new adapter is chosen in a deterministic way, so that the same adapter is chosen on all layers.

        Args:
            adapter_name (`str`): The name of the adapter to delete

        """
        for attr in self.adapter_layer_names + self.other_param_names:
            if adapter_name in getattr(self, attr):
                del getattr(self, attr)[adapter_name]

        if adapter_name in self.frozen_peft_weight_names:
            # Delete in place (like the containers above) rather than copy-and-rebind: once an adapter
            # has been registered the instance already owns its own dict (see
            # `_register_frozen_peft_weight`), so this can't mutate the class-level default, and it keeps
            # the deletion visible to any already-held reference to the dict.
            del self.frozen_peft_weight_names[adapter_name]

        if adapter_name in self.active_adapters:
            # choose a new active adapter
            active_adapters = self.active_adapters[:]
            active_adapters.remove(adapter_name)
            if active_adapters:
                self.set_adapter(active_adapters)
            else:
                # no active adapters left, set a new default adapter
                # here we get the list of all adapters existing adapter names and choose the first one
                remaining_adapters = self._all_available_adapter_names()
                if not remaining_adapters:
                    self.set_adapter([])
                else:
                    new_active_adapter = remaining_adapters[0]
                    warnings.warn(
                        f"Adapter {adapter_name} was active which is now deleted. Setting active adapter to "
                        f"{new_active_adapter}."
                    )
                    self.set_adapter(remaining_adapters[0])

    def set_requires_grad(self, adapter_names: str | Sequence[str], requires_grad: bool = True) -> None:
        """
        Enable or disable gradients on the given adapter(s).

        Args:
            adapter_names (`str` or `Sequence[str]`):
                The name of the adapter(s) whose gradients should be enabled/disabled.
            requires_grad (`bool`, *optional*)
                Whether to enable (`True`, default) or disable (`False`).
        """
        if isinstance(adapter_names, str):
            adapter_names_set = {adapter_names}
        else:
            adapter_names_set = set(adapter_names)

        for layer_name in self.adapter_layer_names:
            module_dict = getattr(self, layer_name)
            for key, layer in module_dict.items():
                if key in adapter_names_set:
                    _set_layer_requires_grad(layer, requires_grad)

        if requires_grad:
            self._freeze_non_trainable_peft_weights(adapter_names_set)

    def _get_base_layer_device_and_dtype(self, base_layer):
        """
        Helper function to determine the device and dtype of the base layer. If not possible to determine, return None.
        """
        device, dtype = None, None

        # check weight and qweight (for GPTQ)
        for weight_name in ("weight", "qweight"):
            weight = getattr(base_layer, weight_name, None)
            if weight is not None:
                device = weight.device
                dtype = weight.dtype
                break

        if hasattr(base_layer, "compute_dtype"):  # bnb Linear4bitLt
            dtype = base_layer.compute_dtype

        return device, dtype

    def _move_adapter_to_device_of_base_layer(self, adapter_name: str, device: Optional[torch.device] = None) -> None:
        """
        Move the adapter of the given name to the device, and possibly dtype, of the base layer.
        """
        base_layer = self.get_base_layer()
        if isinstance(base_layer, nn.MultiheadAttention):
            base_layer = base_layer.out_proj
        base_layer_device, base_layer_dtype = self._get_base_layer_device_and_dtype(base_layer)

        target_device = device if device is not None else base_layer_device
        if target_device is None:
            # could not determine device
            return

        target_dtype = None
        if base_layer_dtype is not None:
            # don't cast to int dtype
            if base_layer_dtype.is_floating_point or base_layer_dtype.is_complex:
                target_dtype = base_layer_dtype

        meta = torch.device("meta")

        # loop through all potential adapter layers and move them to the device of the base layer; be careful to only
        # move this specific adapter to the device, as the other adapters could be on different devices
        # see #1639
        for adapter_layer_name in self.adapter_layer_names + self.other_param_names:
            adapter_layer = getattr(self, adapter_layer_name, None)
            if not isinstance(adapter_layer, (nn.ModuleDict, nn.ParameterDict, BufferDict)):
                continue
            if adapter_name not in adapter_layer:
                continue
            if any(p.device == meta for p in adapter_layer.parameters()):
                continue

            # Don't cast the dtype of integer parameters/buffers (e.g. index buffers) to the base layer's
            # float dtype, even when the base layer is float — that would corrupt the integer data. Modules
            # (nn.ModuleDict entries) have no single dtype; their own `.to(dtype=...)` already skips integer
            # sub-buffers, so they take the regular cast path.
            item = adapter_layer[adapter_name]
            item_dtype = getattr(item, "dtype", None)
            cast_dtype = item_dtype is None or item_dtype.is_floating_point or item_dtype.is_complex

            # Note that `adapter_layer[adapter_name] = item.to(target_device, dtype=target_dtype)` always sets
            # requires_grad=True if the device or dtype is different, even if LHS and RHS of the assignment have
            # requires_grad=False, as a new tensor is returned. This leads to a new nn.Parameter being registered, which
            # has requires_grad=True by default. We need to use `getattr` for nn.Identity etc.
            requires_grad_before = getattr(item, "requires_grad", None)
            if target_dtype is not None and cast_dtype:
                adapter_layer[adapter_name] = item.to(target_device, dtype=target_dtype)
            else:
                adapter_layer[adapter_name] = item.to(target_device)
            if requires_grad_before is not None:
                adapter_layer[adapter_name].requires_grad = requires_grad_before

    @overload
    def _cast_input_dtype(self, x: None, dtype: torch.dtype) -> None: ...

    @overload
    def _cast_input_dtype(self, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor: ...

    def _cast_input_dtype(self, x, dtype: torch.dtype):
        """
        Whether to cast the dtype of the input of the forward method.

        Usually, we want to enable this to align the input dtype with the dtype of the weight, but by setting
        layer.cast_input_dtype=False, this can be disabled if necessary.

        Enabling or disabling can be managed via the peft.helpers.disable_input_dtype_casting context manager.
        """
        if x is None:  # useful e.g. if x is the bias, which can be None
            return None

        cast_input_dtype_enabled = getattr(self, "cast_input_dtype_enabled", True)
        if (not cast_input_dtype_enabled) or (x.dtype == dtype):
            return x
        return x.to(dtype=dtype)

    def supports_lora_conversion(self, adapter_name: str = "default") -> bool:
        """
        Whether it is possible for this layer type to be converted to LoRA.

        Normally, this works if the PEFT method is additive, i.e. W' = W_base + delta_weight.
        """
        return False

    def get_additive_delta(self, adapter_name: str = "default") -> torch.Tensor:
        """
        Return the additive delta weight W' - W for the given adapter, where W is the base weight and W' is the weight
        after merging the adapter into the base weight. This means that the merged weight can be reconstructed via
        `base_weight + module.get_additive_delta(adapter_name)`.

        For additive PEFT methods (e.g. LoRA, LoKr, LoHa), this is equivalent to `get_delta_weight`. For multiplicative
        methods (e.g. OFT, BOFT), this method constructs the effective weight W' and subtracts the base weight W.

        Calling this method while any adapter is merged raises a `ValueError`, as merging modifies the base weight,
        which would make the return value depend on the currently merged adapters. Unmerge the adapters first.

        The returned tensor has the dtype of the adapter layer weights (e.g. `lora_A` for LoRA), not the dtype of the
        base layer weight. This is the dtype that the converted LoRA adapter will use.

        The result is used by `convert_to_lora` to perform an SVD-based approximation of the adapter as a LoRA adapter.

        By default, this raises a `NotImplementedError`. PEFT methods that support this should override the
        `_get_additive_delta` method to return the additive delta.

        Args:
            adapter_name (`str`): The name of the adapter. Defaults to `"default"`.
        """
        if self.merged_adapters:
            raise ValueError(
                f"Cannot get the additive delta for adapter '{adapter_name}' because the following adapters are "
                f"currently merged into the base weights: {', '.join(self.merged_adapters)}. This would make the "
                "return value incorrect. Please unmerge the adapters first."
            )
        return self._get_additive_delta(adapter_name)

    def _get_additive_delta(self, adapter_name: str = "default") -> torch.Tensor:
        # Internal method that should be overridden instead of `get_additive_delta`, see the docstring there.
        raise NotImplementedError(
            f"{type(self)} does not support get_additive_delta. If this is an additive PEFT method, override this "
            "method to return self.get_delta_weight(adapter_name)."
        )


def _find_minimal_target_modules(
    target_modules: list[str] | set[str], other_module_names: list[str] | set[str]
) -> set[str]:
    """Find the minimal set of target modules that is sufficient to separate them from the other modules.

    Sometimes, a very large list of target_modules could be passed, which can slow down loading of adapters (e.g. when
    loaded from diffusers). It may be possible to condense this list from hundreds of items to just a handful of
    suffixes that are sufficient to distinguish the target modules from the other modules.

    Example:
        ```py
        >>> from peft.tuners.tuners_utils import _find_minimal_target_modules

        >>> target_modules = [f"model.decoder.layers.{i}.self_attn.q_proj" for i in range(100)]
        >>> target_modules += [f"model.decoder.layers.{i}.self_attn.v_proj" for i in range(100)]
        >>> other_module_names = [f"model.encoder.layers.{i}.self_attn.k_proj" for i in range(100)]
        >>> _find_minimal_target_modules(target_modules, other_module_names)
        {"q_proj", "v_proj"}
        ```

    Args:
        target_modules (`list[str]` | `set[str]`):
            The list of target modules.
        other_module_names (`list[str]` | `set[str]`):
            The list of other module names. They must not overlap with the target modules.

    Returns:
        `set[str]`:
            The minimal set of target modules that is sufficient to separate them from the other modules.

    Raises:
        ValueError:
            If `target_modules` is not a list or set of strings or if it contains an empty string. Also raises an error
            if `target_modules` and `other_module_names` contain common elements.
    """
    if isinstance(target_modules, str) or not target_modules:
        raise ValueError("target_modules should be a list or set of strings.")

    target_modules = set(target_modules)
    if "" in target_modules:
        raise ValueError("target_modules should not contain an empty string.")

    other_module_names = set(other_module_names)
    if not target_modules.isdisjoint(other_module_names):
        msg = (
            "target_modules and other_module_names contain common elements, this should not happen, please "
            "open a GitHub issue at https://github.com/huggingface/peft/issues with the code to reproduce this issue"
        )
        raise ValueError(msg)

    # it is assumed that module name parts are separated by a "."
    def generate_suffixes(s):
        parts = s.split(".")
        return [".".join(parts[i:]) for i in range(len(parts))][::-1]

    # Create a reverse lookup for other_module_names to quickly check suffix matches
    other_module_suffixes = {suffix for item in other_module_names for suffix in generate_suffixes(item)}

    # Find all potential suffixes from target_modules
    target_modules_suffix_map = {item: generate_suffixes(item) for item in target_modules}

    # Initialize a set for required suffixes
    required_suffixes = set()

    # We sort the target_modules_suffix_map simply to get deterministic behavior, since sets have no order. In theory
    # the order should not matter but in case there is a bug, it's better for the bug to be deterministic.
    for item, suffixes in sorted(target_modules_suffix_map.items(), key=lambda tup: tup[1]):
        # Go through target_modules items, shortest suffixes first
        for suffix in suffixes:
            # If the suffix is already in required_suffixes or matches other_module_names, skip it
            if suffix in required_suffixes or suffix in other_module_suffixes:
                continue
            # Check if adding this suffix covers the item
            if not any(item.endswith("." + req_suffix) for req_suffix in required_suffixes):
                required_suffixes.add(suffix)
                break

    if not required_suffixes:
        return set(target_modules)
    return required_suffixes


class _ExcludedModule:
    """
    A private helper method used to represent excluded modules in the check_target_module_exists function.
    """

    def __bool__(self):
        return False


def _match_layer_index(key: str, layers_pattern: Optional[Union[list[str], str]]) -> re.Match[str] | None:
    """Match the layer index in a module name, i.e. its first numbered segment.

    Args:
        key (`str`):
            The module name, e.g. `"model.layers.3.mlp.down_proj"`.
        layers_pattern (`Optional[Union[List[str], str]]`):
            The name(s) of the `nn.ModuleList` that holds the layers. If empty, any name is accepted.

    Returns:
        `re.Match[str]` | `None`:
            A match whose group `idx` is the layer index and which ends with the dot after it (`"model.layers.3."` in
            the example), or `None` if no layer index was found.
    """
    # TODO: It's still unclear how empty layers_pattern (None, [], or "") should behave
    # For now, empty layers_pattern means any layer pattern is ok
    if layers_pattern is None or len(layers_pattern) == 0:
        # Lazy .*? matches the first numbered segment (the layer index), not the last one; a greedy .* would
        # wrongly pick up nested indices such as the expert index in MoE models ("...layers.1.experts.0...").
        return re.match(r".*?\.[^.]*\.(?P<idx>\d+)\.", key)

    layers_pattern = [layers_pattern] if isinstance(layers_pattern, str) else layers_pattern
    for pattern in layers_pattern:
        # Again, ensure to match the first index, not the last
        match = re.match(rf"(?:^|.*?\.){pattern}\.(?P<idx>\d+)\.", key)
        if match is not None:
            return match
    return None


def check_target_module_exists(config, key: str) -> bool | re.Match[str] | None:
    """A helper method to check if the passed module's key name matches any of the target modules in the adapter_config.

    Args:
        config (`PeftConfig`):
            A config to match target modules from.
        key (`str`):
            A key to search any matches in config

    Returns:
        `bool` | `re.Match[str]` | `None`:
            True or re.Match object if key matches any target modules from config, False or None if no match found.
    """
    if hasattr(config, "exclude_modules") and config.exclude_modules:
        if isinstance(config.exclude_modules, str):
            if re.fullmatch(config.exclude_modules, key):
                return _ExcludedModule()
        elif key in config.exclude_modules or any(
            key.endswith(f".{exclude_key}") for exclude_key in config.exclude_modules
        ):
            return _ExcludedModule()

    # Adapters should never match on modules to save modules as it is a guarantee for conflicts of behavior
    # between `ModulesToSaveWrapper` internals and the potential adapter.
    modules_to_save = getattr(config, "modules_to_save", None)
    if modules_to_save:
        if any(re.match(rf"(^|.*\.){m}($|\..*)", key) for m in modules_to_save):
            return _ExcludedModule()

    if (config.target_modules is None) and (config.target_parameters is not None):
        # this is allowed if config.target_parameters are specified
        return False

    if isinstance(config.target_modules, str):
        target_module_found = match_target_against_key(config.target_modules, key)
    elif key in config.target_modules:
        # this module is specified directly in target_modules
        target_module_found = True
    else:
        target_module_found = any(key.endswith(f".{target_key}") for target_key in config.target_modules)

        layer_indexes = getattr(config, "layers_to_transform", None)
        layers_pattern = getattr(config, "layers_pattern", None)

        is_using_layer_indexes = layer_indexes is not None and (
            len(layer_indexes) != 0 if isinstance(layer_indexes, list) else True
        )
        if is_using_layer_indexes and target_module_found:
            layer_index = None
            match = _match_layer_index(key, layers_pattern)
            if match:
                layer_index = match.groupdict().get("idx")

            if layer_index is None:
                target_module_found = False
            else:
                layer_index = int(layer_index)
                if isinstance(layer_indexes, int):
                    target_module_found = layer_index == layer_indexes
                else:
                    target_module_found = layer_index in layer_indexes

    return target_module_found


def inspect_matched_modules(tuner: BaseTuner, adapter_name: str = "default") -> dict:
    """
    A helper function to inspect the set of matched and unmatched modules for a PEFT model and the given adapter.
    """
    config = tuner.peft_config[adapter_name]
    key_list = [key for key, _ in tuner.model.named_modules()]
    module_dict = {"matched": [], "unmatched": []}
    for key in key_list:
        if tuner._check_target_module_exists(config, key):
            module_dict["matched"].append(key)
        else:
            module_dict["unmatched"].append(key)
    return module_dict


def _maybe_include_all_linear_layers(peft_config: PeftConfig, model: nn.Module) -> PeftConfig:
    """
    Helper function to update `target_modules` to all linear/Conv1D layers if provided as 'all-linear'. Adapted from
    the QLoRA repository: https://github.com/artidoro/qlora/blob/main/qlora.py
    """
    if not hasattr(peft_config, "target_modules"):
        return peft_config

    # if `target_modules` is a string, convert to lower case and check if it matches "all-linear"
    if not (
        isinstance(peft_config.target_modules, str)
        and peft_config.target_modules.lower() == INCLUDE_LINEAR_LAYERS_SHORTHAND
    ):
        return peft_config

    linear_classes = (torch.nn.Linear, Conv1D)
    linear_names = ("Linear",)
    linear_module_names = set()
    for name, module in model.named_modules():
        # match with all linear classes.
        if isinstance(module, linear_classes):
            linear_module_names.add(name)
        elif isinstance(module, BaseTunerLayer) and any(n in type(module).__name__ for n in linear_names):
            # If the model already has adapter layers applied, then the "linear" layer is actually an adapter layer,
            # e.g. lora.Linear, and not nn.Linear. To target this layer, we don't want to check the layer type, as there
            # are many possible layer types (one for each PEFT method) and the list would quickly get out of date. Thus
            # we rely on the name of the layer class, which by convention is something like "Linear", "Linear4bit",
            # "HqqLoraLinear", ... in PEFT. It's not pretty but should generally work.
            # See 2390
            linear_module_names.add(name)

    # Try to remove linear layers that should not be targeted as best as possible. We have to rely on convention as
    # there are no hard rules to detect these modules.
    module_names_to_exclude = set()
    if isinstance(model, PreTrainedModel):
        output_emb = model.get_output_embeddings()
        if output_emb is not None:
            # ignore the last classification head for text generation models
            last_module_name = next(name for name, module in model.named_modules() if module is output_emb)
            module_names_to_exclude.add(last_module_name)
        elif peft_config.task_type == TaskType.SEQ_CLS:
            # ignore classifier head for classification models (issue 2027)
            # there is no fix name for the classifier head, so check the common ones
            for name in SEQ_CLS_HEAD_NAMES:
                cls_head = getattr(model, name, None)
                if cls_head is not None:
                    last_module_name = next(name for name, module in model.named_modules() if module is cls_head)
                    module_names_to_exclude.add(last_module_name)
                    break

    # we don't want nested LoRA layers, i.e. LoRA being applied to possibly existing lora_A, lora_B, etc.
    # see 2390
    for prefix, module in model.named_modules():
        if isinstance(module, BaseTunerLayer):
            for suffix, child in module.named_modules():
                if suffix:
                    module_names_to_exclude.add(f"{prefix}.{suffix}")

    linear_module_names -= module_names_to_exclude
    peft_config.target_modules = linear_module_names
    return peft_config


def check_adapters_to_merge(module: BaseTunerLayer, adapter_names: Optional[list[str]] = None) -> list[str]:
    """
    Helper function to check which adapters should be merged.

    Only return those adapters that are not already merged. Give a warning if some or all of the adapters are already
    merged.

    """
    if adapter_names is None:
        adapter_names = module.active_adapters
    if isinstance(adapter_names, str):
        raise TypeError(f"adapter_names should be a list of strings, got {adapter_names!r}.")

    if module.merged:
        merged_adapters = set(module.merged_adapters)
        adapter_names = [name for name in adapter_names if name not in merged_adapters]

        if adapter_names:
            warnings.warn(
                f"Already following adapters were merged {','.join(module.merged_adapters)}. "
                f"You are now additionally merging {','.join(adapter_names)}."
            )
        else:
            warnings.warn("All adapters are already merged, nothing to do.")

    return adapter_names


def clone_module(module: nn.Module, share_weights=False):
    """Clone a module in a pytorch model.

    Clones a module of a model, optionally sharing all the parameters between the original and the clone. Simplifies
    reusing a module when manipulating the architecture of a model.
    """
    clone = copy.deepcopy(module)

    def _share_weights(src: nn.Module, dst: nn.Module):
        for name, param in src.named_parameters(recurse=False):
            dst.register_parameter(name, param)

    if share_weights:
        for name, submodule in module.named_modules():
            _share_weights(submodule, clone.get_submodule(name))

    return clone


def replicate_layers(model: nn.Module, layer_map: list[tuple[int, int]]):
    """Replicate layers in a transformer model with weight sharing.

    This function looks for a module list attribute at model[(.model)*].layers and replicates the layers in the module
    list according to the layer map. For example the map `[[0, 4], [2, 5]]` will take the set of layers `[0, 1, 2, 3,
    4]` and replace them with a module list containing `[0, 1, 2, 3, 2, 3, 4]`.
    """
    while hasattr(model, "model"):
        model = model.model
    # Some variants of the bert model nest the main model under the bert attribute.
    if hasattr(model, "bert"):
        model = model.bert

    model_type = None
    layers: nn.ModuleList = None
    if hasattr(model, "layers"):
        model_type = "llama"
        layers = model.layers
    elif hasattr(model, "encoder") and hasattr(model.encoder, "layer"):
        model_type = "bert"
        layers = model.encoder.layer
    elif hasattr(model, "h"):
        model_type = "falcon"
        layers = model.h
    if not model_type or not isinstance(layers, nn.ModuleList):
        raise ValueError(
            "Could not locate the layers attribute in the model. "
            "Expected Llama, Bert or Falcon compatible architectures."
        )

    new_layers = []
    for start, end in layer_map:
        for i in range(start, end):
            current_idx = len(new_layers)
            new_layers.append(clone_module(layers[i], share_weights=True))
            # This is a hack needed to work around the layer_idx introduced in HF transformers.
            for submodule in new_layers[-1].modules():
                if hasattr(submodule, "layer_idx"):
                    submodule.layer_idx = current_idx
    layers = nn.ModuleList(new_layers)
    if model_type == "llama":
        model.layers = layers
    elif model_type == "bert":
        model.encoder.layer = layers
    elif model_type == "falcon":
        model.h = layers
    else:
        raise ValueError("Unexpected model type, need to handle post-processing of layers.")
    if hasattr(model.config, "num_hidden_layers"):  # Common to Llama, Bert, Falcon.
        model.config.num_hidden_layers = len(new_layers)


def find_parameter_name_by_module(model: nn.Module, reference_module: nn.Module) -> str:
    """
    Find layer name from the model by matching the reference module to the model named modules

    Args:
        model (nn.Module): The model with named modules
        reference_module (nn.Module): The reference module to find

    Returns:
        str: Name of the layer
    """
    for n, m in model.named_modules():
        if m is reference_module:
            return n

    return ""


###############################
# FUNCTIONS FOR functional.py #
###############################


def set_adapter(
    model,
    adapter_name: str | list[str],
    inference_mode: bool = False,
    layer_cls: type[BaseTunerLayer] = BaseTunerLayer,
) -> None:
    """Set the active PEFT adapter(s) of the model.

    Active adapters are those adapters that participate in the forward pass. Use this function if you want to switch
    between multiple PEFT adapters.

    Args:
        model (`nn.Module`):
            The model on which the adapter(s) should be set.
        adapter_name (str, list[str]):
            The name(s) of the adapter(s) to set as active
        inference_mode (bool, optional):
             Whether the activated adapter should be frozen (i.e. `requires_grad=False`). Default is False.
        layer_cls (type, optional):
            The class of the adapter layer. Defaults to `BaseTunerLayer`.
    """
    _set_adapter(model, adapter_name, inference_mode=inference_mode)  # auxiliary modules
    for module in model.modules():
        if isinstance(module, layer_cls):
            if module.merged:
                warnings.warn("Adapter cannot be set when the model is merged. Unmerging the model first.")
                module.unmerge()
            module.set_adapter(adapter_name, inference_mode=inference_mode)


def _delete_auxiliary_adapter(model, adapter_name: str, new_active_adapters: Optional[list[str]]) -> None:
    for module in model.modules():
        if isinstance(module, AuxiliaryTrainingWrapper):
            module.delete_adapter(adapter_name, new_active_adapters=new_active_adapters)


def _check_adapters_not_merged(model: nn.Module, adapter_names: str | Sequence[str]) -> None:
    if isinstance(adapter_names, str):
        adapter_names = [adapter_names]

    merged_adapters = {
        adapter_name
        for module in model.modules()
        if isinstance(module, BaseTunerLayer)
        for adapter_name in module.merged_adapters
    }
    still_merged = sorted(set(adapter_names) & merged_adapters)
    if still_merged:
        raise ValueError(f"Cannot delete adapter(s) {still_merged} while they are merged. Please unmerge them first.")


def delete_adapter(
    model: nn.Module, adapter_name: str, prefix: str, layer_cls: type[BaseTunerLayer] = BaseTunerLayer
) -> list[str] | None:
    """
    Delete an existing PEFT adapter.

    Note: This function does not delete the PEFT config on the model, if there is one. It will also not completely
    purge the PEFT layers if the last PEFT adapter is deleted. For this, consider using `model.unload()` if using a
    PEFT model instance, or just reloading the base model.

    Args:
        model (`nn.Module`):
            The model from which the adapter should be deleted.
        adapter_name (str):
            The name of the adapter to be deleted.
        prefix (str):
            The prefix of the PEFT method, e.g. "lora_" for LoRA.
        layer_cls (type, optional):
            The class of the adapter layer. Defaults to `BaseTunerLayer`.

    Returns:
        new_adapters (list[str] | None):
            The name of remaining adapter(s) after deletion, or `None` if there are no active adapters left. Use this
            to set the new active adapter of the model if necessary.
    """
    new_adapters: list[str] | None = None
    layers_switching_adapters = []

    for key, target in model.named_modules():
        if prefix in key:
            continue
        if isinstance(target, layer_cls):
            if adapter_name in target.active_adapters:
                layers_switching_adapters.append(target)
            target.delete_adapter(adapter_name)
            if not new_adapters:
                new_adapters = target.active_adapters[:]

    # A layer can lose its last local adapter while other layers still have the active adapters. Adapters that have all
    # their active adapters removed need to be informed about other, still active adapters in order to not break the
    # forward of these layers.
    if new_adapters:
        for layer in layers_switching_adapters:
            if layer.active_adapters != new_adapters:
                layer.set_adapter(new_adapters)

    _delete_auxiliary_adapter(model, adapter_name=adapter_name, new_active_adapters=new_adapters)
    return new_adapters


def cast_adapter_dtype(model: nn.Module, adapter_name: str, autocast_adapter_dtype: bool = True) -> None:
    """
    A helper method to cast the adapter weights to the correct dtype. It reassigns new parameters to the adapter
    layers, if some object references the old parameters, they will not be updated.

    Currently, this only upcasts float dtypes to float32.


    Args:
        adapter_name (`str`):
            The adapter name.
        autocast_adapter_dtype (`bool`, *optional*):
            Whether to autocast the adapter dtype. Defaults to `True`.
    """
    if not autocast_adapter_dtype:
        return

    dtypes_to_convert_to_fp32 = {torch.float16, torch.bfloat16}
    # Upcast lower precision floats like float8_e4m3fn; defensively only include dtypes that are actually found, as this
    # could depend on torch version and platform
    for name in UPCAST_DTYPES:
        if (torch_dtype := getattr(torch, name, None)) is not None:
            dtypes_to_convert_to_fp32.add(torch_dtype)

    for module in model.modules():
        if not isinstance(module, BaseTunerLayer):
            continue

        for submodule in module.modules():
            if not isinstance(submodule, (nn.ModuleDict, nn.ParameterDict, BufferDict)):
                continue

            if adapter_name not in submodule:
                continue

            if isinstance(submodule[adapter_name], nn.Parameter):
                # Note that the assignment below always sets requires_grad=True if the dtype is different, even if LHS
                # and RHS of the assignment have requires_grad=False, as a new tensor is returned. This leads to a new
                # nn.Parameter being registered, which has requires_grad=True by default. We need to use `getattr` for
                # nn.Identity etc.
                requires_grad_before = getattr(submodule[adapter_name], "requires_grad", None)
                if submodule[adapter_name].dtype in dtypes_to_convert_to_fp32:
                    # Reassign through the ParameterDict rather than mutating `.data` in place: for a
                    # DTensor-backed parameter (TP), `.data = ...` only updates the outer dtype metadata
                    # while leaving the local shard's actual dtype unchanged.
                    submodule[adapter_name] = submodule[adapter_name].to(torch.float32)
                    if requires_grad_before is not None:
                        submodule[adapter_name].requires_grad = requires_grad_before
                continue

            if isinstance(submodule[adapter_name], torch.Tensor):  # e.g. from a BufferDict
                if submodule[adapter_name].dtype in dtypes_to_convert_to_fp32:
                    submodule[adapter_name] = submodule[adapter_name].to(torch.float32)
                continue

            for owner in submodule[adapter_name].modules():
                for param_name, param in list(owner.named_parameters(recurse=False)):
                    if param.dtype in dtypes_to_convert_to_fp32:
                        # Reassign via setattr rather than mutating `.data` in place: for a DTensor-backed
                        # parameter (TP), `.data = ...` only updates the outer dtype metadata while leaving
                        # the local shard's actual dtype unchanged.
                        setattr(
                            owner,
                            param_name,
                            nn.Parameter(param.data.to(torch.float32), requires_grad=param.requires_grad),
                        )

        if hasattr(module, "_sync_fsdp_lora_weights"):
            module._sync_fsdp_lora_weights(adapter_name)


def set_requires_grad(model, adapter_names: str | Sequence[str], requires_grad: bool = True) -> None:
    """
    Enable or disable gradients on the given adapter(s).

    Args:
        model (`nn.Module`):
            The model whose adapter gradient requirements should be updated.
        adapter_names (`str` or `Sequence[str]`):
            The name of the adapter(s) whose gradients should be enabled/disabled.
        requires_grad (`bool`, *optional*)
            Whether to enable (`True`, default) or disable (`False`).
    """
    for module in model.modules():
        if isinstance(module, (BaseTunerLayer, AuxiliaryTrainingWrapper)):
            module.set_requires_grad(adapter_names=adapter_names, requires_grad=requires_grad)


def set_training(model, adapter_names: str | Sequence[str], training: bool = True) -> None:
    """
    Enable or disable training mode on the given adapter modules.

    Args:
        model (`nn.Module`):
            The model whose adapter module training modes should be updated.
        adapter_names (`str` or `Sequence[str]`):
            The name of the adapter(s) whose training mode should be updated.
        training (`bool`, *optional*) :
            Whether to enable (`True`, default) or disable (`False`) training mode.
    """
    for module in model.modules():
        if isinstance(module, (BaseTunerLayer, AuxiliaryTrainingWrapper)):
            module.set_training(adapter_names=adapter_names, training=training)


def get_device_map(model) -> dict:
    if hasattr(model, "hf_device_map"):
        # Multi-device case: accelerate dispatch is active and exposes hf_device_map
        device_map = model.hf_device_map
    else:
        # Single-device case:
        # Recent Transformers versions intentionally skip accelerate hooks when the
        # device_map resolves to a single device (e.g. "cpu" or one GPU), so
        # hf_device_map is not set. All parameters are guaranteed to be on the
        # same device, which can be inferred from the first parameter.
        device_map = {"": next(model.parameters()).device}
    return device_map
