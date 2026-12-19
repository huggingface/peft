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

import re
import warnings
from dataclasses import replace

import packaging.version
import torch
from torch import nn
from transformers.pytorch_utils import Conv1D

from peft.import_utils import is_bnb_4bit_available, is_bnb_available
from peft.tuners.tuners_utils import BaseTuner, BaseTunerLayer
from peft.utils import (
    TRANSFORMERS_MODELS_TO_IA3_FEEDFORWARD_MODULES_MAPPING,
    TRANSFORMERS_MODELS_TO_IA3_TARGET_MODULES_MAPPING,
    ModulesToSaveWrapper,
    _freeze_adapter,
    _get_submodules,
    _is_valid_match,
)

from .layer import Conv2d, Conv3d, IA3Layer, Linear


def _is_peft_version_lt_0_22(config) -> bool:
    """
    Whether the adapter was saved with a PEFT version < 0.22.0, which matched list entries of feedforward_modules with
    a plain endswith. The fix is released with PEFT 0.22.0. Dev versions from 0.21.3.dev0 on are treated as fixed,
    since main stays on 0.21.x dev versions until then, while patch releases < 0.22.0 are made from release branches
    without the fix. A config without peft_version is from before PEFT 0.18.0.
    """
    if getattr(config, "_peft_version_missing", False) or not config.peft_version:
        return True
    try:
        peft_version = packaging.version.Version(config.peft_version.partition("@")[0])
    except packaging.version.InvalidVersion:
        return False
    release = packaging.version.Version(peft_version.base_version)
    if release < packaging.version.Version("0.21.3"):
        return True
    return (not peft_version.is_devrelease) and (release < packaging.version.Version("0.22.0"))


class IA3Model(BaseTuner):
    """
    Creates a Infused Adapter by Inhibiting and Amplifying Inner Activations ((IA)^3) model from a pretrained
    transformers model. The method is described in detail in https://huggingface.co/papers/2205.05638

    Args:
        model ([`~transformers.PreTrainedModel`]): The model to be adapted.
        peft_config ([`IA3Config`]): The configuration of the (IA)^3 model.
        adapter_name (`str`): The name of the adapter, defaults to `"default"`.
        low_cpu_mem_usage (`bool`, `optional`, defaults to `False`):
            Create empty adapter weights on meta device. Useful to speed up the loading process.

    Returns:
        `torch.nn.Module`: The (IA)^3 model.

    Example:

        ```py
        >>> from transformers import AutoModelForSeq2SeqLM
        >>> from peft import IA3Config, get_peft_model

        >>> config = IA3Config(
        ...     peft_type="IA3",
        ...     task_type="SEQ_2_SEQ_LM",
        ...     target_modules=["k", "v", "w0"],
        ...     feedforward_modules=["w0"],
        ... )

        >>> model = AutoModelForSeq2SeqLM.from_pretrained("t5-base")
        >>> ia3_model = get_peft_model(model, config)
        ```

    **Attributes**:
        - **model** ([`~transformers.PreTrainedModel`]) -- The model to be adapted.
        - **peft_config** ([`IA3Config`]): The configuration of the (IA)^3 model.
    """

    prefix: str = "ia3_"
    tuner_layer_cls = IA3Layer

    @staticmethod
    def _create_new_module(ia3_config, adapter_name, target, **kwargs):
        # avoid eager bnb import
        if is_bnb_available():
            import bitsandbytes as bnb

            from .bnb import Linear8bitLt

        if is_bnb_4bit_available():
            from .bnb import Linear4bit

        loaded_in_8bit = kwargs.pop("loaded_in_8bit", False)
        loaded_in_4bit = kwargs.pop("loaded_in_4bit", False)
        is_feedforward = kwargs.pop("is_feedforward", False)

        if isinstance(target, BaseTunerLayer):
            target_base_layer = target.get_base_layer()
        else:
            target_base_layer = target

        if loaded_in_8bit and isinstance(target_base_layer, bnb.nn.Linear8bitLt):
            eightbit_kwargs = kwargs.copy()
            eightbit_kwargs.update(
                {
                    "has_fp16_weights": target_base_layer.state.has_fp16_weights,
                    "threshold": target_base_layer.state.threshold,
                    "index": target_base_layer.index,
                }
            )
            new_module = Linear8bitLt(
                target, adapter_name, config=ia3_config, is_feedforward=is_feedforward, **eightbit_kwargs
            )
        elif loaded_in_4bit and isinstance(target_base_layer, bnb.nn.Linear4bit):
            fourbit_kwargs = kwargs.copy()
            fourbit_kwargs.update(
                {
                    "compute_dtype": target_base_layer.compute_dtype,
                    "compress_statistics": target_base_layer.weight.compress_statistics,
                    "quant_type": target_base_layer.weight.quant_type,
                }
            )
            new_module = Linear4bit(
                target, adapter_name, config=ia3_config, is_feedforward=is_feedforward, **fourbit_kwargs
            )
        elif isinstance(target, torch.nn.Conv2d):
            new_module = Conv2d(target, adapter_name, config=ia3_config, is_feedforward=is_feedforward, **kwargs)
        elif isinstance(target, torch.nn.Conv3d):
            new_module = Conv3d(target, adapter_name, config=ia3_config, is_feedforward=is_feedforward, **kwargs)
        elif isinstance(target_base_layer, torch.nn.Linear):
            if ia3_config.fan_in_fan_out:
                warnings.warn(
                    "fan_in_fan_out is set to True but the target module is `torch.nn.Linear`. "
                    "Setting fan_in_fan_out to False."
                )
                ia3_config.fan_in_fan_out = False
            new_module = Linear(target, adapter_name, config=ia3_config, is_feedforward=is_feedforward, **kwargs)
        elif isinstance(target_base_layer, Conv1D):
            if not ia3_config.fan_in_fan_out:
                warnings.warn(
                    "fan_in_fan_out is set to False but the target module is `Conv1D`. Setting fan_in_fan_out to True."
                )
                ia3_config.fan_in_fan_out = True
            new_module = Linear(
                target,
                adapter_name,
                config=ia3_config,
                is_feedforward=is_feedforward,
                is_target_conv_1d_layer=True,
                **kwargs,
            )
        else:
            raise ValueError(
                f"Target module {target} is not supported. "
                f"Currently, only `torch.nn.Linear`, `torch.nn.Conv2d`, and `Conv1D` are supported."
            )
        return new_module

    def _create_and_replace(
        self,
        ia3_config,
        adapter_name,
        target,
        target_name,
        parent,
        current_key,
    ):
        # check if target module is in feedforward_modules
        is_feedforward = self._check_target_module_feedforward(ia3_config, current_key)

        kwargs = {
            "is_feedforward": is_feedforward,
            "loaded_in_8bit": getattr(self.model, "is_loaded_in_8bit", False),
            "loaded_in_4bit": getattr(self.model, "is_loaded_in_4bit", False),
        }

        if isinstance(target, IA3Layer):
            target.update_layer(
                adapter_name,
                config=ia3_config,
            )
        else:
            new_module = self._create_new_module(ia3_config, adapter_name, target, **kwargs)
            if adapter_name not in self.active_adapters:
                # adding an additional adapter: it is not automatically trainable
                new_module.requires_grad_(False)
            self._replace_module(parent, target_name, new_module, target)

    @staticmethod
    def _check_target_module_feedforward(ia3_config, key) -> bool:
        """
        A helper private method that checks if the target module `key` matches with a feedforward module specified in
        `ia3_config`
        """
        if isinstance(ia3_config.feedforward_modules, str):
            is_feedforward = bool(re.fullmatch(ia3_config.feedforward_modules, key))
        else:
            # Same rule as target_modules: exact name or a "."-separated suffix, so "fc" does not match "not_fc".
            is_feedforward = any(_is_valid_match(key, target_key) for target_key in ia3_config.feedforward_modules)
        return is_feedforward

    @classmethod
    def _remap_adapter_state_dict_for_load(cls, model, config, adapter_name, state_dict):
        peft_model_state_dict = super()._remap_adapter_state_dict_for_load(model, config, adapter_name, state_dict)
        if isinstance(config.feedforward_modules, str):
            return peft_model_state_dict

        # List entries of feedforward_modules used to be matched with a plain endswith, e.g. "fc" also matched
        # "not_fc". The (IA)³ vectors of such modules were saved in the feedforward layout, (1, in_features), instead
        # of (out_features, 1). To keep these checkpoints working, a module that is only selected by the old rule and
        # whose saved vector has the feedforward layout is switched back to it. This is only done if the layer holds
        # no other adapter, since is_feedforward is shared by all adapters of the layer.
        restored = []
        for name, module in model.named_modules():
            if not isinstance(module, IA3Layer) or (list(module.ia3_l.keys()) != [adapter_name]):
                continue
            weight = peft_model_state_dict.get(f"{name}.ia3_l.{adapter_name}")
            if weight is None:
                continue

            key = name.removeprefix("base_model.model.")
            matches_old_rule = any(key.endswith(target_key) for target_key in config.feedforward_modules)
            # checked over all entries, as another entry may still match with the new rule, e.g. "myblock.fc" with
            # feedforward_modules=["block.fc", "fc"]
            matches_new_rule = any(_is_valid_match(key, target_key) for target_key in config.feedforward_modules)
            if not matches_old_rule or matches_new_rule:
                continue

            # feedforward layout, see IA3Layer.update_layer
            feedforward_shape = (1, module.in_features) + (1,) * (getattr(module, "_kernel_dim", 2) - 2)
            if tuple(weight.shape) != feedforward_shape:
                continue
            # The shape check is preferred, but if both layouts have the same shape (e.g. conv layers with
            # in_channels == out_channels), only the PEFT version of the checkpoint can tell them apart.
            if (tuple(module.ia3_l[adapter_name].shape) == feedforward_shape) and not _is_peft_version_lt_0_22(config):
                continue

            # Replace the vector in place instead of calling update_layer again; its values are loaded from the
            # checkpoint afterwards.
            module.is_feedforward = True
            current = module.ia3_l[adapter_name]
            module.ia3_l[adapter_name] = nn.Parameter(
                current.new_ones(feedforward_shape), requires_grad=current.requires_grad
            )
            restored.append(key)

        if restored:
            names = sorted({key.rpartition(".")[-1] for key in restored})
            warnings.warn(
                f"Adapter '{adapter_name}' was saved with {len(restored)} modules named {names} treated as "
                "feedforward modules, because their names end with an entry of "
                f"feedforward_modules={sorted(config.feedforward_modules)}. Such names only match now if they equal "
                "an entry or end with `.{entry}`. To keep the behavior of the checkpoint, these modules are still "
                "treated as feedforward modules. To avoid this warning, add them to feedforward_modules and "
                "target_modules explicitly."
            )
        return peft_model_state_dict

    @staticmethod
    def _prepare_adapter_config(peft_config, model_config):
        if peft_config.target_modules is None:
            if model_config["model_type"] not in TRANSFORMERS_MODELS_TO_IA3_TARGET_MODULES_MAPPING:
                raise ValueError("Please specify `target_modules` in `peft_config`")
            peft_config.target_modules = set(
                TRANSFORMERS_MODELS_TO_IA3_TARGET_MODULES_MAPPING[model_config["model_type"]]
            )
        if peft_config.feedforward_modules is None:
            if model_config["model_type"] not in TRANSFORMERS_MODELS_TO_IA3_FEEDFORWARD_MODULES_MAPPING:
                raise ValueError("Please specify `feedforward_modules` in `peft_config`")
            peft_config.feedforward_modules = set(
                TRANSFORMERS_MODELS_TO_IA3_FEEDFORWARD_MODULES_MAPPING[model_config["model_type"]]
            )
        return peft_config

    def _unload_and_optionally_merge(self, *args, **kwargs):
        r"""
        This method merges the (IA)^3 layers into the base model. This is needed if someone wants to use the base model
        as a standalone model.

        Args:
            safe_merge (`bool`, `optional`, defaults to `False`):
                If True, the merge operation will be performed in a copy of the original weights and check for NaNs
                before merging the weights. This is useful if you want to check if the merge operation will produce
                NaNs. Defaults to `False`.
            adapter_names (`List[str]`, *optional*):
                The list of adapter names that should be merged. If None, all active adapters will be merged. Defaults
                to `None`.
        """
        if getattr(self.model, "is_loaded_in_8bit", False):
            raise ValueError("Cannot merge ia3 layers when the model is loaded in 8-bit mode")

        if getattr(self.model, "is_loaded_in_4bit", False):
            raise ValueError("Cannot merge ia3 layers when the model is loaded in 4-bit mode")

        return super()._unload_and_optionally_merge(*args, **kwargs)

    def _check_add_weighted_adapter(self, adapters: list[str]) -> tuple[str, str]:
        """
        Helper function to check if the arguments to add_weighted_adapter are valid and compatible with the underlying
        model.
        """
        # Validate existence of adapters
        for adapter in adapters:
            if adapter not in self.peft_config:
                raise ValueError(f"Adapter {adapter} does not exist")

        # Check for conflicting modules_to_save
        modules_to_save_wrappers = [module for module in self.modules() if isinstance(module, ModulesToSaveWrapper)]
        if any(
            sum(adapter in wrapper.modules_to_save for adapter in adapters) > 1 for wrapper in modules_to_save_wrappers
        ):
            raise ValueError("Cannot add weighted adapters targeting the same module with modules_to_save.")

        # Ensure all adapters have compatible target and feedforward module types
        target_module_types = {type(self.peft_config[adapter].target_modules) for adapter in adapters}
        feedforward_module_types = {type(self.peft_config[adapter].feedforward_modules) for adapter in adapters}
        if len(target_module_types) > 1 or len(feedforward_module_types) > 1:
            raise ValueError("All adapter configs should have the same type for target and feedforward modules.")

        # Combine target and feedforward modules
        if str in target_module_types:
            new_target_modules = "|".join(f"({self.peft_config[adapter].target_modules})" for adapter in adapters)
        else:
            new_target_modules = set.union(*(self.peft_config[adapter].target_modules for adapter in adapters))

        if str in feedforward_module_types:
            new_feedforward_modules = "|".join(
                f"({self.peft_config[adapter].feedforward_modules})" for adapter in adapters
            )
        else:
            new_feedforward_modules = set.union(
                *(self.peft_config[adapter].feedforward_modules for adapter in adapters)
            )

        return new_target_modules, new_feedforward_modules

    def add_weighted_adapter(
        self,
        adapters: list[str],
        weights: list[float],
        adapter_name: str,
    ) -> None:
        """
        This method adds a new adapter by merging the given adapters with the given weights.

        Args:
            adapters (`list`):
                List of adapter names to be merged.
            weights (`list`):
                List of weights for each adapter.
            adapter_name (`str`):
                Name of the new adapter.
        """
        if adapter_name in list(self.peft_config.keys()):
            return

        new_target_modules, new_feedforward_modules = self._check_add_weighted_adapter(
            adapters=adapters,
        )

        modules_to_save = [name for adapter in adapters for name in self.peft_config[adapter].modules_to_save or []]
        self.peft_config[adapter_name] = replace(
            self.peft_config[adapters[0]],
            target_modules=new_target_modules,
            feedforward_modules=new_feedforward_modules,
            modules_to_save=list(dict.fromkeys(modules_to_save)) or None,
        )
        self.inject_adapter(self.model, adapter_name)

        # Give the new adapter the trained modules_to_save of the source adapter that has them
        for module in self.model.modules():
            if isinstance(module, ModulesToSaveWrapper):
                source = next((adapter for adapter in adapters if adapter in module._adapters), None)
                if source is not None:
                    # the load map is empty if the new adapter has no copy in this wrapper
                    load_map = module.adapter_state_dict_load_map(adapter_name)
                    state_dict = module.adapter_state_dict(source, module.state_dict())
                    module.load_state_dict(
                        {load_map[k]: v for k, v in state_dict.items() if k in load_map}, strict=False
                    )

        # Do we really need that?
        _freeze_adapter(self.model, adapter_name)

        key_list = [key for key, _ in self.model.named_modules() if self.prefix not in key]
        for key in key_list:
            _, target, _ = _get_submodules(self.model, key)
            if isinstance(target, IA3Layer):
                if adapter_name in target.ia3_l:
                    target_ia3_l = target.ia3_l[adapter_name]
                else:
                    continue

                target_ia3_l.data = target_ia3_l.data.zero_()
                for adapter, weight in zip(adapters, weights):
                    if adapter in target.ia3_l:
                        current_adapter_ia3_l = target.ia3_l[adapter]
                    else:
                        continue
                    target_ia3_l.data += current_adapter_ia3_l.data * weight
