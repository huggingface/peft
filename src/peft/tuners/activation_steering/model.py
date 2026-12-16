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

from typing import Optional

from torch import Tensor, nn
from transformers.pytorch_utils import Conv1D

from peft.tuners.tuners_utils import BaseTuner, check_target_module_exists
from peft.utils import _is_valid_match
from peft.utils.quantization_utils import get_quantization_kwargs, resolve_quantization_backend

from .layer import ActivationSteeringLayer


def _prepare_steering_forward(model, args, kwargs):
    """Store the attention mask and the number of input tokens of a model call on the active steering layers.

    This is a forward pre-hook of the model. The layers use the mask to leave padding positions unsteered.
    """
    layers = [
        layer
        for layer in model.modules()
        if isinstance(layer, ActivationSteeringLayer)
        and not layer.disable_adapters
        and any(name in layer.activation_steering_doses for name in layer.active_adapters)
    ]
    if not layers:
        return

    if len(args) > 1:
        raise ValueError(
            "When activation steering is enabled, pass attention_mask, cache (previously called past_key_values), "
            "and other optional model inputs by keyword; only the primary input may be positional."
        )

    mask = kwargs.get("attention_mask")
    if mask is not None and (not isinstance(mask, Tensor) or mask.ndim != 2):
        raise ValueError("Activation steering requires a two-dimensional attention mask.")

    inputs = args[0] if args else kwargs.get("input_ids")
    if inputs is None:
        inputs = kwargs.get("inputs_embeds")
    num_tokens = inputs.shape[1] if isinstance(inputs, Tensor) and inputs.ndim > 1 else None

    for layer in layers:
        layer._attention_mask = mask
        layer._num_tokens = num_tokens


class ActivationSteeringModel(BaseTuner):
    """Manage additive steering of neurons, i.e. input channels of linear projections, with one dose per neuron."""

    prefix = "activation_steering_"
    tuner_layer_cls = ActivationSteeringLayer

    @staticmethod
    def _prepare_adapter_config(peft_config, model_config):
        # The targets are given by target_modules or by the keys of steering_pattern; there are no default targets.
        return peft_config

    @staticmethod
    def _check_target_module_exists(peft_config, key):
        # With a steering pattern, its keys are the targets.
        if peft_config.steering_pattern:
            return any(_is_valid_match(key, name) for name in peft_config.steering_pattern)
        return check_target_module_exists(peft_config, key)

    @staticmethod
    def _get_spec(config, key):
        matches = [name for name in config.steering_pattern if _is_valid_match(key, name)]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one steering specification for '{key}', got {matches}.")

        return config.steering_pattern[matches[0]]

    def _prepare_model(self, peft_config, model):
        # The attention mask of the model call belongs to the encoder, so it would not match the decoder's tokens.
        if getattr(getattr(model, "config", None), "is_encoder_decoder", False):
            raise ValueError("Activation steering does not support encoder-decoder models.")

        # Validate the steering pattern before replacing any modules: unmatched entries would be silently ignored.
        keys = [key for key, _ in model.named_modules()]
        for name in peft_config.steering_pattern:
            found = [key for key in keys if _is_valid_match(key, name)]
            if len(found) != 1:
                raise ValueError(f"Steering target '{name}' must match exactly one module, found {len(found)}.")

    def _post_injection_hook(self, model, config, adapter_name):
        if not hasattr(model, "_activation_steering_hook"):
            model._activation_steering_hook = model.register_forward_pre_hook(
                _prepare_steering_forward, with_kwargs=True
            )

    def _create_and_replace(self, peft_config, adapter_name, target, target_name, parent, current_key):
        if peft_config.steering_pattern:
            spec = self._get_spec(peft_config, current_key)
            indices, init_val = spec["indices"], spec["init_val"]
        else:
            indices, init_val = None, 0.0

        if isinstance(target, ActivationSteeringLayer):
            target.update_layer(adapter_name, indices, init_val, config=peft_config)
        else:
            quantization_kwargs = get_quantization_kwargs(self.model)
            if (
                not isinstance(target, (nn.Linear, Conv1D))
                and resolve_quantization_backend(target, **quantization_kwargs) is None
            ):
                raise ValueError(
                    f"Target module {target} is not supported. Activation steering supports Linear and Conv1D "
                    "projections."
                )
            new_module = ActivationSteeringLayer(target, adapter_name, indices, init_val, config=peft_config)
            if adapter_name not in self.active_adapters:
                new_module.requires_grad_(False)
            self._replace_module(parent, target_name, new_module, target)

    def set_scale(self, adapter_name: str, scale: float) -> None:
        """Multiply all doses of an adapter by a factor, e.g. to weaken adapters that are active together.

        The factor replaces any previous one, so `set_scale(adapter_name, 1.0)` restores the doses of the adapter. It
        is not saved with the adapter.

        Args:
            adapter_name (`str`):
                The name of the adapter.
            scale (`float`):
                The factor by which the doses of the adapter are multiplied.
        """
        if adapter_name not in self.peft_config:
            raise ValueError(f"Adapter '{adapter_name}' does not exist.")
        for module in self.model.modules():
            if isinstance(module, ActivationSteeringLayer):
                module.set_scale(adapter_name, scale)

    def _check_merge_allowed(self, adapter_names: Optional[list[str]] = None) -> None:
        raise ValueError("Activation steering does not support merging.")

    def _unload_and_optionally_merge(self, merge=True, **kwargs):
        if merge:
            self._check_merge_allowed()
        model = super()._unload_and_optionally_merge(merge=False, **kwargs)
        model._activation_steering_hook.remove()
        del model._activation_steering_hook
        return model
