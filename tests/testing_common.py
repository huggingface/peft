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
import copy
import dataclasses
import json
import os
import pickle
import platform
import re
import shutil
import tempfile
import warnings
from dataclasses import replace
from operator import attrgetter

import pytest
import torch
import yaml
from diffusers import StableDiffusionPipeline
from packaging import version
from safetensors.torch import load_file, save_file

from peft import (
    AdaLoraConfig,
    BeftConfig,
    BOFTConfig,
    C3AConfig,
    CPTConfig,
    DeloraConfig,
    GloraConfig,
    GraloraConfig,
    HiraConfig,
    HRAConfig,
    IA3Config,
    LilyConfig,
    LNTuningConfig,
    LoHaConfig,
    LoKrConfig,
    LoraConfig,
    MissConfig,
    OFTConfig,
    OSFConfig,
    PacaConfig,
    PeftModel,
    PrefixTuningConfig,
    PromptEncoderConfig,
    PromptLearningConfig,
    PromptTuningConfig,
    PsoftConfig,
    PveraConfig,
    RoadConfig,
    ShadowConfig,
    ShiraConfig,
    SupertuningConfig,
    TrainableTokensConfig,
    UniLoraConfig,
    VBLoRAConfig,
    VeraConfig,
    convert_to_lora,
    get_base_model_state_dict,
    get_peft_model,
    get_peft_model_state_dict,
    inject_adapter_in_model,
    prepare_model_for_kbit_training,
    set_base_model_state_dict,
    set_peft_model_state_dict,
)
from peft.mapping import PEFT_TYPE_TO_TUNER_MAPPING
from peft.tuners._buffer_dict import BufferDict
from peft.tuners.lora import LoraLayer
from peft.tuners.tuners_utils import BaseTunerLayer
from peft.utils import (
    AuxiliaryTrainingWrapper,
    ModulesToSaveWrapper,
    TrainableTokensWrapper,
    _get_submodules,
    activation_checkpointing_enable,
    infer_device,
)
from peft.utils.runtime_checks import attach_runtime_checks

from .testing_utils import get_state_dict, hub_online_once


# PEFT methods that don't support transformers' Conv1D layers (used by GPT2)
CONV1D_UNSUPPORTED_CONFIGS = (
    BeftConfig,
    BOFTConfig,
    C3AConfig,
    DeloraConfig,
    GloraConfig,
    HRAConfig,
    LoHaConfig,
    LoKrConfig,
    MissConfig,
    OFTConfig,
    OSFConfig,
    PacaConfig,
    PsoftConfig,
    RoadConfig,
    ShiraConfig,
    SupertuningConfig,
)


class _NeutralParametrization(torch.nn.Module):
    # leaves the values unchanged but, like real parametrizations, returns a new tensor
    def forward(self, tensor):
        return tensor * 1.0


def skip_non_prompt_learning(config_cls):
    if not issubclass(config_cls, PromptLearningConfig):
        pytest.skip("Skip tests that are not prompt learning")


def _skip_if_merging_not_supported(model_id, config_cls, config_kwargs):
    if issubclass(config_cls, PromptLearningConfig):
        pytest.skip("Prompt learning does not support merging, skipping this test.")
    if config_kwargs.get("alora_invocation_tokens") is not None:
        pytest.skip("Test not applicable for Activated LoRA")
    if issubclass(config_cls, OSFConfig):
        pytest.skip(f"Skipping test for {model_id} with {config_cls} as OSF adapter merge/unload are not implemented.")
    if model_id.startswith("Conv2dGroups") and (config_cls == LoraConfig):
        # note: right now, only LoRA supports groups>1, if other PEFT methods add support, they might also need to skip
        pytest.skip("Merging conv layers with groups>1 and LoRA is not supported.")
    if issubclass(config_cls, LilyConfig):
        pytest.skip("Lily does not support merging adapters, skipping this test.")
    if issubclass(config_cls, ShadowConfig):
        pytest.skip("ShadowPEFT does not support merging adapters, skipping this test.")


def _skip_if_adding_weighted_adapters_not_supported(config):
    if not isinstance(config, (IA3Config, LoraConfig)):
        pytest.skip("This PEFT method does not support adding weighted adapters, skipping this test.")


def _skip_if_conv1d_not_supported(model_id, config_cls, config_kwargs):
    if "gpt2" not in model_id.lower():
        return

    if config_cls in CONV1D_UNSUPPORTED_CONFIGS:
        pytest.skip("This PEFT method does not support Conv1D layers, skipping this test.")


class PeftCommonTester:
    r"""
    A large testing suite for testing common functionality of the PEFT models.

    Attributes:
        torch_device (`torch.device`):
            The device on which the tests will be run.
        transformers_class (`transformers.PreTrainedModel`):
            The transformers class that is being tested.
    """

    torch_device = infer_device()
    transformers_class = None

    def prepare_inputs_for_common(self):
        raise NotImplementedError

    def check_modelcard(self, tmp_dirname, model):
        # check the generated README.md
        filename = os.path.join(tmp_dirname, "README.md")
        assert os.path.exists(filename)
        with open(filename, encoding="utf-8") as f:
            readme = f.read()
        metainfo = re.search(r"---\n(.*?)\n---", readme, re.DOTALL).group(1)
        dct = yaml.safe_load(metainfo)
        assert dct["library_name"] == "peft"

        if hasattr(model, "config"):
            assert dct["base_model"] == model.config.to_dict()["_name_or_path"]
        else:  # a custom model
            assert "base_model" not in dct

        # The Hub expects the lora tag to be set for PEFT LoRA models since they
        # have explicit support for things like inference.
        if model.active_peft_config.peft_type.value == "LORA":
            assert "lora" in dct["tags"]

    def check_config_json(self, tmp_dirname, model):
        # check the generated config.json
        filename = os.path.join(tmp_dirname, "adapter_config.json")
        assert os.path.exists(filename)
        with open(filename, encoding="utf-8") as f:
            config = json.load(f)

        if hasattr(model, "config"):  # custom models don't have a config attribute
            assert config["base_model_name_or_path"] == model.config.to_dict()["_name_or_path"]

    def perturb_trainable_token_weights_if_used(self, model, config_kwargs, adapter_name="default", scale=1.0):
        """TrainableTokensLayer is initialized to be a no-op by default. Since there's currently no way to pass
        `init_weights=False` to the trainable tokens layer when used in conjunction with LoRA, we have to do it like
        this to make sure that it is *not* a no-op (essentially simulating "training" of the adapter).
        """
        if "trainable_token_indices" not in config_kwargs:
            return

        token_wrapper = None

        if hasattr(model, "get_input_embeddings"):
            token_wrapper = model.get_input_embeddings()
        else:
            for module in model.modules():
                if isinstance(module, TrainableTokensWrapper):
                    token_wrapper = module
                    break

        # for a model with trainable_token_indices there should always be a trainable token wrapper somewhere.
        # if not, then there's something broken.
        assert token_wrapper is not None

        token_wrapper.token_adapter.trainable_tokens_delta[adapter_name].data = (
            torch.rand_like(token_wrapper.token_adapter.trainable_tokens_delta[adapter_name].data) * scale
        )

    def _test_model_attr(self, model_id, config_cls, config_kwargs):
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = get_peft_model(model, config)

            assert hasattr(model, "save_pretrained")
            assert hasattr(model, "from_pretrained")
            assert hasattr(model, "push_to_hub")

    def _test_adapter_name(self, model_id, config_cls, config_kwargs):
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = get_peft_model(model, config, adapter_name="test-adapter")
            correctly_converted = False
            for n, _ in model.named_parameters():
                if "test-adapter" in n:
                    correctly_converted = True
                    break

            assert correctly_converted

    def _test_prepare_for_training(self, model_id, config_cls, config_kwargs):
        if config_kwargs.get("trainable_token_indices", None) is not None:
            # incompatible because trainable tokens is marking embeddings as trainable
            pytest.skip("Trainable tokens is incompatible with this test.")

        # some tests require specific tokenizers, make sure that they can be fetched as well
        with hub_online_once(model_id + config_kwargs.get("tokenizer_name_or_path", "")):
            model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = get_peft_model(model, config)

            dummy_input = self.prepare_inputs_for_testing()
            dummy_output = model.get_input_embeddings()(dummy_input["input_ids"])

            assert not dummy_output.requires_grad

            # load with `prepare_model_for_kbit_training`
            model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
            model = prepare_model_for_kbit_training(model)

            for param in model.parameters():
                assert not param.requires_grad

            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = get_peft_model(model, config)

            # For backward compatibility
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            else:

                def make_inputs_require_grad(module, input, output):
                    output.requires_grad_(True)

                model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

            dummy_input = self.prepare_inputs_for_testing()
            dummy_output = model.get_input_embeddings()(dummy_input["input_ids"])

            assert dummy_output.requires_grad

    def _test_load_model_low_cpu_mem_usage(self, model_id, config_cls, config_kwargs):
        # Ensure that low_cpu_mem_usage=True works for from_pretrained and load_adapter and that the resulting model's
        # parameters are on the correct device.
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = get_peft_model(model, config)

            # note: not using the context manager here because it fails on Windows CI for some reason
            tmp_dirname = tempfile.mkdtemp()
            try:
                model.save_pretrained(tmp_dirname)

                model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
                model = PeftModel.from_pretrained(
                    model, tmp_dirname, torch_device=self.torch_device, low_cpu_mem_usage=True
                )
                assert {p.device.type for p in model.parameters()} == {self.torch_device}

                model.load_adapter(tmp_dirname, adapter_name="other", low_cpu_mem_usage=True)
                assert {p.device.type for p in model.parameters()} == {self.torch_device}
            finally:
                try:
                    shutil.rmtree(tmp_dirname)
                except PermissionError:
                    # windows error
                    pass

            # also test injecting directly
            del model
            model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
            tuner_cls = PEFT_TYPE_TO_TUNER_MAPPING[config.peft_type]
            if tuner_cls.uses_shared_state:
                # Direct injection is unsupported for shared-state tuners. The expected error completes this branch;
                # the meta-device assertion below applies only to tuners that support direct injection.
                with pytest.raises(ValueError, match="shared state.*get_peft_model"):
                    inject_adapter_in_model(config, model, low_cpu_mem_usage=True)
                return

            inject_adapter_in_model(config, model, low_cpu_mem_usage=True)  # check that there is no error

            if not isinstance(config, LNTuningConfig):
                # LN tuning does not add adapter layers that could be on meta device, it only changes the requires_grad.
                # Therefore, there is no meta device for LN tuning.
                assert "meta" in {p.device.type for p in model.parameters()}

    def _test_save_pretrained(self, model_id, config_cls, config_kwargs, safe_serialization=True):
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = get_peft_model(model, config)
            model = model.to(self.torch_device)

            with tempfile.TemporaryDirectory() as tmp_dirname:
                if safe_serialization:
                    model.save_pretrained(tmp_dirname)
                else:
                    model.save_pretrained(tmp_dirname, safe_serialization=False)

                model_from_pretrained = self.transformers_class.from_pretrained(model_id)
                with warnings.catch_warnings(record=True) as recs:
                    model_from_pretrained = PeftModel.from_pretrained(model_from_pretrained, tmp_dirname)
                    # ensure that there is no warning
                    assert not any("Found missing adapter keys" in str(rec.message) for rec in recs)

                # check if the state dicts are equal
                if issubclass(config_cls, PromptEncoderConfig):
                    # For prompt encoding, when loading the whole state_dict, there are differences, therefore, only load
                    # adapter-specific weights for comparison.
                    # TODO: is this expected?
                    state_dict = get_peft_model_state_dict(model, unwrap_compiled=True)
                    state_dict_from_pretrained = get_peft_model_state_dict(model_from_pretrained, unwrap_compiled=True)
                else:
                    state_dict = get_state_dict(model, unwrap_compiled=True)
                    state_dict_from_pretrained = get_state_dict(model_from_pretrained, unwrap_compiled=True)

                # check if tensors equal
                for key in state_dict.keys():
                    assert torch.allclose(
                        state_dict[key].to(self.torch_device), state_dict_from_pretrained[key].to(self.torch_device)
                    )

                target_adapter_filename = "adapter_model.safetensors" if safe_serialization else "adapter_model.bin"

                # check if `adapter_model.safetensors` is present
                assert os.path.exists(os.path.join(tmp_dirname, target_adapter_filename))

                # check if `adapter_config.json` is present
                assert os.path.exists(os.path.join(tmp_dirname, "adapter_config.json"))

                # check if `model.safetensors` is not present
                assert not os.path.exists(os.path.join(tmp_dirname, "model.safetensors"))

                # check if `config.json` is not present
                assert not os.path.exists(os.path.join(tmp_dirname, "config.json"))

                self.check_modelcard(tmp_dirname, model)
                self.check_config_json(tmp_dirname, model)

    def _test_save_pretrained_failure(self, model_id, config_cls, config_kwargs, tmp_path):
        # Regression for #3854: a config-write failure must not change the live inference flag.
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(base_model_name_or_path=model_id, **config_kwargs)
            model = get_peft_model(model, config)
            inference_mode = object()
            config.inference_mode = inference_mode
            failed_save_dir = tmp_path / "failed"
            # A directory occupying the config filename forces an actual config-write error.
            (failed_save_dir / "adapter_config.json").mkdir(parents=True)
            with pytest.raises(OSError):
                model.save_pretrained(failed_save_dir)
            assert config.inference_mode is inference_mode

            successful_save_dir = tmp_path / "successful"
            model.save_pretrained(successful_save_dir)
            assert config.inference_mode is inference_mode
            with open(successful_save_dir / "adapter_config.json", encoding="utf-8") as file:
                assert json.load(file)["inference_mode"] is True

    def _test_load_no_warning(self, model_id, config_cls, config_kwargs, recwarn, tmp_path):
        # A valid checkpoint must load without any warning about missing or unexpected adapter keys, whether it is
        # loaded through `from_pretrained` or `load_adapter`. This guards against false alarms in the adapter key check
        # for every PEFT method (see issue 3804).
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(base_model_name_or_path=model_id, **config_kwargs)
            model = get_peft_model(model, config)
            model = model.to(self.torch_device)
            model.save_pretrained(tmp_path)

            base_model = self.transformers_class.from_pretrained(model_id)
            recwarn.clear()
            model = PeftModel.from_pretrained(base_model, tmp_path)
            assert not any("adapter keys" in str(rec.message) for rec in recwarn)

            if issubclass(config_cls, ShadowConfig) and config_kwargs.get("task_type") == "SEQ_CLS":
                # ShadowPEFT explicitly rejects multiple adapters when sequence classification is present
                return

            recwarn.clear()
            model.load_adapter(tmp_path, adapter_name="other")
            assert not any("adapter keys" in str(rec.message) for rec in recwarn)

    def _test_save_pretrained_selected_adapters(self, model_id, config_cls, config_kwargs, safe_serialization=True):
        if issubclass(config_cls, AdaLoraConfig):
            # AdaLora does not support adding more than 1 adapter
            pytest.skip(f"Test not applicable for {config_cls}")
        if issubclass(config_cls, ShadowConfig) and config_kwargs.get("task_type") == "SEQ_CLS":
            pytest.skip("ShadowPEFT explicitly rejects multiple adapters when sequence classification is present")

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = get_peft_model(model, config)
            model = model.to(self.torch_device)

            new_adapter_config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )

            model.add_adapter("new_adapter", new_adapter_config)

            with tempfile.TemporaryDirectory() as tmp_dirname:
                if safe_serialization:
                    model.save_pretrained(tmp_dirname)
                else:
                    model.save_pretrained(tmp_dirname, safe_serialization=False)

                model_from_pretrained = self.transformers_class.from_pretrained(model_id)
                model_from_pretrained = PeftModel.from_pretrained(model_from_pretrained, tmp_dirname)

                new_adapter_dir = os.path.join(tmp_dirname, "new_adapter")
                model_from_pretrained.load_adapter(new_adapter_dir, "new_adapter")

                # check if the state dicts are equal
                if issubclass(config_cls, PromptEncoderConfig):
                    # For prompt encoding, when loading the whole state_dict, there are differences, therefore, only load
                    # adapter-specific weights for comparison.
                    # TODO: is this expected?
                    state_dict = get_peft_model_state_dict(model, unwrap_compiled=True)
                    state_dict_from_pretrained = get_peft_model_state_dict(model_from_pretrained, unwrap_compiled=True)
                else:
                    state_dict = get_state_dict(model, unwrap_compiled=True)
                    state_dict_from_pretrained = get_state_dict(model_from_pretrained, unwrap_compiled=True)

                # check if same keys
                assert state_dict.keys() == state_dict_from_pretrained.keys()

                # check if tensors equal
                for key in state_dict.keys():
                    assert torch.allclose(
                        state_dict[key].to(self.torch_device), state_dict_from_pretrained[key].to(self.torch_device)
                    )

                target_adapter_filename = "adapter_model.safetensors" if safe_serialization else "adapter_model.bin"

                # check if `adapter_model.safetensors` is present
                assert os.path.exists(os.path.join(tmp_dirname, target_adapter_filename))
                assert os.path.exists(os.path.join(new_adapter_dir, target_adapter_filename))

                # check if `adapter_config.json` is present
                assert os.path.exists(os.path.join(tmp_dirname, "adapter_config.json"))
                assert os.path.exists(os.path.join(new_adapter_dir, "adapter_config.json"))

                # check if `model.safetensors` is not present
                assert not os.path.exists(os.path.join(tmp_dirname, "model.safetensors"))
                assert not os.path.exists(os.path.join(new_adapter_dir, "model.safetensors"))

                # check if `config.json` is not present
                assert not os.path.exists(os.path.join(tmp_dirname, "config.json"))
                assert not os.path.exists(os.path.join(new_adapter_dir, "config.json"))

                self.check_modelcard(tmp_dirname, model)
                self.check_config_json(tmp_dirname, model)

            with tempfile.TemporaryDirectory() as tmp_dirname:
                model.save_pretrained(tmp_dirname, selected_adapters=["default"])

                model_from_pretrained = self.transformers_class.from_pretrained(model_id)
                model_from_pretrained = PeftModel.from_pretrained(model_from_pretrained, tmp_dirname)

                assert "default" in model_from_pretrained.peft_config.keys()
                assert "new_adapter" not in model_from_pretrained.peft_config.keys()

    def _test_save_pretrained_adapter_name_substring(self, model_id, config_cls, config_kwargs):
        # Test that if we have multiple adapters, only the specified adapter is saved, even if adapter names match
        # substrings of other adapter names.
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = get_peft_model(model, config)  # adapter name will be "default"
            # to calculate the expected number of weights, use get_peft_model_state_dict, since some methods like VeRA
            # will add shared weights there, which we wouldn't count correctly when using model.state_dict()
            expected_number_of_weights = len(get_peft_model_state_dict(model))

            model.add_adapter("default2", config)  # prefix
            model.add_adapter("other_default", config)  # suffix
            model.add_adapter("foodefault_bar", config)  # infix
            model.add_adapter("efaul", config)  # substring

            with tempfile.TemporaryDirectory() as tmp_dirname:
                model.save_pretrained(tmp_dirname, selected_adapters=["default"])
                state_dict = load_file(os.path.join(tmp_dirname, "adapter_model.safetensors"))
                assert len(state_dict) == expected_number_of_weights

    def _test_from_pretrained_config_construction(self, model_id, config_cls, config_kwargs):
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(base_model_name_or_path=model_id, **config_kwargs)
            model = get_peft_model(model, config)
            model = model.to(self.torch_device)

            with tempfile.TemporaryDirectory() as tmp_dirname:
                model.save_pretrained(tmp_dirname)

                model_from_pretrained = self.transformers_class.from_pretrained(model_id)
                model_from_pretrained = PeftModel.from_pretrained(
                    model_from_pretrained, tmp_dirname, is_trainable=False, config=config
                )

                assert model_from_pretrained.peft_config["default"].inference_mode
                assert model_from_pretrained.peft_config["default"] is config

    def _test_load_multiple_adapters(self, model_id, config_cls, config_kwargs):
        # just ensure that this works and raises no error
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = get_peft_model(model, config)

            with tempfile.TemporaryDirectory() as tmp_dirname:
                model.save_pretrained(tmp_dirname)
                del model

                model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
                model = PeftModel.from_pretrained(model, tmp_dirname, torch_device=self.torch_device)
                load_result1 = model.load_adapter(tmp_dirname, adapter_name="other")
                load_result2 = model.load_adapter(tmp_dirname, adapter_name="yet-another")

                # VBLoRA uses a shared "vblora_vector_bank" across all layers, causing it to appear
                # in the missing keys list, which leads to failed test cases. So
                # skipping the missing keys check for VBLoRA.
                if config.peft_type != "VBLORA":
                    assert load_result1.missing_keys == []
                    assert load_result2.missing_keys == []

    def _test_add_adapter_no_autocast_adapter_dtype(self, model_id, config_cls, config_kwargs, dtype):
        # With autocast_adapter_dtype=False, adapters that are added after the PeftModel was created must keep the
        # dtype of the base model instead of being upcast to float32. This covers add_adapter, which some task types
        # override, as well as load_adapter, which routes through add_adapter.
        if issubclass(config_cls, PromptLearningConfig):
            pytest.skip("Prompt learning does not create tuner layers whose dtype could be autocast.")
        if config_cls == AdaLoraConfig:
            pytest.skip("AdaLoRA does not support multiple adapters")
        if issubclass(config_cls, ShadowConfig):
            # ShadowPEFT does not support multiple adapters for sequence classification. On top of that, its layer
            # weights never follow the base model dtype: ShadowPEFT wraps whole decoder layers, so
            # BaseTunerLayer.get_base_layer() returns a module without a `weight` attribute,
            # _move_adapter_to_device_of_base_layer() cannot determine a dtype and returns early, and
            # shadow_down/shadow_up/shadow_update_* keep the float32 that nn.Linear defaults to regardless of
            # autocast_adapter_dtype. That is unrelated to the task-type add_adapter fix this test covers.
            pytest.skip("ShadowPEFT layer weights do not follow the base model dtype")

        def get_adapter_dtype(model, adapter_name):
            dtypes = set()
            for name, param in model.named_parameters():
                if (model.prefix in name) and (adapter_name in name) and param.is_floating_point():
                    dtypes.add(param.dtype)
            if not dtypes:
                raise ValueError("Could not determine the dtype of this adapter")
            return dtypes

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id, dtype=dtype)

            expected_dtype = {dtype}
            if any(param.dtype == torch.float32 for param in model.parameters()):
                # Some architectures pin individual modules to float32 through transformers'
                # `_keep_in_fp32_modules`, even though the rest of the model is loaded in a lower precision. T5 does
                # this for `wo` to avoid overflow:
                # https://github.com/huggingface/transformers/blob/3283d5f78ed6836d39430c8190a6e0500be78698/src/transformers/models/t5/modeling_t5.py#L537
                # An adapter on such a module correctly inherits the float32 dtype of its own base layer, so float32
                # has to be allowed on top of `dtype` here. Of all models used by the tests, only T5 loaded in
                # float16 hits this branch; every other model and dtype keeps the strict single-dtype expectation.
                expected_dtype.add(torch.float32)

            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = get_peft_model(model, config, autocast_adapter_dtype=False)
            # Subset, not equality: get_adapter_dtype never returns an empty set, so when expected_dtype holds a
            # single dtype this is the same check as equality.
            assert get_adapter_dtype(model, "default") <= expected_dtype

            model.add_adapter("added", config, autocast_adapter_dtype=False)
            assert get_adapter_dtype(model, "added") <= expected_dtype

            with tempfile.TemporaryDirectory() as tmp_dirname:
                model.save_pretrained(tmp_dirname)

                # load_adapter goes through the same add_adapter code path
                model.load_adapter(tmp_dirname, adapter_name="loaded", autocast_adapter_dtype=False)
                assert get_adapter_dtype(model, "loaded") <= expected_dtype

    def _test_merge_layers_fp16(self, model_id, config_cls, config_kwargs):
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)
        _skip_if_conv1d_not_supported(model_id, config_cls, config_kwargs)
        if (self.torch_device in ["cpu"]) and (version.parse(torch.__version__) <= version.parse("2.1")):
            pytest.skip("PyTorch 2.1 not supported for Half of addmm_impl_cpu_ ")

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id, dtype=torch.float16)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = get_peft_model(model, config)
            model = model.to(device=self.torch_device, dtype=torch.float16)

            model.eval()

            # This should simply work
            _ = model.merge_and_unload()

    def _test_merge_layers_nan(self, model_id, config_cls, config_kwargs):
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)
        _skip_if_conv1d_not_supported(model_id, config_cls, config_kwargs)

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )

            model = get_peft_model(model, config)
            model = model.to(self.torch_device)

            self.perturb_trainable_token_weights_if_used(model, config_kwargs)

            dummy_input = self.prepare_inputs_for_testing()

            model.eval()

            # This should work
            logits_unmerged = model(**dummy_input)[0]

            model = model.merge_and_unload()
            logits_merged = model(**dummy_input)[0]

            assert torch.allclose(logits_unmerged, logits_merged, atol=1e-3, rtol=1e-3)

            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = get_peft_model(model, config)
            model = model.to(self.torch_device)

            for name, module in model.named_parameters():
                if model.prefix in name:
                    module.data[0] = torch.nan

            with pytest.raises(
                ValueError, match="NaNs detected in the merged weights. The adapter default seems to be broken"
            ):
                model = model.merge_and_unload(safe_merge=True)

            for name, module in model.named_parameters():
                if (
                    "lora_A" in name
                    or "ia3" in name
                    or "lora_E" in name
                    or "lora_B" in name
                    or "vera_lambda" in name
                    or "fourierft_spectrum" in name
                ):
                    module.data[0] = torch.inf

            with pytest.raises(
                ValueError, match="NaNs detected in the merged weights. The adapter default seems to be broken"
            ):
                model = model.merge_and_unload(safe_merge=True)

    def _test_merge_layers(self, model_id, config_cls, config_kwargs):
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)
        _skip_if_conv1d_not_supported(model_id, config_cls, config_kwargs)

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )

            model = get_peft_model(model, config)
            model = model.to(self.torch_device)

            self.perturb_trainable_token_weights_if_used(model, config_kwargs)

            dummy_input = self.prepare_inputs_for_testing()
            model.eval()
            logits = model(**dummy_input)[0]

            state_dict_keys = set(model.state_dict())
            model.merge_adapter()
            # Merging must not drop weights from the state dict. This could for instance happen with LoRA MHA if not
            # handled correctly.
            assert set(model.state_dict()) == state_dict_keys
            logits_merged = model(**dummy_input)[0]
            model.unmerge_adapter()
            logits_unmerged = model(**dummy_input)[0]

            model = model.merge_and_unload()

            # check that PEFT layers are completely removed
            assert not any(isinstance(module, BaseTunerLayer) for module in model.modules())
            assert not hasattr(model, "peft_config")
            logits_merged_unloaded = model(**dummy_input)[0]

            conv_ids = ["Conv2d", "Conv3d", "Conv2d2"]
            is_decoder = getattr(getattr(model, "config", None), "is_decoder", False)
            atol, rtol = 1e-4, 1e-4
            if self.torch_device in ["mlu"]:
                atol, rtol = 1e-3, 1e-3  # MLU
            if model_id == "peft-internal-testing/tiny-GptOssForCausalLM":
                # this tolerance issue with the target_parameters test only occurs on CI with transformers v5
                atol, rtol = 1e-3, 1e-3
            if config.peft_type in ("ADALORA", "OFT"):
                # these methods require a bit higher tolerance
                atol, rtol = 1e-2, 1e-2
            if config.peft_type == "ADAMSS":
                # AdaMSS merges via B @ A @ newB (triple matmul), which accumulates more FP32
                # rounding error on CPU than the default 1e-4 allows
                atol, rtol = 1e-3, 1e-3
            if (config.peft_type in {"IA3", "LORA", "OFT"}) and (model_id in conv_ids):
                # for some reason, the Conv introduces a larger error
                atol, rtol = 0.3, 0.01
            if (config.peft_type == "OFT") and not is_decoder:
                atol, rtol = 0.3, 0.01
            if model_id == "peft-internal-testing/tiny-Llama4ForCausalLM":
                # also getting larger errors here, not exactly sure why
                atol, rtol = 0.3, 0.01
            assert torch.allclose(logits, logits_merged, atol=atol, rtol=rtol)
            assert torch.allclose(logits, logits_unmerged, atol=atol, rtol=rtol)
            assert torch.allclose(logits, logits_merged_unloaded, atol=atol, rtol=rtol)

            # For this test to work, weights should not be initialized to identity transform (e.g.
            # init_lora_weights should be False).
            transformers_model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
            logits_transformers = transformers_model(**dummy_input)[0]
            assert not torch.allclose(logits_merged, logits_transformers, atol=1e-10, rtol=1e-10)

            # test that the logits are identical after a save-load-roundtrip
            if hasattr(model, "save_pretrained"):
                # model is a transformers model
                tmp_dirname = tempfile.mkdtemp()
                # note: not using the context manager here because it fails on Windows CI for some reason
                try:
                    model.save_pretrained(tmp_dirname)
                    model_from_pretrained = self.transformers_class.from_pretrained(tmp_dirname).to(self.torch_device)
                finally:
                    try:
                        shutil.rmtree(tmp_dirname)
                    except PermissionError:
                        # windows error
                        pass
            else:
                # model is not a transformers model
                model_from_pretrained = pickle.loads(pickle.dumps(model))

            logits_merged_from_pretrained = model_from_pretrained(**dummy_input)[0]
            assert torch.allclose(logits_merged, logits_merged_from_pretrained, atol=atol, rtol=rtol)

    def _test_merge_layers_multi(self, model_id, config_cls, config_kwargs):
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)
        if issubclass(config_cls, AdaLoraConfig):
            # AdaLora does not support adding more than 1 adapter
            pytest.skip("AdaLoRA does not support multiple adapters, skipping this test.")
        if config_kwargs.get("trainable_token_indices", None) is not None:
            pytest.skip(
                "Merging two adapters with trainable tokens is tested elsewhere since adapters with "
                "the same token indices cannot be merged."
            )

        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )
        if config_cls == VBLoRAConfig:
            # for VBLoRA, increase this value or else the two adapters are too similar
            config.init_logits_std *= 100
            config.init_vector_bank_bound *= 100

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            torch.manual_seed(0)
            model = get_peft_model(model, config)
            model = model.to(self.torch_device)

            dummy_input = self.prepare_inputs_for_testing()
            model.eval()

            with torch.inference_mode():
                logits_adapter_1 = model(**dummy_input)[0]

            torch.manual_seed(1)
            model.add_adapter("adapter-2", config)
            # Saved modules must differ so exporting an inactive adapter also checks which copy is retained.
            for module in model.modules():
                if isinstance(module, ModulesToSaveWrapper):
                    for parameter in module.modules_to_save["adapter-2"].parameters():
                        torch.nn.init.normal_(parameter, std=0.1)
            model.set_adapter("adapter-2")
            model.eval()

            # sanity check: each adapter layer with a 'default' adapter should also have 'adapter-2'
            containers = (torch.nn.ModuleDict, torch.nn.ParameterDict, BufferDict)
            num_default = len([m for m in model.modules() if isinstance(m, containers) and "default" in m])
            num_adapter2 = len([m for m in model.modules() if isinstance(m, containers) and "adapter-2" in m])
            assert num_default > 0
            assert num_default == num_adapter2

            with torch.inference_mode():
                logits_adapter_2 = model(**dummy_input)[0]

            atol, rtol = 1e-3, 1e-3
            if config_kwargs.get("target_parameters"):
                # for the MoE test with target parameters, we need tighter tolerances because the adapter influence is smaller
                atol, rtol = 1e-4, 1e-4
            assert not torch.allclose(logits_adapter_1, logits_adapter_2, atol=atol, rtol=rtol)

            model.set_adapter("default")

            with torch.inference_mode():
                logits_adapter_1_after_set = model(**dummy_input)[0]

            assert torch.allclose(logits_adapter_1_after_set, logits_adapter_1, atol=atol, rtol=rtol)

            model_copy = copy.deepcopy(model)
            model_copy_2 = copy.deepcopy(model)
            model_merged_adapter_2 = model_copy.merge_and_unload(adapter_names=["adapter-2"])

            with torch.inference_mode():
                logits_merged_adapter_2 = model_merged_adapter_2(**dummy_input)[0]

            assert torch.allclose(logits_merged_adapter_2, logits_adapter_2, atol=atol, rtol=rtol)

            model_merged_adapter_default = model_copy_2.merge_and_unload(adapter_names=["default"])

            with torch.inference_mode():
                logits_merged_adapter_default = model_merged_adapter_default(**dummy_input)[0]

            assert torch.allclose(logits_merged_adapter_default, logits_adapter_1, atol=atol, rtol=rtol)

            if any(isinstance(module, ModulesToSaveWrapper) for module in model.modules()):
                with pytest.raises(ValueError, match="Only one adapter"):
                    model.merge_and_unload(adapter_names=["adapter-2", "default"])
            else:
                model_merged_all = model.merge_and_unload(adapter_names=["adapter-2", "default"])
                with torch.inference_mode():
                    logits_merged_all = model_merged_all(**dummy_input)[0]

                assert not torch.allclose(logits_merged_all, logits_adapter_2, atol=atol, rtol=rtol)
                assert not torch.allclose(logits_merged_all, logits_adapter_1, atol=atol, rtol=rtol)

    def _test_merge_layers_after_adding_adapter(self, model_id, config_cls, config_kwargs):
        # Add a second adapter with a new config to the already wrapped model, then check for both adapters that the
        # merged output matches the unmerged output. When the first adapter is injected, its config may be corrected
        # in place (e.g. fan_in_fan_out=True for transformers Conv1D) but the new config is not, so the layers must
        # keep the fan_in_fan_out they were created with. See #3861.
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)
        _skip_if_conv1d_not_supported(model_id, config_cls, config_kwargs)

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(base_model_name_or_path=model_id, **config_kwargs)
            model = get_peft_model(model, config)

            def get_fan_in_fan_out(model):
                return {
                    name: getattr(module, "fan_in_fan_out", None)
                    for name, module in model.named_modules()
                    if isinstance(module, BaseTunerLayer)
                }

            fan_in_fan_out_before = get_fan_in_fan_out(model)
            config_other = config_cls(base_model_name_or_path=model_id, **config_kwargs)
            model.add_adapter("other", config_other)
            assert get_fan_in_fan_out(model) == fan_in_fan_out_before

            model = model.to(self.torch_device)
            model.eval()
            dummy_input = self.prepare_inputs_for_testing()
            atol, rtol = 1e-4, 1e-4
            for adapter_name in ["other", "default"]:
                model.set_adapter(adapter_name)
                logits = model(**dummy_input)[0]
                model.merge_adapter()
                logits_merged = model(**dummy_input)[0]
                model.unmerge_adapter()
                assert torch.allclose(logits, logits_merged, atol=atol, rtol=rtol)

    def _test_merge_layers_dtype_device_conversion(self, model_id, config_cls, config_kwargs, conversion_kwargs):
        # Checks that after a merge, all expected state dict items are present and have the correct dtype and
        # device. This could for instance be an issue when not correctly handled by LoRA's MHA layer.
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)
        _skip_if_conv1d_not_supported(model_id, config_cls, config_kwargs)

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
            model = get_peft_model(model, config_cls(base_model_name_or_path=model_id, **config_kwargs))
            state_dict_before = model.state_dict()
            model.merge_adapter()

            model.to(**conversion_kwargs)
            state_dict_after = model.state_dict()
            assert state_dict_after.keys() == state_dict_before.keys()
            for name, tensor in state_dict_before.items():
                expected_dtype = tensor.dtype
                if tensor.is_floating_point() or tensor.is_complex():
                    expected_dtype = conversion_kwargs.get("dtype", expected_dtype)
                expected_device = torch.device(conversion_kwargs.get("device", tensor.device))
                assert state_dict_after[name].dtype == expected_dtype, name
                assert state_dict_after[name].device == expected_device, name

    def _test_merge_layers_load_state_dict(self, model_id, config_cls, config_kwargs):
        # Checks that after a merge, all expected parameters are registered as expected. This could for instance be an
        # issue when not correctly handled by LoRA's MHA layer.
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)
        _skip_if_conv1d_not_supported(model_id, config_cls, config_kwargs)

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
            model = get_peft_model(model, config_cls(base_model_name_or_path=model_id, **config_kwargs))
            # Different values ensure that silently ignoring unregistered weights cannot pass.
            state_dict = {name: torch.ones_like(tensor) for name, tensor in model.state_dict().items()}
            model.merge_adapter()

            model.load_state_dict(state_dict)
            loaded_state_dict = model.state_dict()
            assert loaded_state_dict.keys() == state_dict.keys()
            for name, tensor in state_dict.items():
                assert torch.equal(loaded_state_dict[name], tensor), name

    def _test_merge_layers_is_idempotent(self, model_id, config_cls, config_kwargs):
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)
        _skip_if_conv1d_not_supported(model_id, config_cls, config_kwargs)

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = get_peft_model(model, config)
            model = model.to(self.torch_device)
            model.eval()
            torch.manual_seed(0)
            model.merge_adapter()
            logits_0 = model(**self.prepare_inputs_for_testing())[0]

            # merging again should not change anything
            # also check warning:
            with pytest.warns(UserWarning, match="All adapters are already merged, nothing to do"):
                model.merge_adapter()
            logits_1 = model(**self.prepare_inputs_for_testing())[0]

            assert torch.allclose(logits_0, logits_1, atol=1e-6, rtol=1e-6)

    def _test_safe_merge(self, model_id, config_cls, config_kwargs):
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)
        if (config_cls == MissConfig) and (config_kwargs.get("init_weights") == "bat"):
            pytest.skip(reason="Test requires non-zero init but MiSS is using 'bat' init")
        torch.manual_seed(0)

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = model.to(self.torch_device).eval()

            inputs = self.prepare_inputs_for_testing()
            logits_base = model(**inputs)[0]

            model = get_peft_model(model, config).eval()
            logits_peft = model(**inputs)[0]

            atol, rtol = 1e-6, 1e-6  # default
            # Initializing with LN tuning cannot be configured to change the outputs (unlike init_lora_weights=False)
            if not issubclass(config_cls, LNTuningConfig):
                # sanity check that the logits are different
                assert not torch.allclose(logits_base, logits_peft, atol=atol, rtol=rtol)

            model_unloaded = model.merge_and_unload(safe_merge=True)
            logits_unloaded = model_unloaded(**inputs)[0]

            if self.torch_device in ["mlu"]:
                atol, rtol = 1e-3, 1e-3  # MLU

            conv_ids = ["Conv2d", "Conv3d", "Conv3d1x1", "Conv2d2"]
            if (
                issubclass(config_cls, (IA3Config, LoraConfig, HiraConfig)) and model_id in conv_ids
            ):  # more instability with Conv
                atol, rtol = 1e-3, 1e-3
            elif issubclass(config_cls, PveraConfig):
                atol, rtol = 1e-5, 1e-5
            elif issubclass(config_cls, (LoHaConfig, LoKrConfig)) and model_id in (
                "Conv1dGroups",
                "Conv2dGroups",
                "Conv2dGroups2",
            ):
                atol, rtol = 1e-3, 1e-3

            if config.peft_type == "ADAMSS":
                # AdaMSS merges via B @ A @ newB (triple matmul), which accumulates more FP32
                # rounding error on CPU than the default 1e-6 allows
                atol, rtol = 1e-3, 1e-3

            # check that the logits are the same after unloading
            assert torch.allclose(logits_peft, logits_unloaded, atol=atol, rtol=rtol)

            # Ensure that serializing with safetensors works, there was an error when weights were not contiguous
            with tempfile.TemporaryDirectory() as tmp_dirname:
                # serializing with torch.save works
                torch.save(model_unloaded.state_dict(), os.path.join(tmp_dirname, "model.bin"))

                # serializing with safetensors works
                save_file(model_unloaded.state_dict(), os.path.join(tmp_dirname, "model.safetensors"))

    def _test_get_additive_delta_corresponds_to_merged_weight(self, model_id, config_cls, config_kwargs, dtype):
        # This test checks that the get_additive_delta method really returns the weight delta between the base weight
        # and the merged weight. For many PEFT methods, this is trivial, as _get_additive_delta ==
        # get_delta_weight, but for some they differ, e.g. for multiplicative methods like OFT.
        if (config_cls == MissConfig) and (config_kwargs.get("init_weights") == "bat"):
            pytest.skip(reason="Test requires non-zero init but MiSS is using 'bat' init")

        torch.manual_seed(0)
        atol = rtol = {torch.float32: 1e-5, torch.bfloat16: 1e-2, torch.float16: 2e-3}[dtype]

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id, dtype=dtype)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = model.to(self.torch_device)
            state_dict_before = {k: v.clone() for k, v in model.state_dict().items()}

            # don't autocast adapter dtype so that we can test lower precision floats
            peft_model = get_peft_model(model, config, autocast_adapter_dtype=False)
            if not peft_model.supports_lora_conversion():
                pytest.skip(f"{config.peft_type} does not support LoRA conversion.")

            # Collect the additive deltas BEFORE merging, as get_additive_delta raises an error while adapters are
            # merged (the return value would depend on the currently merged weights). Iterating over model instead of
            # peft_model means the module names are not prefixed with the PEFT prefix.
            additive_deltas = {}
            for name, module in model.named_modules():
                if isinstance(module, BaseTunerLayer):
                    additive_deltas[name] = module.get_additive_delta()

            peft_model.merge_adapter()
            # take the state_dict from model and not peft_model so that we don't have to strip the PEFT prefix
            state_dict_after = model.state_dict()

            no_tuner_layer_found = True
            for name, module in model.named_modules():
                if not isinstance(module, BaseTunerLayer):
                    continue

                key_before = f"{name}.weight"
                key_after = f"{name}.base_layer.weight"
                weight_before = state_dict_before.get(key_before)
                weight_after = state_dict_after.get(key_after)
                if (weight_before is None) or (weight_after is None):
                    continue

                no_tuner_layer_found = False
                delta_weight_expected = weight_after - weight_before
                # The additive delta should be a floating point tensor, not the dtype of the base weight. This matters
                # e.g. for quantized base weights, whose dtype is not a floating point type and thus must not be used
                # for the additive delta.
                assert additive_deltas[name].dtype.is_floating_point
                additive_delta = additive_deltas[name].to(delta_weight_expected.dtype)
                assert torch.allclose(additive_delta, delta_weight_expected, atol=atol, rtol=rtol)

            # sanity check
            if no_tuner_layer_found:
                raise ValueError("This test could not identify any tuner layers")

    def _get_mergeable_tuner_layers(self, model):
        layers = []
        for module in model.modules():
            if not isinstance(module, BaseTunerLayer):
                continue
            # skip base layers that keep their weights under other names, such as nn.MultiheadAttention with its
            # in_proj_weight, since there is no single weight tensor to compare before and after the merge
            base_layer = module.get_base_layer()
            if not isinstance(getattr(base_layer, "weight", None), torch.Tensor):
                continue
            layers.append(module)
        return layers

    def _assert_base_layer_unchanged(self, layer, orig_weight, orig_bias):
        base_layer = layer.get_base_layer()
        assert torch.equal(base_layer.weight, orig_weight)
        if orig_bias is not None:
            assert torch.equal(base_layer.bias, orig_bias)
        assert not layer.merged

    def _test_safe_merge_broken_adapter_leaves_base_layer_unchanged(self, model_id, config_cls, config_kwargs):
        # A non-finite adapter must make safe_merge raise before anything is written to the base layer.
        if issubclass(config_cls, LNTuningConfig):
            pytest.skip("LN tuning swaps the layer on merge, so there is no merged tensor to validate.")
        torch.manual_seed(0)

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(**config_kwargs)
            model = get_peft_model(model.to(self.torch_device), config)

        layers = [
            layer
            for layer in self._get_mergeable_tuner_layers(model)
            if any(param.requires_grad for param in layer.parameters())
        ]
        if not layers:
            pytest.skip("No mergeable tuner layers in this model.")

        # Only the first layer that merge_adapter visits is poisoned, by setting one value in each of that layer's
        # adapter parameters to NaN, so the merge fails before any layer is merged. This only covers the layer that
        # fails the check: if a later layer failed instead, the layers before it would already be merged, since
        # merge_adapter does not roll them back.
        layer = layers[0]
        with torch.no_grad():
            for param in layer.parameters():
                if param.requires_grad:
                    param.view(-1)[0] = float("nan")
        base_layer = layer.get_base_layer()
        orig_weight = base_layer.weight.detach().clone()
        orig_bias = base_layer.bias.detach().clone() if getattr(base_layer, "bias", None) is not None else None

        with pytest.raises(ValueError, match="NaNs detected"):
            model.merge_adapter(safe_merge=True)
        self._assert_base_layer_unchanged(layer, orig_weight, orig_bias)

    def _test_merge_into_parametrized_base_layer_raises(self, model_id, config_cls, config_kwargs):
        # A parametrized tensor is recomputed on every access, so merging into it would be silently lost. Merging must
        # raise instead, before any layer is merged, so that the model is not left half-merged.
        torch.manual_seed(0)
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(**config_kwargs)
            model = get_peft_model(model.to(self.torch_device), config)

        candidates = []
        for layer in self._get_mergeable_tuner_layers(model):
            targets = layer.get_merge_targets(layer.active_adapters)
            if targets:
                candidates.append((layer, targets))
        if not candidates:
            pytest.skip("No tuner layer in this model merges into a tensor of its base layer.")

        # take the last layer, so that without a check before merging, the other layers would already be merged
        layer, targets = candidates[-1]
        base_layer = layer.get_base_layer()
        for target in targets:
            torch.nn.utils.parametrize.register_parametrization(base_layer, target, _NeutralParametrization())
        orig_weight = base_layer.weight.detach().clone()
        orig_bias = base_layer.bias.detach().clone() if getattr(base_layer, "bias", None) is not None else None
        tuner_layers = [module for module in model.modules() if isinstance(module, BaseTunerLayer)]

        with pytest.raises(ValueError, match=rf"\.{targets[0]}`"):
            model.merge_adapter()
        assert not any(module.merged for module in tuner_layers)

        with pytest.raises(ValueError, match=rf"\.{targets[0]}`"):
            model.merge_and_unload()
        # nothing was merged or unloaded
        assert [module for module in model.modules() if isinstance(module, BaseTunerLayer)] == tuner_layers
        assert not any(module.merged for module in tuner_layers)
        self._assert_base_layer_unchanged(layer, orig_weight, orig_bias)

    def _test_merge_with_other_parametrized_tensor_works(self, model_id, config_cls, config_kwargs):
        # A parametrized tensor that the adapters are not merged into does not affect merging, so it must not raise.
        torch.manual_seed(0)
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(**config_kwargs)
            model = get_peft_model(model.to(self.torch_device), config)

        layers = self._get_mergeable_tuner_layers(model)
        if not layers:
            pytest.skip("No mergeable tuner layers in this model.")

        layer = layers[0]
        base_layer = layer.get_base_layer()
        base_layer.register_parameter("other", torch.nn.Parameter(torch.zeros(1, device=self.torch_device)))
        targets = layer.get_merge_targets(layer.active_adapters)
        for name, _ in list(base_layer.named_parameters(recurse=False)):
            if name not in targets:
                torch.nn.utils.parametrize.register_parametrization(base_layer, name, _NeutralParametrization())

        model.merge_adapter()  # must not raise
        assert layer.merged

    def _test_get_merge_targets_returns_merged_tensors(self, model_id, config_cls, config_kwargs):
        # The check for parametrized tensors before merging relies on get_merge_targets, so it must return exactly the
        # tensors of the base layer that merging changes.
        torch.manual_seed(0)
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(**config_kwargs)
            model = get_peft_model(model.to(self.torch_device), config)
        with torch.no_grad():
            # make sure that merging changes the base layer, even for adapters that are initialized as an identity
            for param in model.parameters():
                if param.requires_grad:
                    param.add_(0.1 * torch.randn_like(param))

        expected_targets, tensors_before = {}, {}
        for layer in model.modules():
            if isinstance(layer, BaseTunerLayer):
                base_layer = layer.get_base_layer()
                tensors = {name: param.detach().clone() for name, param in base_layer.named_parameters(recurse=False)}
                tensors_before[layer] = (base_layer, tensors)
                expected_targets[layer] = set(layer.get_merge_targets(layer.active_adapters))
        if not tensors_before:
            pytest.skip("No tuner layers in this model.")

        model.merge_adapter()
        for layer, (base_layer, tensors) in tensors_before.items():
            changed = {name for name, tensor in tensors.items() if not torch.equal(getattr(base_layer, name), tensor)}
            assert changed == expected_targets[layer]

    def _test_safe_merge_non_finite_bias_leaves_base_layer_unchanged(self, model_id, config_cls, config_kwargs):
        # A non-finite merged bias must be caught before the merged weight is written. The bias is poisoned in the
        # base layer so the weight stays finite and passes its own check first, which is exactly the situation where
        # an implementation that commits the weight before validating the bias leaves the layer half merged.
        if issubclass(config_cls, LNTuningConfig):
            pytest.skip("LN tuning swaps the layer on merge, so there is no merged tensor to validate.")
        torch.manual_seed(0)

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(**config_kwargs)
            model = get_peft_model(model.to(self.torch_device), config)

        layers = [
            layer
            for layer in self._get_mergeable_tuner_layers(model)
            if getattr(layer.get_base_layer(), "bias", None) is not None
        ]
        if not layers:
            pytest.skip("No mergeable tuner layers with a bias in this model.")

        layer = layers[0]
        base_layer = layer.get_base_layer()
        with torch.no_grad():
            base_layer.bias.view(-1)[0] = float("inf")
        orig_weight = base_layer.weight.detach().clone()
        orig_bias = base_layer.bias.detach().clone()

        try:
            model.merge_adapter(safe_merge=True)
        except ValueError as exc:
            assert "NaNs detected" in str(exc)
            self._assert_base_layer_unchanged(layer, orig_weight, orig_bias)
        else:
            # no error is only acceptable if this method does not merge the bias at all
            assert torch.equal(base_layer.bias, orig_bias)

    def _test_exact_merge_layers(self, model_id, config_cls, config_kwargs, dtype, autocast_adapter_dtype):
        # check that exact merging is truly exact, and that if it's not supported, we get the correct error message
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)

        # Merging exactly is not possible if there is already a merged adapter, resulting in an error. If the PEFT
        # method is, however, exact by nature, this limitation does not exist and checks need to be skipped.
        natively_exact_methods: list[str] = ["FROD", "HIRA", "PEANUT", "TRAINABLE_TOKENS"]

        def get_base_state_dict(model):
            sd = get_base_model_state_dict(model)
            # need to clone, or else the values change after merge
            return {k: v.detach().clone() for k, v in sd.items()}

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            model = model.to(device=self.torch_device, dtype=dtype)
            model = get_peft_model(model, config_cls(**config_kwargs), autocast_adapter_dtype=autocast_adapter_dtype)
            sd_before = get_base_state_dict(model)
            assert sd_before  # ensure it's not empty
            self.perturb_trainable_token_weights_if_used(model, config_kwargs)

            # if exact merging is not allowed, only check the error message, then return
            msg = "does not support exact merging"
            try:
                model.merge_adapter(exact=True)
            except ValueError as exc:
                err_msg = str(exc.args[0])
                assert msg in err_msg
                # IF THIS PEFT METHOD DOES NOT SUPPORT EXACT MERGING, EXIT EARLY
                return

            sd_after_merge = get_base_state_dict(model)
            # sanity check:
            assert sd_before.keys() == sd_after_merge.keys()
            assert any(not torch.equal(sd_before[k], sd_after_merge[k]) for k in sd_before)

            # Exact merging is not possible if there is already a merged adapter, unless the PEFT method is natively
            # exact.
            model.add_adapter("other", config_cls(**config_kwargs), autocast_adapter_dtype=autocast_adapter_dtype)
            if config_cls(**config_kwargs).peft_type.value not in natively_exact_methods:
                msg = "This model does not support exact merging because there are already merged adapters"
                # in an exact merge is already going on, cannot merge after that
                with pytest.raises(ValueError, match=msg):
                    model.merge_adapter(["other"], exact=True)
                with pytest.raises(ValueError, match=msg):
                    model.merge_adapter(["other"], exact=False)

            model.unmerge_adapter()
            sd_exact_unmerge = get_base_state_dict(model)
            # exact: no difference
            assert sd_before.keys() == sd_exact_unmerge.keys()
            assert all(torch.equal(sd_before[k], sd_exact_unmerge[k]) for k in sd_before)

            del model

            if (config_cls == TrainableTokensConfig) or ("trainable_token_indices" in config_kwargs):
                # For now, skip tests with multiple adapters if we deal with trainable token (standalone or LoRA), as
                # overlapping indices raise when you try to merge them. It's not quite trivial to avoid that here.
                return

            if config_cls(**config_kwargs).peft_type.value not in natively_exact_methods:
                # if there is already a merged adapter, cannot initialize exact merge, as the base weight is already
                # mutated
                model = self.transformers_class.from_pretrained(model_id)
                model = model.to(device=self.torch_device, dtype=dtype)
                model = get_peft_model(
                    model, config_cls(**config_kwargs), autocast_adapter_dtype=autocast_adapter_dtype
                )
                model.merge_adapter()
                model.add_adapter("other", config_cls(**config_kwargs), autocast_adapter_dtype=autocast_adapter_dtype)
                msg = "This model does not support exact merging because there are already merged adapters"
                with pytest.raises(ValueError, match=msg):
                    model.merge_adapter(["other"], exact=True)
                # sanity check: normal merging is still possible
                model.merge_adapter(["other"])
                del model

            # SHOW THAT TWO ADAPTERS CAN BE MERGED AND UNMERGED EXACTLY

            # it's possible to merge multiple adapters exactly
            model = self.transformers_class.from_pretrained(model_id)
            model = model.to(device=self.torch_device, dtype=dtype)
            model = get_peft_model(model, config_cls(**config_kwargs), autocast_adapter_dtype=autocast_adapter_dtype)
            sd_before = get_base_state_dict(model)
            assert sd_before  # ensure it's not empty
            self.perturb_trainable_token_weights_if_used(model, config_kwargs)

            model.add_adapter("other", config_cls(**config_kwargs), autocast_adapter_dtype=autocast_adapter_dtype)
            model.merge_adapter(["default", "other"], exact=True)

            # sanity check
            sd_two_merged = get_base_state_dict(model)
            assert sd_before.keys() == sd_two_merged.keys()
            assert any(not torch.equal(sd_before[k], sd_two_merged[k]) for k in sd_before)

            model.unmerge_adapter()
            sd_two_unmerged_exact = get_base_state_dict(model)
            assert all(torch.equal(sd_before[k], sd_two_unmerged_exact[k]) for k in sd_before)

    def _test_mixed_adapter_batches(self, model_id, config_cls, config_kwargs):
        # Test for mixing different adapters in a single batch by passing the adapter_names argument
        if config_cls not in (LoraConfig, RoadConfig):
            pytest.skip(f"Mixed adapter batches not supported for {config_cls}")

        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )

        torch.manual_seed(0)
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            model = get_peft_model(model, config, adapter_name="adapter0").eval()
            model.add_adapter("adapter1", config)
            model = model.to(self.torch_device).eval()

        self.perturb_trainable_token_weights_if_used(model, config_kwargs, adapter_name="adapter0")
        self.perturb_trainable_token_weights_if_used(model, config_kwargs, adapter_name="adapter1")

        dummy_input = self.prepare_inputs_for_testing()
        # ensure that we have at least 3 samples for this test
        dummy_input = {k: torch.cat([v for _ in range(3)]) for k, v in dummy_input.items()}

        # Run with mixed adapter batches first: layers that don't support the feature raise immediately, sparing us the
        # reference outputs below whose results would never be used.
        # Alternate between base model, adapter0, and adapter1
        adapters = ["__base__", "adapter0", "adapter1"]
        adapter_names = [adapters[i % 3] for i in (range(len(dummy_input["input_ids"])))]
        with torch.inference_mode():
            output_mixed = model(**dummy_input, adapter_names=adapter_names)[0]
            logits_mixed = model.generate(
                **dummy_input, adapter_names=adapter_names, return_dict_in_generate=True, output_scores=True
            ).scores[0]

        with torch.inference_mode(), model.disable_adapter():
            output_base = model(**dummy_input)[0]
            logits_base = model.generate(**dummy_input, return_dict_in_generate=True, output_scores=True).scores[0]

        model.set_adapter("adapter0")
        with torch.inference_mode():
            output_adapter0 = model(**dummy_input)[0]
            logits_adapter0 = model.generate(**dummy_input, return_dict_in_generate=True, output_scores=True).scores[0]

        model.set_adapter("adapter1")
        with torch.inference_mode():
            output_adapter1 = model(**dummy_input)[0]
            logits_adapter1 = model.generate(**dummy_input, return_dict_in_generate=True, output_scores=True).scores[0]

        atol, rtol = 1e-4, 1e-4
        # sanity check that there are enough outputs and that they are different
        assert len(output_base) == len(output_adapter0) == len(output_adapter1) >= 3
        assert len(logits_base) == len(logits_adapter0) == len(logits_adapter1) >= 3
        assert not torch.allclose(output_base, output_adapter0, atol=atol, rtol=rtol)
        assert not torch.allclose(output_base, output_adapter1, atol=atol, rtol=rtol)
        assert not torch.allclose(output_adapter0, output_adapter1, atol=atol, rtol=rtol)
        assert not torch.allclose(logits_base, logits_adapter0, atol=atol, rtol=rtol)
        assert not torch.allclose(logits_base, logits_adapter1, atol=atol, rtol=rtol)
        assert not torch.allclose(logits_adapter0, logits_adapter1, atol=atol, rtol=rtol)

        assert torch.allclose(output_base[::3], output_mixed[::3], atol=atol, rtol=rtol)
        assert torch.allclose(output_adapter0[1::3], output_mixed[1::3], atol=atol, rtol=rtol)
        assert torch.allclose(output_adapter1[2::3], output_mixed[2::3], atol=atol, rtol=rtol)
        assert torch.allclose(logits_base[::3], logits_mixed[::3], atol=atol, rtol=rtol)
        assert torch.allclose(logits_adapter0[1::3], logits_mixed[1::3], atol=atol, rtol=rtol)
        assert torch.allclose(logits_adapter1[2::3], logits_mixed[2::3], atol=atol, rtol=rtol)

    def _test_generate_with_mixed_adapter_batches_and_beam_search(self, model_id, config_cls, config_kwargs):
        # Test generating with beam search and with mixing different adapters in a single batch by passing the
        # adapter_names argument. See #2283.
        if config_cls not in (LoraConfig,):
            # note: RoAD supports mixed adapter batches but not beam search
            pytest.skip(f"Mixed adapter batches not supported for {config_cls}")
        if config_kwargs.get("alora_invocation_tokens") is not None:
            pytest.skip("Beam search not yet supported for aLoRA")  # beam search not yet fully supported
        if config_kwargs.get("trainable_token_indices", None) is not None:
            # for some configurations this test will fail since the adapter values don't differ.
            # this is probably a problem with the test setup and not with the implementation.
            pytest.skip("Trainable token indices is not supported here (yet).")

        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )

        torch.manual_seed(0)
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            model = get_peft_model(model, config, adapter_name="adapter0").eval()
            model.add_adapter("adapter1", config)

            # In contrast to forward, for generate, it can sometimes happen that we get the same results as the base model
            # even with LoRA applied because the impact of LoRA is not big enough. Therefore, use this "trick" to make LoRA
            # stronger.
            for name, param in model.named_parameters():
                if model.base_model.prefix in name:
                    param.data.mul_(10.0)

            model = model.to(self.torch_device).eval()

            dummy_input = self.prepare_inputs_for_testing()
            # ensure that we have at least 3 samples for this test
            dummy_input = {k: torch.cat([v for _ in range(3)]) for k, v in dummy_input.items()}
            # note: don't lower num_beams and max_length too much, or else the generations of different adapters could
            # coincidentally be identical, tripping up the sanity checks below
            gen_kwargs = {**dummy_input, "max_length": 15, "num_beams": 4, "early_stopping": True}

            # Generate with mixed adapter batches first: layers that don't support the feature raise immediately,
            # sparing us the expensive reference generations below whose results would never be used.
            # Alternate between base model, adapter0, and adapter1
            adapters = ["__base__", "adapter0", "adapter1"]
            adapter_names = [adapters[i % 3] for i in (range(len(dummy_input["input_ids"])))]
            with torch.inference_mode():
                gen_mixed = model.generate(**gen_kwargs, adapter_names=adapter_names)

            with torch.inference_mode(), model.disable_adapter():
                gen_base = model.generate(**gen_kwargs)

            model.set_adapter("adapter0")
            with torch.inference_mode():
                gen_adapter0 = model.generate(**gen_kwargs)

            model.set_adapter("adapter1")
            with torch.inference_mode():
                gen_adapter1 = model.generate(**gen_kwargs)

        def remove_padding(seq, pad_value):
            lst = list(seq)
            while lst and (lst[-1] == pad_value):
                lst.pop()
            return lst

        def gens_are_same(gen0, gen1):
            # Special function to compare generations. We cannot use torch.allclose it will raise an error when sequence
            # lengths differ. Morevoer, we need to remove the padding from the sequences. This is because, even though
            # normally identical sequences should have the same length, when we do mixed adapter batches, each sample
            # will be padded to the longest sequence in that mixed batch, which can be different from the longest
            # sequence without mixed adapter batches.
            pad_value = model.config.eos_token_id
            for sample0, sample1 in zip(gen0, gen1):
                sample0 = remove_padding(sample0, pad_value)
                sample1 = remove_padding(sample1, pad_value)
                if (len(sample0) != len(sample1)) or (sample0 != sample1):
                    # at least one sample differs, the generations are not identical
                    return False
            return True

        # sanity check that there are enough outputs and that they are different
        assert len(gen_base) == len(gen_adapter0) == len(gen_adapter1)
        assert len(gen_adapter1) >= 3
        assert not gens_are_same(gen_base, gen_adapter0)
        assert not gens_are_same(gen_base, gen_adapter1)
        assert not gens_are_same(gen_adapter0, gen_adapter1)

        assert gens_are_same(gen_base[::3], gen_mixed[::3])
        assert gens_are_same(gen_adapter0[1::3], gen_mixed[1::3])
        assert gens_are_same(gen_adapter1[2::3], gen_mixed[2::3])

    def _test_generate(self, model_id, config_cls, config_kwargs):
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = get_peft_model(model, config)
            model = model.to(self.torch_device)

            inputs = self.prepare_inputs_for_testing()

            # check if `generate` works
            _ = model.generate(**inputs)

    def _test_generate_pos_args(self, model_id, config_cls, config_kwargs, raises_err: bool):
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = get_peft_model(model, config)
            model = model.to(self.torch_device)

            inputs = self.prepare_inputs_for_testing()
            if raises_err:
                with pytest.raises(TypeError):
                    # check if `generate` raises an error if positional arguments are passed
                    _ = model.generate(inputs["input_ids"])
            else:
                # check if `generate` works if positional arguments are passed
                _ = model.generate(inputs["input_ids"])

    def _test_generate_half_prec(self, model_id, config_cls, config_kwargs):
        _skip_if_conv1d_not_supported(model_id, config_cls, config_kwargs)

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id, dtype=torch.bfloat16)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = get_peft_model(model, config)
            model = model.to(self.torch_device)

            input_ids = torch.LongTensor([[1, 1, 1], [2, 1, 2]]).to(self.torch_device)
            attention_mask = torch.LongTensor([[1, 1, 1], [1, 0, 1]]).to(self.torch_device)

            # check if `generate` works
            _ = model.generate(input_ids=input_ids, attention_mask=attention_mask)

    def _test_training(self, model_id, config_cls, config_kwargs):
        if (config_cls == AdaLoraConfig) and ("roberta" in model_id.lower()):
            # TODO: no gradients on the "dense" layer, other layers work, not sure why
            pytest.skip("AdaLora with RoBERTa does not work correctly")
        if (config_cls == PrefixTuningConfig) and ("bert" in model_id.lower()):
            # TODO: prefix tuning fails with roberta, deberta, etc., requires investigation
            pytest.skip("Prefix tuning fails with Bert* type models.")

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = get_peft_model(model, config)
            model = model.to(self.torch_device)

            inputs = self.prepare_inputs_for_testing()

            # check if `training` works
            output = model(**inputs)[0]
            loss = output.sum()
            loss.backward()

            if issubclass(config_cls, PromptLearningConfig):
                # we cannot reliably identify the trainable part of the prompt learning method, thus skipping this check
                return
            if issubclass(config_cls, ShadowConfig):
                # The exit block's `shadow_update_*` MLPs are unused by the task loss (the post-exit shadow state is
                # discarded), so only require that some adapter parameters receive gradients.
                assert any(
                    (model.prefix in n) and p.requires_grad and p.grad is not None for n, p in model.named_parameters()
                )
                return

            for n, param in model.named_parameters():
                if (model.prefix in n) or ("modules_to_save" in n) or ("token_adapter.trainable_tokens" in n):
                    # variants like MiCA intentionally freeze a subset of adapter params, which won't have a grad
                    if param.requires_grad:
                        assert param.grad is not None
                    else:
                        assert param.grad is None
                else:
                    assert param.grad is None

    def _test_zero_embedding_check(self, model_id, config_cls, config_kwargs):
        # Training on tokens whose input embedding row is zero and frozen should be reported for every PEFT method,
        # see #4130. Rows covered by trainable_token_indices are trainable and must not be reported.
        inputs = self.prepare_inputs_for_testing()
        input_ids = inputs["input_ids"]
        # every token of the test batch gets an all-zero row, like never-trained special tokens
        zero_ids = torch.unique(input_ids).tolist()
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
        # the padding row is zero by design and is never reported, so it is left out of the expected ids
        padding_idx = model.get_input_embeddings().padding_idx
        with torch.no_grad():
            model.get_input_embeddings().weight[zero_ids] = 0

        config = config_cls(base_model_name_or_path=model_id, **config_kwargs)
        model = get_peft_model(model, config, runtime_checks="raise").to(self.torch_device)
        model.train()

        # LoRA uses trainable_token_indices, TrainableTokensConfig uses token_indices
        token_indices = config_kwargs.get("trainable_token_indices") or config_kwargs.get("token_indices") or []
        expected = set(zero_ids) - set(token_indices) - {padding_idx}
        if not expected:
            model(**inputs)
            return

        with pytest.raises(RuntimeError, match="input embedding rows are all zero and frozen") as exc_info:
            model(**inputs)
        assert f"token ids {sorted(expected)}" in str(exc_info.value)

        # once the embedding is trainable, the same batch is fine
        for param in model.get_input_embeddings().parameters():
            param.requires_grad_(True)
        attach_runtime_checks(model, mode="raise")
        model(**inputs)

    def _test_zero_embedding_check_modules_to_save(self, model_id, config_cls, config_kwargs):
        # With the input embedding in modules_to_save, every row is trainable, so nothing may be reported.
        if "modules_to_save" not in {field.name for field in dataclasses.fields(config_cls)}:
            pytest.skip(f"{config_cls.__name__} does not support modules_to_save")
        if "trainable_token_indices" in config_kwargs or "token_indices" in config_kwargs:
            pytest.skip("trainable tokens and modules_to_save cannot target the same embedding")
        inputs = self.prepare_inputs_for_testing()
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
        embedding = model.get_input_embeddings()
        embedding_name = next(name for name, module in model.named_modules() if module is embedding).rpartition(".")[
            -1
        ]
        with torch.no_grad():
            embedding.weight[torch.unique(inputs["input_ids"])] = 0

        config = config_cls(base_model_name_or_path=model_id, **{**config_kwargs, "modules_to_save": [embedding_name]})
        model = get_peft_model(model, config, runtime_checks="warn").to(self.torch_device)
        model.train()
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            model(**inputs)
        assert not [w for w in record if "input embedding rows are all zero" in str(w.message)]

    def _test_inference_safetensors(self, model_id, config_cls, config_kwargs):
        if (config_cls == PrefixTuningConfig) and ("deberta" in model_id.lower()):
            # TODO: raises an error:
            # TypeError: DebertaModel.forward() got an unexpected keyword argument 'past_key_values'
            pytest.skip("DeBERTa with PrefixTuning does not work correctly")

        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            model = get_peft_model(model, config)
            model = model.to(self.torch_device)

            inputs = self.prepare_inputs_for_testing()

            # check if `training` works
            output = model(**inputs)[0]
            logits = output[0]

            loss = output.sum()
            loss.backward()

            # set to eval mode, since things like dropout can affect the output otherwise
            model.eval()
            logits = model(**inputs)[0][0]

            with tempfile.TemporaryDirectory() as tmp_dirname:
                model.save_pretrained(tmp_dirname, safe_serialization=True)
                assert "adapter_model.safetensors" in os.listdir(tmp_dirname)
                assert "adapter_model.bin" not in os.listdir(tmp_dirname)

                model_from_pretrained = self.transformers_class.from_pretrained(model_id)
                model_from_pretrained = PeftModel.from_pretrained(model_from_pretrained, tmp_dirname).to(
                    self.torch_device
                )

                logits_from_pretrained = model_from_pretrained(**inputs)[0][0]
                assert torch.allclose(logits, logits_from_pretrained, atol=1e-4, rtol=1e-4)

    def _test_training_layer_indexing(self, model_id, config_cls, config_kwargs):
        if config_cls in (VBLoRAConfig, VeraConfig, UniLoraConfig):
            # TODO investigate why these methods are flaky
            # pytest tests/test_decoder_models.py tests/test_feature_extraction_models.py -k "layer_indexing and (vera
            # or vblora)"
            # UniLora uses one shared trainable theta_d parameter, so the generic trainable-parameter count assertion
            # does not decrease when fewer layers are targeted.
            pytest.skip(
                "VBLoRA, VeRA, and UniLora use shared weights, so this generic layer-indexing count check is skipped."
            )
        try:
            config = config_cls(
                base_model_name_or_path=model_id,
                layers_to_transform=[0],
                **config_kwargs,
            )
        except TypeError:
            pytest.skip("This PEFT method does not support layers_to_transform, skipping it.")
        _skip_if_conv1d_not_supported(model_id, config_cls, config_kwargs)

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            model = get_peft_model(model, config)
            model = model.to(self.torch_device)

            inputs = self.prepare_inputs_for_testing()

            # check if `training` works
            output = model(**inputs)[0]

            loss = output.sum()
            loss.backward()

            has_trainable_tokens = config_kwargs.get("trainable_token_indices", None) is not None
            nb_trainable = 0

            if issubclass(config_cls, ShadowConfig):
                # Same as `_test_training`: the exit block's update MLPs are unused by the task loss.
                assert any(
                    (model.prefix in n) and p.requires_grad and p.grad is not None for n, p in model.named_parameters()
                )
                return

            for n, param in model.named_parameters():
                if model.prefix in n or (has_trainable_tokens and "trainable_tokens" in n):
                    assert param.grad is not None
                    nb_trainable += 1
                else:
                    assert param.grad is None

            with tempfile.TemporaryDirectory() as tmp_dirname:
                model.eval()
                logits = model(**inputs)[0][0]

                model.save_pretrained(tmp_dirname)

                model_from_pretrained = self.transformers_class.from_pretrained(model_id)
                model_from_pretrained = PeftModel.from_pretrained(model_from_pretrained, tmp_dirname).to(
                    self.torch_device
                )

                logits_from_pretrained = model_from_pretrained(**inputs)[0][0]
                atol, rtol = 1e-4, 1e-4
                assert torch.allclose(logits, logits_from_pretrained, atol=atol, rtol=rtol)

            # check the nb of trainable params again but without layers_to_transform
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = get_peft_model(model, config)
            nb_trainable_all = 0

            for n, param in model.named_parameters():
                if model.prefix in n or (has_trainable_tokens and "trainable_tokens" in n):
                    nb_trainable_all += 1

            mod_list = next((m for m in model.modules() if isinstance(m, torch.nn.ModuleList)), None)
            if mod_list and len(mod_list) == 1:
                # there is only a single layer
                assert nb_trainable == nb_trainable_all
            else:
                # more than 1 layer, i.e. setting layers_to_transform=[0] should target fewer layers
                assert nb_trainable < nb_trainable_all

    def _test_training_gradient_checkpointing(self, model_id, config_cls, config_kwargs, use_reentrant=True):
        # Note that certain configurations, such as activated lora with 'alora_invocation_tokens': [1000], do not
        # generate gradients since the adapter is never activated so this will be a no-op for this test. It is still
        # a valid test but it might be confusing to see a test pass if it is not supposed to.

        if config_cls == PrefixTuningConfig:
            pytest.skip("Prefix Tuning does not support gradient checkpointing, skipping this test.")
        if (config_cls == AdaLoraConfig) and ("roberta" in model_id.lower()):
            # TODO: no gradients on the "dense" layer, other layers work, not sure why
            pytest.skip("AdaLora with RoBERTa does not work correctly")

        # Use a distinct cache key: moving the model to the accelerator and calling train() may download custom
        # kernels from the hub, which has to happen while we are still online.
        with hub_online_once(f"{model_id}_train"):
            model = self.transformers_class.from_pretrained(model_id)

            if not getattr(model, "supports_gradient_checkpointing", False):
                pytest.skip(f"Model {model_id} does not support gradient checkpointing")

            # Disable lora_dropout and friends to remove non-determinism in gradient creation
            for key in list(config_kwargs.keys()):
                if key.endswith("dropout"):
                    del config_kwargs[key]

            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = get_peft_model(model, config)
            model = model.to(self.torch_device)
            params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]

            # if we don't set this, gradient checkpointing is not activated.
            model.train(True)

            inputs = self.prepare_inputs_for_testing()

            def get_grads():
                for _, param in params:
                    param.grad = None
                # note we're squaring the output for bigger gradients
                output = model(**inputs)[0] ** 2
                loss = output.sum()
                loss.backward()
                return {n: 0.0 if p.grad is None else p.grad.abs().sum().item() for n, p in params}

            # reference grads without gradient checkpointing
            grads_normal = get_grads()

            # grads with gradient checkpointing
            model.prepare_model_for_gradient_checkpointing(model)
            activation_checkpointing_enable(model, {"use_reentrant": use_reentrant})

            grads_checkpointing = get_grads()

            # A gradient of 0 does not prove that the gradient was never computed: a sum of terms that cancel may come
            # out as exactly 0 or as a tiny residue, depending on non-deterministic properties of the accelerator
            # (observed on XPU). Therefore, only check parameters whose gradient is substantially different from 0 on
            # at least one side, and on the other side only require that it is non-zero, since any non-zero value
            # proves that backward reached the parameter.
            all_grads = [*grads_normal.values(), *grads_checkpointing.values()]
            threshold = sum(all_grads) / len(all_grads) * 1e-6
            for n in grads_normal:
                if grads_normal[n] > threshold:
                    assert grads_checkpointing[n] > 0, n
                if grads_checkpointing[n] > threshold:
                    assert grads_normal[n] > 0, n

            for n, param in model.named_parameters():
                if "prompt_encoder." in n:  # prompt tuning methods
                    if not issubclass(config_cls, CPTConfig):
                        assert param.grad is not None
                    elif (
                        "delta_embedding" in n
                    ):  # delta_embedding is the embedding that should be updated with grads in CPT
                        assert param.grad is not None
                elif (
                    hasattr(model, "prefix") and (model.prefix in n) or "trainable_tokens_" in n
                ):  # non-prompt tuning methods
                    if issubclass(config_cls, ShadowConfig):
                        # The exit block's update MLPs are intentionally unused because the post-exit shadow state is
                        # discarded. Rely on the gradient comparison above instead of requiring every Shadow parameter
                        # to receive a gradient.
                        continue
                    assert param.grad is not None
                else:
                    assert param.grad is None

    def _test_peft_model_device_map(self, model_id, config_cls, config_kwargs):
        _skip_if_conv1d_not_supported(model_id, config_cls, config_kwargs)
        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)

            model = get_peft_model(model, config)
            model = model.to(self.torch_device)

            with tempfile.TemporaryDirectory() as tmp_dirname:
                model.save_pretrained(tmp_dirname)

                model_from_pretrained = self.transformers_class.from_pretrained(model_id)
                _ = PeftModel.from_pretrained(model_from_pretrained, tmp_dirname, device_map={"": "cpu"}).to(
                    self.torch_device
                )

    def _test_training_prompt_learning_tasks(self, model_id, config_cls, config_kwargs):
        if not issubclass(config_cls, PromptLearningConfig):
            pytest.skip(f"Test not applicable for {config_cls}")

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = get_peft_model(model, config)
            model = model.to(self.torch_device)

            inputs = self.prepare_inputs_for_testing()

            # check if `training` works
            output = model(**inputs)[0]
            loss = output.sum()
            loss.backward()

            if issubclass(config_cls, CPTConfig):
                parameters = []
                for name, param in model.prompt_encoder.named_parameters():
                    if name != "default.embedding.weight":
                        parameters.append(param)
            else:
                parameters = model.prompt_encoder.parameters()

            # check that prompt encoder has grads
            for param in parameters:
                assert param.grad is not None

    def _test_delete_adapter(self, model_id, config_cls, config_kwargs):
        if config_cls == AdaLoraConfig:
            pytest.skip("AdaLoRA does not support multiple adapters")

        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            adapter_to_delete = "delete_me"
            model = get_peft_model(model, config)
            model.add_adapter(adapter_to_delete, config)
            model.set_adapter(adapter_to_delete)
            model = model.to(self.torch_device)
            model.delete_adapter(adapter_to_delete)
            assert adapter_to_delete not in model.peft_config
            assert model.active_adapters == ["default"]

            key_list = [key for key, _ in model.named_modules()]
            for key in key_list:
                _, target, _ = _get_submodules(model, key)
                attributes_to_check = getattr(target, "adapter_layer_names", []) + getattr(
                    target, "other_param_names", []
                )
                for attr in attributes_to_check:
                    assert adapter_to_delete not in attrgetter(attr)(target)

            # check auxiliary modules
            for module in model.modules():
                if isinstance(module, AuxiliaryTrainingWrapper):
                    assert adapter_to_delete not in module._adapters
                    assert module.active_adapters == ["default"]
                if isinstance(module, ModulesToSaveWrapper):
                    assert adapter_to_delete not in module.modules_to_save
                elif isinstance(module, TrainableTokensWrapper):
                    assert adapter_to_delete not in module.token_adapter.trainable_tokens_delta
                    assert adapter_to_delete not in module.token_adapter.trainable_tokens_original

            # check that we can also delete the last remaining adapter
            model.delete_adapter("default")
            assert "default" not in model.peft_config
            assert model.active_adapters == []

            for module in model.modules():
                if isinstance(module, AuxiliaryTrainingWrapper):
                    assert "default" not in module._adapters
                    assert module.active_adapters == []
                if isinstance(module, ModulesToSaveWrapper):
                    assert "default" not in module.modules_to_save
                elif isinstance(module, TrainableTokensWrapper):
                    assert "default" not in module.token_adapter.trainable_tokens_delta
                    assert "default" not in module.token_adapter.trainable_tokens_original

            input = self.prepare_inputs_for_testing()
            # note: we cannot call model(**input) because PeftModel always expects there to be at least one adapter
            model.base_model(**input)  # should not raise an error

    def _test_delete_inactive_adapter(self, model_id, config_cls, config_kwargs):
        if config_cls == AdaLoraConfig:
            pytest.skip("AdaLoRA does not support multiple adapters")

        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            adapter_to_delete = "delete_me"
            model = get_peft_model(model, config)
            model.add_adapter(adapter_to_delete, config)
            # "delete_me" is added but not activated
            model = model.to(self.torch_device)
            model.delete_adapter(adapter_to_delete)
            assert adapter_to_delete not in model.peft_config
            assert model.active_adapters == ["default"]

            key_list = [key for key, _ in model.named_modules()]
            for key in key_list:
                _, target, _ = _get_submodules(model, key)
                attributes_to_check = getattr(target, "adapter_layer_names", []) + getattr(
                    target, "other_param_names", []
                )
                for attr in attributes_to_check:
                    assert adapter_to_delete not in attrgetter(attr)(target)

            # check auxiliary modules
            for module in model.modules():
                if isinstance(module, AuxiliaryTrainingWrapper):
                    assert adapter_to_delete not in module._adapters
                    assert module.active_adapters == ["default"]
                if isinstance(module, ModulesToSaveWrapper):
                    assert adapter_to_delete not in module.modules_to_save
                elif isinstance(module, TrainableTokensWrapper):
                    assert adapter_to_delete not in module.token_adapter.trainable_tokens_delta
                    assert adapter_to_delete not in module.token_adapter.trainable_tokens_original

            # check that we can also delete the last remaining adapter
            model.delete_adapter("default")
            assert "default" not in model.peft_config
            assert model.active_adapters == []

            for module in model.modules():
                if isinstance(module, AuxiliaryTrainingWrapper):
                    assert "default" not in module._adapters
                    assert module.active_adapters == []
                if isinstance(module, ModulesToSaveWrapper):
                    assert "default" not in module.modules_to_save
                elif isinstance(module, TrainableTokensWrapper):
                    assert "default" not in module.token_adapter.trainable_tokens_delta
                    assert "default" not in module.token_adapter.trainable_tokens_original

            input = self.prepare_inputs_for_testing()
            # note: we cannot call model(**input) because PeftModel always expects there to be at least one adapter
            model.base_model(**input)  # should not raise an error

    def _test_delete_unknown_adapter_raises(self, model_id, config_cls, config_kwargs):
        # Check that we get a nice error message when trying to delete an adapter that does not exist.
        config = config_cls(base_model_name_or_path=model_id, **config_kwargs)
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            adapter_to_delete = "delete_me"
            model = get_peft_model(model, config)

            msg = "Adapter unknown-adapter does not exist"
            with pytest.raises(ValueError, match=msg):
                model.delete_adapter("unknown-adapter")

    def _test_unload_adapter(self, model_id, config_cls, config_kwargs):
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        num_params_base = len(model.state_dict())
        dummy_input = self.prepare_inputs_for_testing()
        with torch.inference_mode():
            logits_transformers = model(**dummy_input)[0]

        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )
        model = get_peft_model(model, config)
        model = model.to(self.torch_device)

        if isinstance(config, PromptLearningConfig):
            # prompt learning does not support unloading
            with pytest.raises(AttributeError):
                model = model.unload()
        else:
            self.perturb_trainable_token_weights_if_used(model, config_kwargs)
            with torch.inference_mode():
                logits_with_adapter = model(**dummy_input)[0]

            model.eval()
            model = model.unload()
            num_params_unloaded = len(model.state_dict())
            with torch.inference_mode():
                logits_unload = model(**dummy_input)[0]

            # check that PEFT layers are completely removed
            assert not any(isinstance(module, BaseTunerLayer) for module in model.modules())
            assert not hasattr(model, "peft_config")
            assert not torch.allclose(logits_with_adapter, logits_unload, atol=1e-10, rtol=1e-10)
            assert torch.allclose(logits_transformers, logits_unload, atol=1e-4, rtol=1e-4)
            assert num_params_base == num_params_unloaded

    def _test_weighted_combination_of_adapters_lora(self, model, config, adapter_list, weight_list):
        _skip_if_adding_weighted_adapters_not_supported(config)
        model.add_adapter(adapter_list[1], config)
        model.add_adapter(adapter_list[2], replace(config, r=20))
        model = model.to(self.torch_device)

        # test re-weighting single adapter
        model.add_weighted_adapter([adapter_list[0]], [weight_list[0]], "single_adapter_reweighting")

        # test svd re-weighting with multiple adapters
        model.add_weighted_adapter(adapter_list[1:], weight_list[1:], "multi_adapter_svd_reweighting")

        # test svd re-weighting with torch.svd_lowrank, which should match torch.linalg.svd
        model.add_weighted_adapter(
            adapter_list[1:], weight_list[1:], "multi_adapter_svd_lowrank_reweighting", svd_lowrank=True
        )

        # test ties_svd re-weighting with multiple adapters
        model.add_weighted_adapter(
            adapter_list[1:],
            weight_list[1:],
            "multi_adapter_ties_svd_reweighting",
            combination_type="ties_svd",
            density=0.5,
        )

        # test dare_linear_svd re-weighting with multiple adapters
        model.add_weighted_adapter(
            adapter_list[1:],
            weight_list[1:],
            "multi_adapter_dare_linear_svd_reweighting",
            combination_type="dare_linear_svd",
            density=0.5,
        )

        # test dare_ties_svd re-weighting with multiple adapters
        model.add_weighted_adapter(
            adapter_list[1:],
            weight_list[1:],
            "multi_adapter_dare_ties_svd_reweighting",
            combination_type="dare_ties_svd",
            density=0.5,
        )

        # test magnitude_prune_svd re-weighting with multiple adapters
        model.add_weighted_adapter(
            adapter_list[1:],
            weight_list[1:],
            "multi_adapter_magnitude_prune_svd_reweighting",
            combination_type="magnitude_prune_svd",
            density=0.5,
        )

        # test cat re-weighting with multiple adapters
        model.add_weighted_adapter(
            adapter_list[1:], weight_list[1:], "multi_adapter_cat_reweighting", combination_type="cat"
        )

        # test linear re-weighting with multiple adapters
        model.add_weighted_adapter(
            adapter_list[:2], weight_list[:2], "multi_adapter_linear_reweighting", combination_type="linear"
        )

        # test ties re-weighting with multiple adapters
        model.add_weighted_adapter(
            adapter_list[:2], weight_list[:2], "multi_adapter_ties_reweighting", combination_type="ties", density=0.5
        )

        # test dare_linear re-weighting with multiple adapters
        model.add_weighted_adapter(
            adapter_list[:2],
            weight_list[:2],
            "multi_adapter_dare_linear_reweighting",
            combination_type="dare_linear",
            density=0.5,
        )

        # test dare_ties re-weighting with multiple adapters
        model.add_weighted_adapter(
            adapter_list[:2],
            weight_list[:2],
            "multi_adapter_dare_ties_reweighting",
            combination_type="dare_ties",
            density=0.5,
        )

        # test magnitude_prune re-weighting with multiple adapters
        model.add_weighted_adapter(
            adapter_list[:2],
            weight_list[:2],
            "multi_adapter_magnitude_prune_reweighting",
            combination_type="magnitude_prune",
            density=0.5,
        )

        # test linear re-weighting with multiple adapters with only first adapter having non zero weight
        model.add_weighted_adapter(
            adapter_list[:2],
            [weight_list[0], 0],
            "multi_adapter_linear_reweighting_single_enabled",
            combination_type="linear",
        )

        with pytest.raises(ValueError):
            model.add_weighted_adapter(
                adapter_list[1:],
                weight_list[1:],
                "multi_adapter_linear_reweighting_uneven_r",
                combination_type="linear",
            )

        with pytest.raises(ValueError):
            model.add_weighted_adapter(
                adapter_list[1:],
                weight_list[1:],
                "multi_adapter_ties_reweighting_uneven_r",
                combination_type="ties",
                density=0.5,
            )

        with pytest.raises(ValueError):
            model.add_weighted_adapter(
                adapter_list[1:],
                weight_list[1:],
                "multi_adapter_dare_linear_reweighting_uneven_r",
                combination_type="dare_linear",
                density=0.5,
            )

        with pytest.raises(ValueError):
            model.add_weighted_adapter(
                adapter_list[1:],
                weight_list[1:],
                "multi_adapter_dare_ties_reweighting_uneven_r",
                combination_type="dare_ties",
                density=0.5,
            )

        with pytest.raises(ValueError):
            model.add_weighted_adapter(
                adapter_list[1:],
                weight_list[1:],
                "multi_adapter_magnitude_prune_reweighting_uneven_r",
                combination_type="magnitude_prune",
                density=0.5,
            )

        new_adapters = [k for k in model.peft_config.keys() if not k.startswith("adapter_")]
        for new_adapter in new_adapters:
            assert new_adapter in model.peft_config

        key_list = [key for key, _ in model.named_modules()]
        for key in key_list:
            _, target, _ = _get_submodules(model, key)
            if isinstance(target, LoraLayer):
                for adapter_name in new_adapters:
                    # for a single adapter, the result should be exact and we can check that; otherwise, we deal with
                    # approximations
                    if "single" in adapter_name:
                        new_delta_weight = target.get_delta_weight(adapter_name)
                        # A negative merge weight must also negate the resulting delta weight.
                        weighted_original_delta_weights = target.get_delta_weight(adapter_list[0]) * weight_list[0]
                        assert torch.allclose(new_delta_weight, weighted_original_delta_weights, atol=1e-4, rtol=1e-4)
                    elif "svd" in adapter_name:
                        assert target.r[adapter_name] == 20
                        if adapter_name == "multi_adapter_svd_lowrank_reweighting":
                            dw_lowrank = target.get_delta_weight(adapter_name)
                            dw_dense = target.get_delta_weight("multi_adapter_svd_reweighting")
                            assert torch.allclose(dw_lowrank, dw_dense, atol=1e-4, rtol=1e-4)
                    elif "linear" in adapter_name:
                        assert target.r[adapter_name] == 8
                    elif "cat" in adapter_name:
                        assert target.r[adapter_name] == 28

        dummy_input = self.prepare_inputs_for_testing()
        model.eval()
        for adapter_name in new_adapters:
            # ensuring new adapters pass the forward loop
            model.set_adapter(adapter_name)
            assert model.active_adapter == adapter_name
            assert model.active_adapters == [adapter_name]
            model(**dummy_input)[0]

    def _test_weighted_combination_of_adapters_ia3(self, model, config, adapter_list, weight_list):
        model.add_adapter(adapter_list[1], config)
        model.add_adapter(adapter_list[2], config)
        model = model.to(self.torch_device)

        # test re-weighting single adapter
        model.add_weighted_adapter([adapter_list[0]], [weight_list[0]], "single_adapter_reweighting")

        # test re-weighting with multiple adapters
        model.add_weighted_adapter(adapter_list[1:], weight_list[1:], "multi_adapter_reweighting")

        new_adapters = [
            "single_adapter_reweighting",
            "multi_adapter_reweighting",
        ]
        for new_adapter in new_adapters:
            assert new_adapter in model.peft_config

        dummy_input = self.prepare_inputs_for_testing()
        model.eval()
        for adapter_name in new_adapters:
            # ensuring new adapters pass the forward loop
            model.set_adapter(adapter_name)
            assert model.active_adapter == adapter_name
            assert model.active_adapters == [adapter_name]
            model(**dummy_input)[0]

    def _test_weighted_combination_of_adapters(self, model_id, config_cls, config_kwargs):
        if not issubclass(config_cls, (LoraConfig, IA3Config)):
            # This test is only applicable for Lora and IA3 configs
            return pytest.skip(f"Test not applicable for {config_cls}")
        if issubclass(config_cls, AdaLoraConfig):
            # AdaLora does not support adding more than 1 adapter
            return pytest.skip(f"Test not applicable for {config_cls}")
        if model_id.endswith("qwen2"):
            # Qwen2 fails with weighted adapter combinations using SVD
            return pytest.skip(f"Test does not work with model {model_id}")
        if "gemma" in model_id.lower():
            return pytest.skip("Combining Gemma adapters with SVD is currently failing")
        if config_kwargs.get("trainable_token_indices") is not None:
            # combining several adapters that all have trainable_token_indices raises, this is tested in
            # _test_weighted_combination_of_adapters_multiple_trainable_tokens_raises
            return pytest.skip("Combining adapters that all have trainable_token_indices is not supported")

        adapter_list = ["adapter_1", "adapter_2", "adapter_3"]
        weight_list = [0.5, 1.5, 1.5]
        negative_weight_list = [-0.5, -0.8, -1.2]
        # Initialize the config
        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            model = get_peft_model(model, copy.deepcopy(config), adapter_list[0])

            # test positive weights
            if isinstance(config, LoraConfig):
                self._test_weighted_combination_of_adapters_lora(model, config, adapter_list, weight_list)
            elif isinstance(config, IA3Config):
                self._test_weighted_combination_of_adapters_ia3(model, config, adapter_list, weight_list)

            del model
            model = self.transformers_class.from_pretrained(model_id)
            model = get_peft_model(model, config, adapter_list[0])

            # test negative weights
            if isinstance(config, LoraConfig):
                self._test_weighted_combination_of_adapters_lora(model, config, adapter_list, negative_weight_list)
            elif isinstance(config, IA3Config):
                self._test_weighted_combination_of_adapters_ia3(model, config, adapter_list, negative_weight_list)

    def _test_weighted_combination_of_adapters_multiple_trainable_tokens_raises(
        self, model_id, config_cls, config_kwargs
    ):
        # only LoRA supports trainable_token_indices together with add_weighted_adapter
        if not issubclass(config_cls, LoraConfig) or issubclass(config_cls, AdaLoraConfig):
            return pytest.skip(f"Test not applicable for {config_cls}")
        if config_kwargs.get("trainable_token_indices") is None:
            return pytest.skip("Test only applies to configs with trainable_token_indices")

        config = config_cls(base_model_name_or_path=model_id, **config_kwargs)
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
        model = get_peft_model(model, copy.deepcopy(config), "adapter_1")
        model.add_adapter("adapter_2", config)

        msg = "Cannot add weighted adapters when more than one source adapter has trainable_token_indices"
        with pytest.raises(ValueError, match=msg):
            model.add_weighted_adapter(["adapter_1", "adapter_2"], [0.5, 1.5], "combined")

    def _test_disable_adapter(self, model_id, config_cls, config_kwargs):
        task_type = config_kwargs.get("task_type")
        if (task_type == "SEQ_2_SEQ_LM") and (config_cls in (PromptTuningConfig, PromptEncoderConfig)):
            pytest.skip("Seq2Seq + prompt tuning/prompt encoder does not work with disabling adapters")

        def get_output(model):
            # helper function that works with different model types
            torch.manual_seed(0)

            if hasattr(model, "generate"):
                # let's check the scores, not the output ids, since the latter can easily be identical even if the
                # weights are slightly changed
                output = model.generate(
                    **input, max_new_tokens=1, return_dict_in_generate=True, output_scores=True
                ).scores[0]
                # take element 0, as output is a tuple
            else:
                output = model(**input)

            if hasattr(output, "images"):  # for SD
                import numpy as np

                img = output.images[0]
                return torch.from_numpy(np.array(img))

            return output

        # initialize model
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)

            # output from BASE MODEL
            input = self.prepare_inputs_for_testing()
            output_before = get_output(model)

            # output from PEFT MODEL
            if hasattr(self, "instantiate_sd_peft"):
                # SD models are instantiated differently
                peft_model = self.instantiate_sd_peft(model_id, config_cls, config_kwargs)
            else:
                config = config_cls(
                    base_model_name_or_path=model_id,
                    **config_kwargs,
                )
                peft_model = get_peft_model(model, config)

            # trainable_token_indices doesn't have support for `init_weights` so we have to do this manually
            self.perturb_trainable_token_weights_if_used(model, config_kwargs)

            output_peft = get_output(peft_model)

            # first check trivial case is not true that peft does not affect the output; for this to work, init_weight
            # must be False (if the config supports it)
            if isinstance(peft_model, StableDiffusionPipeline):
                # for SD, check that most pixels have different values
                assert (output_before != output_peft).float().mean() > 0.8
            else:
                assert not torch.allclose(output_before, output_peft)

            # output with DISABLED ADAPTER
            if isinstance(peft_model, StableDiffusionPipeline):
                with peft_model.unet.disable_adapter(), peft_model.text_encoder.disable_adapter():
                    output_peft_disabled = get_output(peft_model)
                # for SD, very rarely, a pixel can differ
                assert (output_before != output_peft_disabled).float().mean() < 1e-4
            else:
                atol, rtol = 1e-6, 1e-6
                if (platform.system() == "Windows") and (model_id == "peft-internal-testing/tiny-Llama4ForCausalLM"):
                    # for some reason, Windows CI fails with stricter tolerance
                    atol, rtol = 1e-5, 1e-5

                with peft_model.disable_adapter():
                    output_peft_disabled = get_output(peft_model)
                assert torch.allclose(output_before, output_peft_disabled, atol=atol, rtol=rtol)

                # after leaving the disable_adapter context, the output should be the same as with enabled adapter again
                # see #1501
                output_peft_after_disabled = get_output(peft_model)
                assert torch.allclose(output_peft, output_peft_after_disabled, atol=atol, rtol=rtol)

            # TODO: add tests to check if disabling adapters works after calling merge_adapter

    def _test_adding_multiple_adapters_with_bias_raises(self, model_id, config_cls, config_kwargs):
        config_kwargs = config_kwargs.copy()
        config_kwargs["bias"] = "all"
        try:
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
        except TypeError:
            pytest.skip(f"{config_cls} does not support the 'bias' argument, skipping this test.")

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            model = get_peft_model(model, config, "adapter0")

            if config_cls == LoraConfig or config_cls == AdaLoraConfig:
                with pytest.raises(ValueError):
                    model.add_adapter("adapter1", replace(config, r=20))

            if config_cls == BOFTConfig:
                with pytest.raises(ValueError):
                    model.add_adapter("adapter1", replace(config, boft_block_num=1, boft_block_size=0))

            # (superficial) test that the model is not left in a half-initialized state when adding an adapter fails
            assert "adapter1" not in model.peft_config
            assert "adapter1" not in model.base_model.peft_config

    def _test_passing_input_embeds_works(self, test_name, model_id, config_cls, config_kwargs):
        # https://github.com/huggingface/peft/issues/727
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = get_peft_model(model, config, adapter_name="test-adapter").to(self.torch_device)
            dummy_input = self.prepare_inputs_for_testing()
            inputs_embeds = model.get_input_embeddings()(dummy_input["input_ids"])
            # just check that no error is raised
            model.forward(inputs_embeds=inputs_embeds)

    def _test_lora_conversion(self, model_id, config_cls, config_kwargs):
        # This is a simple test that converting a non-LoRA adapter to LoRA works. If the model doesn't support
        # conversion, the test is skipped. For detailed tests of this functionality, check test_lora_conversion.py,
        # which provides depper tests. The purpose of this test is only provide a broad check across PEFT methods.
        torch.manual_seed(0)
        if "qwen2" in model_id:  # dummy qwen2 has very small weights
            rank = 4
        else:
            rank = 8

        if config_cls == GraloraConfig:
            # GraLoRA exhibits higher conversion error
            max_mse = 1.0
        else:
            # relatively high upper limit for MSE since we have to work with a low LoRA rank for dummy models
            max_mse = 0.5

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            model = get_peft_model(model, config).eval()

            if not model.supports_lora_conversion():
                pytest.skip(f"{config_cls.__name__} does not support LoRA conversion")
            if ("OPT" in model_id) and ("fc1" in config.target_modules):
                # the fc1 and fc2 layers in OPT have size (16, 4), thus choose smaller rank
                rank = 4

            X = self.prepare_inputs_for_testing()
            with torch.no_grad():
                with model.disable_adapter():
                    output_base = model(**X, output_hidden_states=True)
                output_before = model(**X, output_hidden_states=True)

            # create the converted lora adapter
            lora_config, state_dict = convert_to_lora(model, rank=rank)
            del model

            # load the converted LoRA model
            model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
            model = get_peft_model(model, lora_config).eval()
            load_result = set_peft_model_state_dict(model, state_dict)
            assert not load_result.unexpected_keys

            with torch.no_grad():
                output_after = model(**X, output_hidden_states=True)

            diff1 = output_before.hidden_states[-1] - output_base.hidden_states[-1]
            diff2 = output_after.hidden_states[-1] - output_base.hidden_states[-1]
            mse = torch.nn.functional.mse_loss(diff1, diff2).item()
            assert mse < max_mse, f"LoRA conversion MSE too high, {mse:.4f}, only {max_mse:.1f} allowed"

    def _test_get_base_model_state_dict(self, model_id, config_cls, config_kwargs):
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)

        base_model_keys = set(model.state_dict().keys())
        original_state_dict = {k: v.clone() for k, v in model.state_dict().items()}

        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )
        peft_model = get_peft_model(model, config)

        extracted_state_dict = get_base_model_state_dict(peft_model)
        assert set(extracted_state_dict.keys()) == base_model_keys

        for key in original_state_dict:
            assert torch.allclose(original_state_dict[key], extracted_state_dict[key]), f"Value mismatch for key {key}"

        # set_base_model_state_dict is the inverse of get_base_model_state_dict, so we check the roundtrip here as
        # well: perturb the base weights, load the original state dict back and expect the original weights again.
        # Doing it in the same test gives the setter the same method/model coverage as the getter without paying for a
        # second parametrization over the whole matrix.
        with torch.no_grad():
            for param in peft_model.get_base_model().parameters():
                if param.is_floating_point():
                    param.add_(torch.randn_like(param) * 0.1)

        result = set_base_model_state_dict(peft_model, original_state_dict, strict=False)
        assert not result.missing_keys, f"Missing keys: {result.missing_keys}"
        assert not result.unexpected_keys, f"Unexpected keys: {result.unexpected_keys}"

        restored_state_dict = get_base_model_state_dict(peft_model)
        for key in original_state_dict:
            assert torch.allclose(original_state_dict[key], restored_state_dict[key]), f"Roundtrip failed for {key}"
