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
import dataclasses
import json
import re
from copy import deepcopy
from unittest.mock import Mock

import diffusers
import packaging.version
import pytest
import torch
from diffusers import StableDiffusionPipeline
from parameterized import parameterized
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import apply_activation_checkpointing
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    BitsAndBytesConfig,
    GPT2Config,
    GPT2ForSequenceClassification,
)
from transformers.pytorch_utils import Conv1D

from peft import (
    AdaptionPromptConfig,
    FrodConfig,
    IA3Config,
    LoHaConfig,
    LoraConfig,
    MultitaskPromptTuningConfig,
    NoMatchingPeftModuleError,
    PeftError,
    PeftModel,
    PrefixTuningConfig,
    PromptEncoderConfig,
    PromptTuningConfig,
    PveraConfig,
    RandLoraConfig,
    TinyLoraConfig,
    UniLoraConfig,
    VBLoRAConfig,
    VeraConfig,
    get_layer_status,
    get_model_status,
    get_peft_model,
)
from peft.tuners.lora.layer import LoraLayer
from peft.tuners.tuners_utils import (
    BaseTuner,
    BaseTunerLayer,
    _filter_state_dict_by_key_prefixes,
    _get_tuner_state_dict_key_prefixes,
    _maybe_include_all_linear_layers,
    check_target_module_exists,
    inspect_matched_modules,
)
from peft.tuners.tuners_utils import (
    _find_minimal_target_modules as find_minimal_target_modules,
)
from peft.utils import INCLUDE_LINEAR_LAYERS_SHORTHAND, ModulesToSaveWrapper, infer_device
from peft.utils.constants import DUMMY_MODEL_CONFIG, MIN_TARGET_MODULES_FOR_OPTIMIZATION
from peft.utils.healthcheck import format_healthcheck, run_healthcheck
from peft.utils.quantization_utils import Bnb8bitBackend

from .testing_utils import hub_online_once, require_bitsandbytes, require_non_cpu


# TODO: remove once Diffusers 0.40 is released
is_diffusers_ge_v040 = packaging.version.parse(diffusers.__version__) >= packaging.version.parse("0.40.0.dev0")

# Implements tests for regex matching logic common for all BaseTuner subclasses, and
# tests for correct behaviour with different config kwargs for BaseTuners (Ex: feedforward for IA3, etc) and
# tests for utility function to include all linear layers

REGEX_TEST_CASES = [
    # tuple of
    # 1. key
    # 2. target_modules
    # 3. layers_to_transform
    # 4. layers_pattern
    # 5. expected result
    # some basic examples
    ("", [], None, None, False),
    ("", ["foo"], None, None, False),
    ("foo", [], None, None, False),
    ("foo", ["foo"], None, None, True),
    ("foo", ["bar"], None, None, False),
    ("foo", ["foo", "bar"], None, None, True),
    # with regex
    ("foo", "foo", None, None, True),
    ("foo", ".*oo", None, None, True),
    ("foo", "fo.*", None, None, True),
    ("foo", ".*bar.*", None, None, False),
    ("foobar", ".*oba.*", None, None, True),
    # with layers_to_transform
    ("foo.bar.1.baz", ["baz"], [1], ["bar"], True),
    ("foo.bar.1.baz", ["baz"], [0], ["bar"], False),
    ("foo.bar.1.baz", ["baz"], [2], ["bar"], False),
    ("foo.bar.10.baz", ["baz"], [0], ["bar"], False),
    ("foo.bar.10.baz", ["baz"], [1], ["bar"], False),
    ("foo.bar.1.baz", ["baz"], [0, 1, 2], ["bar"], True),
    ("foo.bar.1.baz", ["baz", "spam"], [1], ["bar"], True),
    ("foo.bar.1.baz", ["baz", "spam"], [0, 1, 2], ["bar"], True),
    ("bar.1.baz", ["baz"], [0, 2], ["bar"], False),
    ("bar.1.baz", ["baz"], [0, 1, 2], ["foo"], False),
    ("bar.1.baz", ["baz"], [0, 2], ["bar"], False),
    ("bar.1.baz", ["baz"], [0, 1, 2], ["bar"], True),
    # empty layers_pattern
    ("foo.whatever.1.baz", ["baz"], [1], [], True),
    ("foo.whatever.1.baz", ["baz"], [0], [], False),
    ("foo.whatever.1.baz", ["baz"], [1], "", True),
    ("foo.whatever.1.baz", ["baz"], [0], "", False),
    ("foo.whatever.1.baz", ["baz"], [1], None, True),
    ("foo.whatever.1.baz", ["baz"], [0], None, False),
    # some realistic examples: transformers model
    ("transformer.h.1.attn.attention.q_proj.foo", ["q_proj"], None, [], False),
    ("transformer.h.1.attn.attention.q_proj", [], None, [], False),
    ("transformer.h.1.attn.attention.q_proj", ["q_proj"], None, [], True),
    ("transformer.h.1.attn.attention.q_proj", ["q_proj", "v_proj"], None, [], True),
    ("transformer.h.1.attn.attention.resid_dropout", ["q_proj", "v_proj"], None, [], False),
    ("transformer.h.1.attn.attention.q_proj", ["q_proj"], [1], ["h"], True),
    ("transformer.h.1.attn.attention.q_proj", ["q_proj"], [0], ["h"], False),
    ("transformer.h.1.attn.attention.q_proj", ["q_proj"], [2], ["h"], False),
    ("transformer.h.1.attn.attention.q_proj", ["q_proj"], [0, 1, 2], ["h"], True),
    ("transformer.h.1.attn.attention.q_proj", ["q_proj", "v_proj"], [0, 1, 2], ["h"], True),
    ("foo.bar.q_proj", ["q_proj"], None, [], True),
    ("foo.bar.1.baz", ["baz"], [1], ["foo"], False),
    ("foo.bar.001.baz", ["baz"], [1], ["bar"], True),
    ("foo.bar.1.spam.2.baz", ["baz"], [1], ["bar"], True),
    ("foo.bar.2.spam.1.baz", ["baz"], [1], ["bar"], False),
    # same as previous 3 but without prefix before 'bar'; used not to match, but now matches
    ("bar.001.baz", ["baz"], [1], ["bar"], True),
    ("bar.1.spam.2.baz", ["baz"], [1], ["bar"], True),
    ("bar.2.spam.1.baz", ["baz"], [1], ["bar"], False),
    # other corner cases. For ex, below is a case where layers_pattern
    # is one of the target nn.modules
    ("foo.bar.1.baz", ["baz"], [1], ["baz"], False),
    # some realistic examples: module using nn.Sequential, without and with prefix before 'blocks'
    ("blocks.1.weight", ["weight"], [1], ["blocks"], True),
    ("blocks.1.bias", ["weight"], [1], ["blocks"], False),
    ("mlp.blocks.1.weight", ["weight"], [1], ["blocks"], True),
    ("mlp.blocks.1.bias", ["weight"], [1], ["blocks"], False),
    # multiple indices could potential match, we want the first one to count
    ("model.layers.1.layers.0.up_proj", ["up_proj"], [1], ["layers"], True),
    ("model.layers.1.layers.0.up_proj", ["up_proj"], [0], ["layers"], False),
    ("layers.1.layers.0.up_proj", ["up_proj"], [1], ["layers"], True),
    ("layers.1.layers.0.up_proj", ["up_proj"], [0], ["layers"], False),
    # if the user specifies it, we can also target the later index with layers_to_transform
    ("model.layers.1.layers.0.up_proj", ["up_proj"], [1], [r"\d+\.layers"], False),
    ("model.layers.1.layers.0.up_proj", ["up_proj"], [0], [r"\d+\.layers"], True),
    ("layers.1.layers.0.up_proj", ["up_proj"], [1], [r"\d+\.layers"], False),
    ("layers.1.layers.0.up_proj", ["up_proj"], [0], [r"\d+\.layers"], True),
]

MAYBE_INCLUDE_ALL_LINEAR_LAYERS_TEST_CASES = [
    # model_name, model_type, initial_target_modules, expected_target_modules
    # test for a causal Llama model
    (
        "peft-internal-testing/tiny-random-LlamaForCausalLM",
        "causal",
        INCLUDE_LINEAR_LAYERS_SHORTHAND,
        ["k_proj", "v_proj", "q_proj", "o_proj", "down_proj", "up_proj", "gate_proj"],
    ),
    # test for a Llama model without the LM head
    (
        "peft-internal-testing/tiny-random-LlamaForCausalLM",
        "base",
        INCLUDE_LINEAR_LAYERS_SHORTHAND,
        ["k_proj", "v_proj", "q_proj", "o_proj", "down_proj", "up_proj", "gate_proj"],
    ),
    # test for gpt2 with Conv1D layers
    ("hf-internal-testing/tiny-random-gpt2", "causal", INCLUDE_LINEAR_LAYERS_SHORTHAND, ["c_attn", "c_proj", "c_fc"]),
    # test for T5 model
    (
        "peft-internal-testing/tiny-random-t5",
        "seq2seq",
        INCLUDE_LINEAR_LAYERS_SHORTHAND,
        ["k", "q", "v", "o", "wi", "wo"],
    ),
    # test for GPTNeoX. output module list should exclude classification head - which is named as "embed_out" instead of
    # the usual "lm_head" for GPTNeoX
    (
        "peft-internal-testing/tiny-random-GPTNeoXForCausalLM",
        "causal",
        INCLUDE_LINEAR_LAYERS_SHORTHAND,
        ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
    ),
]

# tests for a few args that should remain unchanged
MAYBE_INCLUDE_ALL_LINEAR_LAYERS_TEST_INTERNALS = [
    # initial_target_modules, expected_target_modules
    (["k_proj"], ["k_proj"]),
    # test with target_modules as None
    (None, None),
    # test with target_modules as a regex expression
    (".*(q_proj|v_proj)$", ".*(q_proj|v_proj)$"),
]

BNB_QUANTIZATIONS = [("4bit",), ("8bit",)]
BNB_TEST_CASES = [(x + y) for x in MAYBE_INCLUDE_ALL_LINEAR_LAYERS_TEST_CASES for y in BNB_QUANTIZATIONS]


class TestPeftCustomKwargs:
    r"""
    Test if the PeftModel is instantiated with correct behaviour for custom kwargs. This includes:
    - test if regex matching works correctly
    - test if adapters handle custom kwargs the right way e.g. IA3 for `feedforward_modules`

    """

    transformers_class_map = {"causal": AutoModelForCausalLM, "seq2seq": AutoModelForSeq2SeqLM, "base": AutoModel}

    @parameterized.expand(REGEX_TEST_CASES)
    def test_regex_matching_valid(self, key, target_modules, layers_to_transform, layers_pattern, expected_result):
        # We use a LoRA Config for testing, but the regex matching function is common for all BaseTuner subclasses.
        # example model_id for config initialization. key is matched only against the target_modules given, so this can be any model
        model_id = "peft-internal-testing/tiny-OPTForCausalLM-lora"
        config = LoraConfig(
            base_model_name_or_path=model_id,
            target_modules=target_modules,
            layers_pattern=layers_pattern,
            layers_to_transform=layers_to_transform,
        )
        actual_result = bool(check_target_module_exists(config, key))
        assert actual_result == expected_result

    def test_module_matching_lora(self):
        # peft models that have a module matching method to inspect the matching modules to allow
        # users to easily debug their configuration. Here we only test a single case, not all possible combinations of
        # configs that could exist. This is okay as the method calls `check_target_module_exists` internally, which
        # has been extensively tested above.
        model_id = "peft-internal-testing/tiny-random-BloomForCausalLM"
        with hub_online_once(model_id):
            model = AutoModel.from_pretrained(model_id)
        # by default, this model matches query_key_value
        config = LoraConfig()
        peft_model = get_peft_model(model, config)

        output = inspect_matched_modules(peft_model)  # inspects default adapter for peft_model
        matched = output["matched"]
        expected = [
            "h.0.self_attention.query_key_value",
            "h.1.self_attention.query_key_value",
            "h.2.self_attention.query_key_value",
            "h.3.self_attention.query_key_value",
            "h.4.self_attention.query_key_value",
        ]
        assert matched == expected  # module lists should match exactly

        # no overlap with matched modules
        unmatched = output["unmatched"]
        for key in expected:
            assert key not in unmatched

    def test_feedforward_matching_ia3(self):
        model_id = "peft-internal-testing/tiny-random-T5ForConditionalGeneration"
        with hub_online_once(model_id):
            model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
        # simple example for just one t5 block for testing
        config_kwargs = {
            "target_modules": ".*encoder.*block.0.*(SelfAttention|EncDecAttention|DenseReluDense).(k|q|v|wo|wi)$",
            "feedforward_modules": ["wo", "wi"],
        }
        config = IA3Config(base_model_name_or_path=model_id, **config_kwargs)
        peft_model = get_peft_model(model, config)
        output = inspect_matched_modules(peft_model)  # inspects default adapter for peft_model
        matched = output["matched"]
        expected = [
            "encoder.block.0.layer.0.SelfAttention.q",
            "encoder.block.0.layer.0.SelfAttention.k",
            "encoder.block.0.layer.0.SelfAttention.v",
            "encoder.block.0.layer.1.DenseReluDense.wi",
            "encoder.block.0.layer.1.DenseReluDense.wo",
        ]
        expected_feedforward = [
            "encoder.block.0.layer.1.DenseReluDense.wi",
            "encoder.block.0.layer.1.DenseReluDense.wo",
        ]
        assert matched == expected  # not required since we do similar checks above, but just to be sure
        module_dict = dict(model.named_modules())
        for key in matched:
            module = module_dict[key]
            if key in expected_feedforward:
                assert module.is_feedforward
            else:  # other IA3 modules should not be marked as feedforward
                assert not module.is_feedforward

    @parameterized.expand(MAYBE_INCLUDE_ALL_LINEAR_LAYERS_TEST_CASES)
    def test_maybe_include_all_linear_layers_lora(
        self, model_id, model_type, initial_target_modules, expected_target_modules
    ):
        with hub_online_once(model_id):
            model = self.transformers_class_map[model_type].from_pretrained(model_id)
        config_cls = LoraConfig
        self._check_match_with_expected_target_modules(
            model_id, model, config_cls, initial_target_modules, expected_target_modules
        )

    @parameterized.expand(BNB_TEST_CASES)
    @require_non_cpu
    @require_bitsandbytes
    def test_maybe_include_all_linear_layers_lora_bnb(
        self, model_id, model_type, initial_target_modules, expected_target_modules, quantization
    ):
        if quantization == "4bit":
            config_kwargs = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True)}
        elif quantization == "8bit":
            config_kwargs = {"quantization_config": BitsAndBytesConfig(load_in_8bit=True)}

        with hub_online_once(model_id):
            model = self.transformers_class_map[model_type].from_pretrained(
                model_id, device_map="auto", **config_kwargs
            )
        config_cls = LoraConfig
        self._check_match_with_expected_target_modules(
            model_id, model, config_cls, initial_target_modules, expected_target_modules
        )

    def _check_match_with_expected_target_modules(
        self, model_id, model, config_cls, initial_target_modules, expected_target_modules
    ):
        """
        Helper function for the test for `_maybe_include_all_linear_layers`
        """
        actual_config = config_cls(base_model_name_or_path=model_id, target_modules=initial_target_modules)
        expected_config = config_cls(base_model_name_or_path=model_id, target_modules=expected_target_modules)
        model_copy = deepcopy(model)
        actual_model = get_peft_model(model, peft_config=actual_config)
        expected_model = get_peft_model(model_copy, peft_config=expected_config)
        expected_model_module_dict = dict(expected_model.named_modules())
        # compare the two models and assert that all layers are of the same type
        for name, actual_module in actual_model.named_modules():
            expected_module = expected_model_module_dict[name]
            assert type(actual_module) is type(expected_module)

    def test_maybe_include_all_linear_layers_ia3_loha(self):
        model_id, initial_target_modules, expected_target_modules = (
            "peft-internal-testing/tiny-random-LlamaForCausalLM",
            INCLUDE_LINEAR_LAYERS_SHORTHAND,
            ["k_proj", "v_proj", "q_proj", "o_proj", "down_proj", "up_proj", "gate_proj"],
        )
        with hub_online_once(model_id):
            model_ia3 = AutoModelForCausalLM.from_pretrained(model_id)
        model_loha = deepcopy(model_ia3)
        config_classes = [IA3Config, LoHaConfig]
        models = [model_ia3, model_loha]
        for config_cls, model in zip(config_classes, models):
            self._check_match_with_expected_target_modules(
                model_id, model, config_cls, initial_target_modules, expected_target_modules
            )

    @parameterized.expand(MAYBE_INCLUDE_ALL_LINEAR_LAYERS_TEST_INTERNALS)
    def test_maybe_include_all_linear_layers_internals(self, initial_target_modules, expected_target_modules):
        model_id = "peft-internal-testing/tiny-random-LlamaForCausalLM"
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id)
        config = LoraConfig(base_model_name_or_path=model_id, target_modules=initial_target_modules)
        new_config = _maybe_include_all_linear_layers(config, model)
        if isinstance(expected_target_modules, list):
            # assert that expected and actual target_modules have the same items
            assert set(new_config.target_modules) == set(expected_target_modules)
        else:
            assert new_config.target_modules == expected_target_modules

    def test_maybe_include_all_linear_layers_diffusion(self):
        model_id = "hf-internal-testing/tiny-sd-pipe"
        with hub_online_once(model_id):
            model = StableDiffusionPipeline.from_pretrained(model_id)
        config = LoraConfig(base_model_name_or_path=model_id, target_modules="all-linear")

        # all linear layers should be converted
        num_linear = sum(isinstance(module, (nn.Linear, Conv1D)) for module in model.unet.modules())
        model.unet = get_peft_model(model.unet, config)
        num_lora = sum(isinstance(module, LoraLayer) for module in model.unet.modules())
        assert num_lora == num_linear

    def test_maybe_include_all_linear_does_not_target_classifier_head(self):
        # See issue 2027
        # Ensure that if a SEQ_CLS model is being used with target_modules="all-linear", the classification head is not
        # targeted by the adapter layer.
        model_id = "peft-internal-testing/tiny-random-LlamaForCausalLM"
        with hub_online_once(model_id):
            model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=10)
        # sanity check
        assert isinstance(model.score, nn.Linear)

        num_linear = sum(isinstance(module, (nn.Linear, Conv1D)) for module in model.modules())

        config = LoraConfig(task_type="SEQ_CLS", target_modules="all-linear")
        model = get_peft_model(model, config)
        assert isinstance(model.base_model.score, ModulesToSaveWrapper)

        # the bug was that these were lora.Linear instances
        assert isinstance(model.base_model.score.original_module, nn.Linear)
        assert isinstance(model.base_model.score.modules_to_save["default"], nn.Linear)

        # ensure that all but one linear layer was targeted by LoRA
        num_lora = sum(isinstance(module, LoraLayer) for module in model.modules())
        assert num_lora == num_linear - 1

    @parameterized.expand(MAYBE_INCLUDE_ALL_LINEAR_LAYERS_TEST_CASES)
    def test_all_linear_nested_targets_correct_layers(
        self, model_id, model_type, initial_target_modules, expected_target_modules
    ):
        # See 2390
        # Ensure that if adapter layers are already applied, we don't get nested adapter layers (e.g. LoRA targeting the
        # lora_A, lora_B layers)
        with hub_online_once(model_id):
            model = self.transformers_class_map[model_type].from_pretrained(model_id)
        config_cls = LoraConfig
        self._check_match_with_expected_target_modules(
            model_id, model, config_cls, initial_target_modules, expected_target_modules
        )
        # re-use the same model, i.e. the adapter is already applied
        self._check_match_with_expected_target_modules(
            model_id, model, config_cls, initial_target_modules, expected_target_modules
        )

    def test_add_second_adapter_with_all_linear_works(self):
        # See 2390 Similar test to test_all_linear_nested_targets_correct_layers above, but using add_adapter instead of
        # calling get_peft_model in an already adapted model
        model_id = "peft-internal-testing/tiny-random-LlamaForCausalLM"
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id)

        # important: don't reuse the first config, since config.target_modules will be overwritten, which would make the
        # test pass trivially.
        config0 = LoraConfig(target_modules=INCLUDE_LINEAR_LAYERS_SHORTHAND)
        config1 = LoraConfig(target_modules=INCLUDE_LINEAR_LAYERS_SHORTHAND)

        model = get_peft_model(model, config0)
        model.add_adapter(adapter_name="other", peft_config=config1)

        # both configs should result in the same target modules being chosen (remember that config.target_modules will
        # be replaced by the actual set of target_modules)
        assert config0.target_modules == config1.target_modules

        for layer in model.base_model.model.model.layers:
            projs = (
                layer.self_attn.q_proj,
                layer.self_attn.v_proj,
                layer.self_attn.k_proj,
                layer.mlp.gate_proj,
                layer.mlp.up_proj,
                layer.mlp.down_proj,
            )
            for proj in projs:
                # the targeted layer itself, which in the base model was the nn.Linear layer, is now a LoraLayer
                assert isinstance(proj, LoraLayer)
                # all children of that layer are still normal nn.Linear layers
                assert isinstance(proj.base_layer, nn.Linear)
                assert isinstance(proj.lora_A["default"], nn.Linear)
                assert isinstance(proj.lora_B["default"], nn.Linear)
                assert isinstance(proj.lora_A["other"], nn.Linear)
                assert isinstance(proj.lora_B["other"], nn.Linear)


class MLP(nn.Module):
    def __init__(self, bias=True):
        super().__init__()
        self.lin0 = nn.Linear(10, 20, bias=bias)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(0.5)
        self.lin1 = nn.Linear(20, 2, bias=bias)
        self.sm = nn.LogSoftmax(dim=-1)


class TestTargetedModuleNames:
    """Check that the attribute targeted_module_names is correctly set.

    This checks LoRA and IA³, but this should be sufficient, testing all other tuners is not necessary.
    """

    def test_one_targeted_module_regex(self):
        model = MLP()
        model = get_peft_model(model, LoraConfig(target_modules="lin0"))
        assert model.targeted_module_names == ["lin0"]

    def test_two_targeted_module_regex(self):
        model = MLP()
        model = get_peft_model(model, LoraConfig(target_modules="lin.*"))
        assert model.targeted_module_names == ["lin0", "lin1"]

    def test_one_targeted_module_list(self):
        model = MLP()
        model = get_peft_model(model, LoraConfig(target_modules=["lin0"]))
        assert model.targeted_module_names == ["lin0"]

    def test_two_targeted_module_list(self):
        model = MLP()
        model = get_peft_model(model, LoraConfig(target_modules=["lin0", "lin1"]))
        assert model.targeted_module_names == ["lin0", "lin1"]

    def test_ia3_targeted_module_regex(self):
        model = MLP()
        model = get_peft_model(model, IA3Config(target_modules=".*lin.*", feedforward_modules=".*lin.*"))
        assert model.targeted_module_names == ["lin0", "lin1"]

    def test_ia3_targeted_module_list(self):
        model = MLP()
        model = get_peft_model(model, IA3Config(target_modules=["lin0", "lin1"], feedforward_modules=["lin0", "lin1"]))
        assert model.targeted_module_names == ["lin0", "lin1"]

    def test_realistic_example(self):
        model_id = "peft-internal-testing/tiny-random-BloomForCausalLM"
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id)
        config = LoraConfig(task_type="CAUSAL_LM")
        model = get_peft_model(model, config)
        expected = [
            f"transformer.h.{i}.self_attention.query_key_value" for i in range(len(model.base_model.transformer.h))
        ]
        assert model.targeted_module_names == expected

    @pytest.mark.parametrize("layers_pattern", [None, "layers", ["h", "layers"]])
    def test_layers_to_transform_filters_by_layer_not_expert_index(self, layers_pattern):
        # Test fix to issue #3016
        # The layer-index regex used a greedy ".*" prefix, so for MoE paths like
        # "model.layers.1.mlp.experts.0.up_proj" it captured the expert index instead of the layer
        # index, making layers_to_transform target the wrong modules.
        class ToyMoEBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = nn.Module()
                self.self_attn.q_proj = nn.Linear(4, 4, bias=False)

                self.mlp = nn.Module()
                self.mlp.experts = nn.ModuleList([nn.Module() for _ in range(2)])
                for e in range(2):
                    self.mlp.experts[e].up_proj = nn.Linear(4, 4, bias=False)

        class ToyMoEModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([ToyMoEBlock() for _ in range(4)])

        config = LoraConfig(
            target_modules=["q_proj", "up_proj"],
            layers_pattern=layers_pattern,
            layers_to_transform=[1],
            r=2,
            lora_alpha=4,
        )
        model = get_peft_model(ToyMoEModel(), config)

        # only layer 1's modules should be targeted, both experts included.
        # Under the bug, layers.1.experts.0 was misread as layer 0 and dropped, and a
        # layers.2.experts.1 module could be misread as layer 1 and wrongly included.
        expected = {
            "model.layers.1.self_attn.q_proj",
            "model.layers.1.mlp.experts.0.up_proj",
            "model.layers.1.mlp.experts.1.up_proj",
        }
        assert set(model.targeted_module_names) == expected


class TestTargetedParameterNames:
    """Check that the attribute targeted_parameter_names (via target_parameters) is correctly set.

    This is only implemented for LoRA. Regex matching is currently not implemented.
    """

    def test_one_targeted_parameters_list(self):
        model = MLP()
        model = get_peft_model(model, LoraConfig(target_parameters=["lin0.weight"]))
        assert model.targeted_parameter_names == ["lin0.weight"]

    def test_two_targeted_parameters_list(self):
        model = MLP()
        model = get_peft_model(model, LoraConfig(target_parameters=["lin0.weight", "lin1.weight"]))
        assert model.targeted_parameter_names == ["lin0.weight", "lin1.weight"]

    def test_realistic_example(self):
        model_id = "peft-internal-testing/tiny-random-LlamaForCausalLM"
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id)
        config = LoraConfig(target_modules=[], task_type="CAUSAL_LM", target_parameters=["v_proj.weight"])
        model = get_peft_model(model, config)
        expected = [
            f"model.layers.{i}.self_attn.v_proj.weight" for i in range(len(model.base_model.model.model.layers))
        ]
        assert model.targeted_parameter_names == expected


class TestExcludedModuleNames:
    """Check that the attribute exclude_module is correctly set.

    This checks LoRA and IA³, but this should be sufficient, testing all other tuners is not necessary.
    """

    def test_two_excluded_module_regex(self):
        model = MLP()
        model = get_peft_model(model, LoraConfig(target_modules=("lin.*"), exclude_modules="lin0"))
        assert model.targeted_module_names == ["lin1"]

    def test_two_excluded_module_list(self):
        model = MLP()
        model = get_peft_model(model, LoraConfig(target_modules=["lin0", "lin1"], exclude_modules="lin0"))
        assert model.targeted_module_names == ["lin1"]

    def test_multiple_excluded_modules_list(self):
        model = MLP()
        model = get_peft_model(model, LoraConfig(target_modules=["lin0", "lin1"], exclude_modules=["lin0"]))
        assert model.targeted_module_names == ["lin1"]

    def test_ia3_two_excluded_module_regex(self):
        model = MLP()
        model = get_peft_model(
            model, IA3Config(target_modules=".*lin.*", feedforward_modules=".*lin.*", exclude_modules="lin0")
        )
        assert model.targeted_module_names == ["lin1"]

    def test_ia3_multiple_excluded_modules_list(self):
        model = MLP()
        model = get_peft_model(
            model, IA3Config(target_modules=["lin0", "lin1"], feedforward_modules=".*lin.*", exclude_modules=["lin1"])
        )
        assert model.targeted_module_names == ["lin0"]

    def test_all_modules_excluded(self):
        model = MLP()
        with pytest.raises(ValueError, match="All modules were excluded"):
            get_peft_model(
                model,
                LoraConfig(
                    target_modules=["lin0", "lin1", "relu", "drop", "sm"],
                    exclude_modules=["lin0", "lin1", "relu", "drop", "sm"],
                ),
            )

    def test_no_modules_matched(self):
        model = MLP()
        with pytest.raises(ValueError, match="Target modules .* not found in the base model"):
            get_peft_model(model, LoraConfig(target_modules=["non_existent_module"]))

    def test_no_modules_matched_second_adapter(self):
        # A second adapter whose target_modules match nothing must raise just like the first adapter does
        # (test_no_modules_matched). The no-match check used to read targeted_module_names, which accumulates
        # across adapters, so once the first adapter matched a module the second was silently accepted.
        # See https://github.com/huggingface/peft/issues/3533.
        model = MLP()
        model = get_peft_model(model, LoraConfig(target_modules=["lin0"]))
        with pytest.raises(NoMatchingPeftModuleError, match="Target modules .* not found in the base model"):
            model.add_adapter("other", LoraConfig(target_modules=["non_existent_module"]))

    def test_failed_second_adapter_injection_does_not_leave_orphaned_parameters(self):
        # Make the first target valid and the second target invalid for a Mamba model. The failed add_adapter call must
        # not leave the valid target partially updated even though validation fails later in the target list.
        class MambaLikeModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.safe = nn.Linear(4, 4, bias=False)
                self.out_proj = nn.Linear(4, 4, bias=False)
                self.config = type("Config", (), {"model_type": "mamba"})()

            def forward(self, inputs):
                return self.out_proj(self.safe(inputs))

        model = get_peft_model(MambaLikeModel(), LoraConfig(target_modules=["safe"]))

        with pytest.raises(ValueError, match="incompatible with Mamba-based models"):
            model.add_adapter("other", LoraConfig(target_modules=["safe", "out_proj"]))

        # Rolling back the config is not enough: the failed adapter must not remain in the model state dict either.
        assert list(model.peft_config) == ["default"]
        assert not any(".other." in key for key in model.state_dict())

    def test_failed_initial_adapter_injection_does_not_mutate_model(self):
        # Snapshot a plain base model before a later target rejects the initial adapter injection.
        class MambaLikeModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.safe = nn.Linear(4, 4, bias=False)
                self.out_proj = nn.Linear(4, 4, bias=False)
                self.config = type("Config", (), {"model_type": "mamba"})()

            def forward(self, inputs):
                return self.out_proj(self.safe(inputs))

        model = MambaLikeModel()
        state_dict_before = deepcopy(model.state_dict())

        with pytest.raises(ValueError, match="incompatible with Mamba-based models"):
            get_peft_model(model, LoraConfig(target_modules=["safe", "out_proj"]))

        # A failed first injection must leave both the model structure and its registered parameters unchanged.
        assert not hasattr(model, "peft_config")
        assert set(model.state_dict()) == set(state_dict_before)
        for key, value in state_dict_before.items():
            assert torch.equal(model.state_dict()[key], value)

    def test_second_adapter_only_modules_to_save_raises(self):
        # A second adapter is held to the same standard as a first one: if its target_modules match nothing, it
        # raises even when modules_to_save matches.
        # See https://github.com/huggingface/peft/issues/3533.
        model = MLP()
        model = get_peft_model(model, LoraConfig(target_modules=["lin0"]))
        with pytest.raises(NoMatchingPeftModuleError, match="No modules were targeted for adaptation"):
            model.add_adapter("other", LoraConfig(target_modules=["non_existent_module"], modules_to_save=["lin1"]))

    def test_no_matching_peft_module_error_hierarchy(self):
        # NoMatchingPeftModuleError stays a ValueError for backwards compatibility and a PeftError for interception
        assert issubclass(NoMatchingPeftModuleError, ValueError)
        assert issubclass(NoMatchingPeftModuleError, PeftError)

    def test_targeted_module_names_unique_across_adapters(self):
        # targeted_module_names records each module once, even when several adapters target the same module
        model = MLP()
        model = get_peft_model(model, LoraConfig(target_modules=["lin1"]))
        model.add_adapter("other", LoraConfig(target_modules=["lin0", "lin1"]))
        assert model.base_model.targeted_module_names == ["lin1", "lin0"]

    def test_some_modules_excluded_some_unmatched(self):
        model = MLP()
        with pytest.raises(ValueError, match="No modules were targeted for adaptation"):
            get_peft_model(model, LoraConfig(target_modules=["lin0", "non_existent_module"], exclude_modules=["lin0"]))

    def test_exclude_modules_not_used(self):
        model = MLP()
        with pytest.warns(UserWarning, match="You have passed exclude_modules=.* but no modules were excluded"):
            get_peft_model(model, LoraConfig(target_modules=["lin1"], exclude_modules=["non_existent_module"]))

    def test_realistic_example(self):
        model_id = "peft-internal-testing/tiny-random-BloomForCausalLM"
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id)
        config = LoraConfig(task_type="CAUSAL_LM", exclude_modules="transformer.h.2.self_attention.query_key_value")
        model = get_peft_model(model, config)
        expected = [
            f"transformer.h.{i}.self_attention.query_key_value"
            for i in range(len(model.base_model.transformer.h))
            if i != 2
        ]
        assert model.targeted_module_names == expected


class TestModelAndLayerStatus:
    """Check the methods `get_layer_status` and `get_model_status`."""

    torch_device = infer_device()

    @pytest.fixture
    def small_base_model_cls(self):
        class SmallModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin0 = nn.Linear(10, 10)
                self.lin1 = nn.Linear(10, 10)

        return SmallModel

    @pytest.fixture
    def small_base_emb_model_cls(self):
        class SmallEmbModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin0 = nn.Linear(10, 10)
                self.emb = nn.Embedding(10, 10)

        return SmallEmbModel

    @pytest.fixture
    def small_model(self, small_base_model_cls):
        config = LoraConfig(target_modules="lin0")
        return get_peft_model(small_base_model_cls(), config)

    @pytest.fixture
    def large_model(self):
        class LargeModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin0 = nn.Linear(10, 10)
                self.conv0 = nn.Conv2d(3, 10, 3)
                self.emb0 = nn.Embedding(10, 10)
                self.lin1 = nn.Linear(10, 10)
                self.conv1 = nn.Conv2d(3, 10, 3)
                self.emb1 = nn.Embedding(10, 10)

        config0 = LoraConfig(target_modules=["lin0", "conv1", "emb0"])
        config1 = LoraConfig(target_modules=["lin0", "lin1"], r=16)
        model = get_peft_model(LargeModel(), config0)
        model.add_adapter("other", config1)
        return model

    ################
    # layer status #
    ################

    def test_layer_names_small(self, small_model):
        layer_status = small_model.get_layer_status()
        expected = ["model.lin0"]
        assert [status.name for status in layer_status] == expected

    def test_layer_names_large(self, large_model):
        layer_status = large_model.get_layer_status()
        result = sorted([status.name for status in layer_status])
        expected = ["model.conv1", "model.emb0", "model.lin0", "model.lin1"]
        assert result == expected

    def test_module_type_small(self, small_model):
        layer_status = small_model.get_layer_status()
        assert [status.module_type for status in layer_status] == ["lora.Linear"]

    def test_module_type_large(self, large_model):
        layer_status = large_model.get_layer_status()
        result = sorted([status.module_type for status in layer_status])
        expected = ["lora.Conv2d", "lora.Embedding", "lora.Linear", "lora.Linear"]
        assert result == expected

    def test_enabled_small(self, small_model):
        layer_status = small_model.get_layer_status()
        assert [status.enabled for status in layer_status] == [True]

    def test_enabled_large(self, large_model):
        layer_status = large_model.get_layer_status()
        result = [status.enabled for status in layer_status]
        expected = [True, True, True, True]
        assert result == expected

    def test_enabled_irregular(self, large_model):
        # this is an invalid state, but we should still test it
        # disable a single layer
        for module in large_model.modules():
            if isinstance(module, BaseTunerLayer):
                module.enable_adapters(False)
                break

        layer_status = large_model.get_layer_status()
        result = [status.enabled for status in layer_status]
        expected = [False, True, True, True]
        assert result == expected

    def test_active_adapters_small(self, small_model):
        layer_status = small_model.get_layer_status()
        assert [status.active_adapters for status in layer_status] == [["default"]]

    def test_active_adapters_large(self, large_model):
        layer_status = large_model.get_layer_status()
        result = [status.active_adapters for status in layer_status]
        # note: as currently implemented, the active adapter can be an adapter that does not exist on this specific
        # layer, for instance, layer 3 (i.e. index 2) only has the "other" adapter but "default" is still shown as the
        # active adapter
        expected = [["default"], ["default"], ["default"], ["default"]]
        assert result == expected

        # switch to "other"
        large_model.set_adapter("other")
        layer_status = large_model.get_layer_status()
        result = [status.active_adapters for status in layer_status]
        expected = [["other"], ["other"], ["other"], ["other"]]

    def test_merge_adapters_small(self, small_model):
        layer_status = small_model.get_layer_status()
        assert [status.merged_adapters for status in layer_status] == [[]]
        assert [status.available_adapters for status in layer_status] == [["default"]]

        # now merge "default"
        small_model.merge_adapter(["default"])
        layer_status = small_model.get_layer_status()
        assert [status.merged_adapters for status in layer_status] == [["default"]]
        assert [status.available_adapters for status in layer_status] == [["default"]]

    def test_merge_adapters_large(self, large_model):
        layer_status = large_model.get_layer_status()
        result = [status.merged_adapters for status in layer_status]
        assert result == [[], [], [], []]

        # now merge "default"
        large_model.merge_adapter(["default"])
        layer_status = large_model.get_layer_status()
        result = [status.merged_adapters for status in layer_status]
        # default is on layer 0, 1, and 3
        assert result == [["default"], ["default"], [], ["default"]]

        # now merge "other"
        large_model.unmerge_adapter()
        large_model.merge_adapter(["other"])
        layer_status = large_model.get_layer_status()
        result = [status.merged_adapters for status in layer_status]
        # other is on layer 0 and 2
        assert result == [["other"], [], ["other"], []]

        # now merge both
        large_model.merge_adapter(["default", "other"])
        layer_status = large_model.get_layer_status()
        result = [status.merged_adapters for status in layer_status]
        # default is on layer 0, 1, and 3, other is on layer 0 and 2
        assert result == [["other", "default"], ["default"], ["other"], ["default"]]

    def test_requires_grad_small(self, small_model):
        layer_status = small_model.get_layer_status()
        assert [status.requires_grad for status in layer_status] == [{"default": True}]

    def test_requires_grad_large(self, large_model):
        layer_status = large_model.get_layer_status()
        result = [status.requires_grad for status in layer_status]
        # default is on layer 0, 1, and 3, other is on layer 0 and 2
        expected = [{"default": True, "other": False}, {"default": True}, {"other": False}, {"default": True}]
        assert result == expected

        # now activate "other"
        large_model.set_adapter("other")
        layer_status = large_model.get_layer_status()
        result = [status.requires_grad for status in layer_status]
        expected = [{"default": False, "other": True}, {"default": False}, {"other": True}, {"default": False}]
        assert result == expected

        # change requires grad, is now inconsistent with active/inactive adapter
        large_model.set_requires_grad("default", requires_grad=True)
        large_model.set_requires_grad("other", requires_grad=False)
        layer_status = large_model.get_layer_status()
        result = [status.requires_grad for status in layer_status]
        expected = [{"default": True, "other": False}, {"default": True}, {"other": False}, {"default": True}]
        assert result == expected

    def test_requires_grad_irregular(self, large_model):
        # inject an embedding layer with requires_grad=False
        # this is an invalid state, but we should still test it
        lora_embedding_A = nn.Parameter(torch.zeros(10, 10))
        lora_embedding_B = nn.Parameter(torch.zeros(10, 10))
        lora_embedding_A.requires_grad = False
        lora_embedding_B.requires_grad = False
        large_model.base_model.model.lin0.lora_embedding_A["default"] = lora_embedding_A
        large_model.base_model.model.lin0.lora_embedding_B["default"] = lora_embedding_B

        layer_status = large_model.get_layer_status()
        result = [status.requires_grad for status in layer_status]
        expected = [{"default": "irregular", "other": False}, {"default": True}, {"other": False}, {"default": True}]
        assert result == expected

    def test_available_adapters_small(self, small_model):
        layer_status = small_model.get_layer_status()
        result = [status.available_adapters for status in layer_status]
        expected = [["default"]]
        assert result == expected

    def test_available_adapters_large(self, large_model):
        layer_status = large_model.get_layer_status()
        result = [status.available_adapters for status in layer_status]
        expected = [["default", "other"], ["default"], ["other"], ["default"]]
        assert result == expected

    @pytest.mark.parametrize(
        ("config_cls", "kwargs"),
        [
            (FrodConfig, {"progressbar": False}),
            (PveraConfig, {}),
            (RandLoraConfig, {}),
            (TinyLoraConfig, {"r": 2, "u": 16}),
            (UniLoraConfig, {}),
            (VBLoRAConfig, {"vector_length": 2}),
            (VeraConfig, {}),
        ],
    )
    @pytest.mark.parametrize(("first_layer", "second_layer"), [("lin0", "lin1"), ("lin1", "lin0")])
    def test_available_adapters_with_shared_weights(
        self, small_base_model_cls, config_cls, kwargs, first_layer, second_layer
    ):
        # Adapters can target disjoint layers. Normally, this is not an issue. However, when there are shared
        # parameters, there was a bug that dicts associated with this shared parameters, which can contain keys for all
        # adapters, were taken as reference. This would result in adapters being shown as available on a layer even if
        # they weren't.
        model = get_peft_model(small_base_model_cls(), config_cls(target_modules=[first_layer], **kwargs))
        model.add_adapter("other", config_cls(target_modules=[second_layer], **kwargs))

        # this would show both default and other being available on all layers
        available_adapters = {status.name: status.available_adapters for status in model.get_layer_status()}
        assert available_adapters == {f"model.{first_layer}": ["default"], f"model.{second_layer}": ["other"]}

        # The layer that loses its only local adapter must also switch to the surviving adapter.
        model.delete_adapter("default")
        assert model.active_adapters == ["other"]
        # before the fix, this would result in 'irregular' active adapters
        assert model.get_model_status().active_adapters == ["other"]

    def test_devices_all_cpu_small(self, small_model):
        layer_status = small_model.get_layer_status()
        result = [status.devices for status in layer_status]
        expected = [{"default": ["cpu"]}]
        assert result == expected

    def test_devices_all_cpu_large(self, large_model):
        layer_status = large_model.get_layer_status()
        result = [status.devices for status in layer_status]
        expected = [
            {"default": ["cpu"], "other": ["cpu"]},
            {"default": ["cpu"]},
            {"other": ["cpu"]},
            {"default": ["cpu"]},
        ]
        assert result == expected

    def test_with_modules_to_save(self, small_base_model_cls):
        # check that modules_to_save are correctly reported in layer status
        model = small_base_model_cls()
        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        model = get_peft_model(model, config)
        layer_status = model.get_layer_status()

        assert len(layer_status) == 2
        status = layer_status[1]  # for modules_to_save

        assert status.name == "model.lin1"
        assert status.module_type == "ModulesToSaveWrapper"
        assert status.enabled is True
        assert status.active_adapters == ["default"]
        assert status.merged_adapters == []
        assert status.available_adapters == ["default"]
        assert status.requires_grad == {"default": True}
        assert status.devices == {"default": ["cpu"]}

    def test_with_trainable_tokens(self, small_base_emb_model_cls):
        # check that trainable_token_indices are correctly reported in layer status
        model = small_base_emb_model_cls()
        config = LoraConfig(target_modules=["lin0"], trainable_token_indices={"emb": [0, 1, 2]})
        model = get_peft_model(model, config)
        layer_status = model.get_layer_status()

        assert len(layer_status) == 2
        status = layer_status[1]  # for trainable tokens

        assert status.name == "model.emb.token_adapter"
        assert status.module_type == "TrainableTokensLayer"
        assert status.enabled is True
        assert status.active_adapters == ["default"]
        assert status.merged_adapters == []
        assert status.available_adapters == ["default"]
        assert status.requires_grad == {"default": True}
        assert status.devices == {"default": ["cpu"]}

    @require_non_cpu
    def test_devices_all_gpu_large(self, large_model):
        large_model.to(self.torch_device)
        layer_status = large_model.get_layer_status()
        result = [status.devices for status in layer_status]
        expected = [
            {"default": [self.torch_device], "other": [self.torch_device]},
            {"default": [self.torch_device]},
            {"other": [self.torch_device]},
            {"default": [self.torch_device]},
        ]
        assert result == expected

    @require_non_cpu
    def test_devices_cpu_and_gpu_large(self, large_model):
        # move the embedding layer to GPU
        large_model.model.lin0.lora_A["default"] = large_model.model.lin0.lora_A["default"].to(self.torch_device)
        layer_status = large_model.get_layer_status()
        result = [status.devices for status in layer_status]
        expected = [
            {"default": ["cpu", self.torch_device], "other": ["cpu"]},
            {"default": ["cpu"]},
            {"other": ["cpu"]},
            {"default": ["cpu"]},
        ]
        assert result == expected

    def test_target_parameters(self, large_model):
        # don't check each attribute, just the relevant ones
        # first remove the normal LoRA layers
        large_model = large_model.merge_and_unload()
        config = LoraConfig(target_parameters=["lin0.weight", "lin1.weight"])
        large_model = get_peft_model(large_model, config)
        layer_status = large_model.get_layer_status()
        assert [status.name for status in layer_status] == ["model.lin0", "model.lin1"]
        assert [status.module_type for status in layer_status] == ["lora.ParamWrapper"] * 2

    def test_target_parameters_and_target_modules(self, large_model):
        # don't check each attribute, just the relevant ones
        # first remove the normal LoRA layers
        large_model = large_model.merge_and_unload()
        config = LoraConfig(target_parameters=["lin0.weight"], target_modules=["lin1"])
        large_model = get_peft_model(large_model, config)
        layer_status = large_model.get_layer_status()
        assert [status.name for status in layer_status] == ["model.lin0", "model.lin1"]
        assert [status.module_type for status in layer_status] == ["lora.ParamWrapper", "lora.Linear"]

    def test_quantization_backend_small(self, small_model):
        # non-quantized model should have quantization_backend=None
        layer_status = small_model.get_layer_status()
        assert [status.quantization_backend for status in layer_status] == [None]

    def test_quantization_backend_large(self, large_model):
        layer_status = large_model.get_layer_status()
        result = [status.quantization_backend for status in layer_status]
        expected = [None, None, None, None]
        assert result == expected

    def test_quantization_backend_bnb(self, small_base_model_cls):
        # Manually inject an inconsistent quantization_backend instead of loading a model with bnb so that the test can run
        # without bnb
        model = small_base_model_cls()
        config = LoraConfig(target_modules=["lin0", "lin1"])
        model = get_peft_model(model, config)

        for module in model.modules():
            if isinstance(module, BaseTunerLayer):
                module.quantization_backend = Bnb8bitBackend()

        layer_status = model.get_layer_status()
        result = [status.quantization_backend for status in layer_status]
        assert result == ["bnb 8bit", "bnb 8bit"]

    def test_quantization_backend_irregular(self, small_base_model_cls):
        # Manually inject an inconsistent quantization_backend to simulate irregular state. This is an invalid state, but we
        # should still test it.
        model = small_base_model_cls()
        config = LoraConfig(target_modules=["lin0", "lin1"])
        model = get_peft_model(model, config)

        # set quantization_backend on only one layer
        for module in model.modules():
            if isinstance(module, BaseTunerLayer):
                module.quantization_backend = Bnb8bitBackend()
                break

        layer_status = model.get_layer_status()
        result = [status.quantization_backend for status in layer_status]
        assert result == ["bnb 8bit", None]

    ################
    # model status #
    ################

    def test_base_model_type_small(self, small_model):
        model_status = small_model.get_model_status()
        assert model_status.base_model_type == "SmallModel"

    def test_base_model_type_large(self, large_model):
        model_status = large_model.get_model_status()
        assert model_status.base_model_type == "LargeModel"

    def test_base_model_type_transformers_automodel(self):
        # ensure that this also works with transformers AutoModels
        model_id = "google/flan-t5-small"
        with hub_online_once(model_id):
            model = AutoModel.from_pretrained(model_id)
        model = get_peft_model(model, LoraConfig())
        model_status = model.get_model_status()
        assert model_status.base_model_type == "T5Model"

    def test_adapter_model_type_small(self, small_model):
        model_status = small_model.get_model_status()
        assert model_status.adapter_model_type == "LoraModel"

    def test_adapter_model_type_large(self, large_model):
        model_status = large_model.get_model_status()
        assert model_status.adapter_model_type == "LoraModel"

    def test_peft_types_small(self, small_model):
        model_status = small_model.get_model_status()
        assert model_status.peft_types == {"default": "LORA"}

    def test_peft_types_large(self, large_model):
        model_status = large_model.get_model_status()
        assert model_status.peft_types == {"default": "LORA", "other": "LORA"}

    def test_nb_params_small(self, small_model):
        model_status = small_model.get_model_status()
        assert model_status.trainable_params == 160
        assert model_status.total_params == 380

    def test_nb_params_large(self, large_model):
        model_status = large_model.get_model_status()
        assert model_status.trainable_params == 616
        assert model_status.total_params == 2236

    def test_num_adapter_layers_small(self, small_model):
        model_status = small_model.get_model_status()
        assert model_status.num_adapter_layers == 1

    def test_num_adapter_layers_large(self, large_model):
        model_status = large_model.get_model_status()
        assert model_status.num_adapter_layers == 4

    def test_model_enabled_small(self, small_model):
        model_status = small_model.get_model_status()
        assert model_status.enabled is True

    def test_model_enabled_large(self, large_model):
        model_status = large_model.get_model_status()
        assert model_status.enabled is True

    def test_model_disabled_small(self, small_model):
        small_model.disable_adapter_layers()
        model_status = small_model.get_model_status()
        assert model_status.enabled is False

    def test_model_disabled_large(self, large_model):
        large_model.disable_adapter_layers()
        model_status = large_model.get_model_status()
        assert model_status.enabled is False

    def test_model_enabled_irregular(self, large_model):
        # this is an invalid state, but we should still test it
        # disable a single layer
        for module in large_model.modules():
            if isinstance(module, BaseTunerLayer):
                module.enable_adapters(False)
                break

        model_status = large_model.get_model_status()
        assert model_status.enabled == "irregular"

    def test_model_enabled_irregular_with_modules_to_save(self, small_base_model_cls):
        # check that modules_to_save are correctly reported in layer status
        model = small_base_model_cls()
        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        model = get_peft_model(model, config)

        # disable only lin0
        model.lin0.enable_adapters(False)

        model_status = model.get_model_status()
        # since lin1 is still enabled, the overall model status is "irregular"
        assert model_status.enabled == "irregular"

    def test_model_enabled_irregular_with_trainable_tokens(self, small_base_emb_model_cls):
        # check that trainable_token_indices are correctly reported in layer status
        model = small_base_emb_model_cls()
        config = LoraConfig(target_modules=["lin0"], trainable_token_indices={"emb": [0, 1, 2]})
        model = get_peft_model(model, config)

        # disable only lin0
        model.lin0.enable_adapters(False)

        model_status = model.get_model_status()
        # since emb is still enabled, the overall model status is "irregular"
        assert model_status.enabled == "irregular"

    def test_model_active_adapters_small(self, small_model):
        model_status = small_model.get_model_status()
        assert model_status.active_adapters == ["default"]

    def test_model_active_adapters_large(self, large_model):
        model_status = large_model.get_model_status()
        assert model_status.active_adapters == ["default"]

        large_model.set_adapter("other")
        model_status = large_model.get_model_status()
        assert model_status.active_adapters == ["other"]

    def test_model_active_adapters_irregular(self, large_model):
        # this is an invalid state, but we should still test it
        # disable a single layer
        for module in large_model.modules():
            if isinstance(module, BaseTunerLayer):
                # switch a single layer's active adapter from default to other
                if module.active_adapters == ["default"]:
                    module._active_adapter = "other"
                    assert module.active_adapters == ["other"]
                    break

        model_status = large_model.get_model_status()
        assert model_status.active_adapters == "irregular"

    def test_model_active_adapters_with_modules_to_save_irregular(self, small_base_model_cls):
        # check that modules_to_save are correctly reported in layer status
        model = small_base_model_cls()
        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        model = get_peft_model(model, config)
        model.add_adapter("other", config)

        # switch modules_to_save to "other"
        model.lin1.set_adapter("other")

        model_status = model.get_model_status()
        # since lin0 is still on "default", the overall model status is "irregular"
        assert model_status.active_adapters == "irregular"

    def test_model_active_adapters_with_trainable_tokens_irregular(self, small_base_emb_model_cls):
        # check that trainable_token_indices are correctly reported in layer status
        model = small_base_emb_model_cls()
        config = LoraConfig(target_modules=["lin0"], trainable_token_indices={"emb": [0, 1, 2]})
        model = get_peft_model(model, config)
        model.add_adapter("other", config)

        # switch trainable tokens to "other"
        model.emb.set_adapter("other")

        model_status = model.get_model_status()
        # since lin0 is still on "default", the overall model status is "irregular"
        assert model_status.active_adapters == "irregular"

    def test_model_merged_adapters_small(self, small_model):
        model_status = small_model.get_model_status()
        assert model_status.merged_adapters == []

        small_model.merge_adapter()
        model_status = small_model.get_model_status()
        assert model_status.merged_adapters == ["default"]

        small_model.unmerge_adapter()
        model_status = small_model.get_model_status()
        assert model_status.merged_adapters == []

    def test_model_merged_adapters_large(self, large_model):
        model_status = large_model.get_model_status()
        assert model_status.merged_adapters == []

        large_model.merge_adapter(["default"])
        model_status = large_model.get_model_status()
        assert model_status.merged_adapters == ["default"]

        large_model.unmerge_adapter()
        large_model.merge_adapter(["other"])
        model_status = large_model.get_model_status()
        assert model_status.merged_adapters == ["other"]

        large_model.unmerge_adapter()
        large_model.merge_adapter(["default", "other"])
        model_status = large_model.get_model_status()
        assert model_status.merged_adapters == ["default", "other"]

    def test_model_merged_adapters_irregular(self, large_model):
        # this is an invalid state, but we should still test it
        # by merging only lin0 of "default", we end up in a irregular state, because not all "default" layers are merged
        large_model.base_model.lin0.merge(["default"])

        model_status = large_model.get_model_status()
        assert model_status.merged_adapters == "irregular"

    def test_model_merged_adapters_with_modules_to_save(self, small_base_model_cls):
        # see #4303: ModulesToSaveWrapper cannot be merged, so merging all tuner layers must not report "irregular"
        model = small_base_model_cls()
        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        model = get_peft_model(model, config)

        assert model.get_model_status().merged_adapters == []

        model.merge_adapter()
        assert model.get_model_status().merged_adapters == ["default"]

        model.unmerge_adapter()
        assert model.get_model_status().merged_adapters == []

    def test_model_merged_adapters_with_modules_to_save_multiple_adapters(self, small_base_model_cls):
        # see #4303: multi-adapter merge/unmerge with modules_to_save stays consistent
        model = small_base_model_cls()
        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        model = get_peft_model(model, config)
        model.add_adapter("other", config)

        model.merge_adapter(["default"])
        assert model.get_model_status().merged_adapters == ["default"]

        model.merge_adapter(["other"])
        assert model.get_model_status().merged_adapters == ["default", "other"]

        model.unmerge_adapter()
        assert model.get_model_status().merged_adapters == []

    def test_model_merged_adapters_irregular_with_modules_to_save(self):
        # see #4303: genuine partial merges across BaseTunerLayers must still report "irregular" with modules_to_save
        class ThreeLayerModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin0 = nn.Linear(10, 10)
                self.lin1 = nn.Linear(10, 10)
                self.head = nn.Linear(10, 2)

        config = LoraConfig(target_modules=["lin0", "lin1"], modules_to_save=["head"])
        model = get_peft_model(ThreeLayerModel(), config)

        model.base_model.model.lin0.merge(["default"])
        assert model.get_model_status().merged_adapters == "irregular"

    def test_model_merged_adapters_with_trainable_tokens(self, small_base_emb_model_cls):
        # TrainableTokensLayer is a BaseTunerLayer and participates in merging normally
        model = small_base_emb_model_cls()
        config = LoraConfig(target_modules=["lin0"], trainable_token_indices={"emb": [0, 1, 2]})
        model = get_peft_model(model, config)

        model.merge_adapter()
        assert model.get_model_status().merged_adapters == ["default"]

        model.unmerge_adapter()
        assert model.get_model_status().merged_adapters == []

    def test_model_requires_grad_model_small(self, small_model):
        model_status = small_model.get_model_status()
        assert model_status.requires_grad == {"default": True}

    def test_model_requires_grad_model_large(self, large_model):
        model_status = large_model.get_model_status()
        assert model_status.requires_grad == {"default": True, "other": False}

        large_model.set_adapter("other")
        model_status = large_model.get_model_status()
        assert model_status.requires_grad == {"default": False, "other": True}

        # change requires grad, is now inconsistent with active/inactive adapter
        large_model.set_requires_grad("default", requires_grad=True)
        large_model.set_requires_grad("other", requires_grad=False)
        model_status = large_model.get_model_status()
        assert model_status.requires_grad == {"default": True, "other": False}

    def test_model_requires_grad_model_irregular(self, large_model):
        # inject an embedding layer with requires_grad=False
        # this is an invalid state, but we should still test it
        lora_embedding_A = nn.Parameter(torch.zeros(10, 10))
        lora_embedding_B = nn.Parameter(torch.zeros(10, 10))
        lora_embedding_A.requires_grad = False
        lora_embedding_B.requires_grad = False
        large_model.base_model.model.lin0.lora_embedding_A["default"] = lora_embedding_A
        large_model.base_model.model.lin0.lora_embedding_B["default"] = lora_embedding_B

        model_status = large_model.get_model_status()
        assert model_status.requires_grad == {"default": "irregular", "other": False}

    def test_model_requires_irregular_with_modules_to_save(self, small_base_model_cls):
        # check that modules_to_save are correctly reported in layer status
        model = small_base_model_cls()
        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        model = get_peft_model(model, config)

        # set modules_to_save to requires_grad=False
        model.lin1.modules_to_save.default.weight.requires_grad = False

        model_status = model.get_model_status()
        # since lin1 is still requires_grad=True, the overall model status is "irregular"
        assert model_status.requires_grad == {"default": "irregular"}

    def test_model_requires_irregular_with_trainable_tokens(self, small_base_emb_model_cls):
        # check that trainable_token_indices are correctly reported in layer status
        model = small_base_emb_model_cls()
        config = LoraConfig(target_modules=["lin0"], trainable_token_indices={"emb": [0, 1, 2]})
        model = get_peft_model(model, config)

        # set trainable tokens to requires_grad=False
        model.emb.token_adapter.trainable_tokens_delta.default.requires_grad = False

        model_status = model.get_model_status()
        # since emb is still requires_grad=True, the overall model status is "irregular"
        assert model_status.requires_grad == {"default": "irregular"}

    def test_model_available_adapters_small(self, small_model):
        model_status = small_model.get_model_status()
        assert model_status.available_adapters == ["default"]

    def test_model_available_adapters_large(self, large_model):
        model_status = large_model.get_model_status()
        assert model_status.available_adapters == ["default", "other"]

    def test_model_devices_all_cpu_small(self, small_model):
        model_status = small_model.get_model_status()
        assert model_status.devices == {"default": ["cpu"]}

    def test_model_devices_all_cpu_large(self, large_model):
        model_status = large_model.get_model_status()
        assert model_status.devices == {"default": ["cpu"], "other": ["cpu"]}

    @require_non_cpu
    def test_model_devices_all_gpu_large(self, large_model):
        large_model.to(self.torch_device)
        model_status = large_model.get_model_status()
        assert model_status.devices == {"default": [self.torch_device], "other": [self.torch_device]}

    @require_non_cpu
    def test_model_devices_cpu_and_gpu_large(self, large_model):
        # move the embedding layer to GPU
        large_model.model.lin0.lora_A["default"] = large_model.model.lin0.lora_A["default"].to(self.torch_device)
        model_status = large_model.get_model_status()
        assert model_status.devices == {"default": ["cpu", self.torch_device], "other": ["cpu"]}

    def test_model_target_parameters(self, large_model):
        # don't check each attribute, just the relevant ones
        # first remove the normal LoRA layers
        large_model = large_model.merge_and_unload()
        config = LoraConfig(target_parameters=["lin0.weight", "lin1.weight"])
        large_model = get_peft_model(large_model, config)
        model_status = large_model.get_model_status()
        model_status = large_model.get_model_status()
        assert model_status.adapter_model_type == "LoraModel"
        assert model_status.peft_types == {"default": "LORA"}
        assert model_status.num_adapter_layers == 2
        assert model_status.trainable_params == 2 * (8 * 10 + 10 * 8)

    def test_model_target_parameters_and_target_modules(self, large_model):
        # don't check each attribute, just the relevant ones
        # first remove the normal LoRA layers
        large_model = large_model.merge_and_unload()
        config = LoraConfig(target_parameters=["lin0.weight"], target_modules=["lin1"])
        large_model = get_peft_model(large_model, config)
        model_status = large_model.get_model_status()
        assert model_status.adapter_model_type == "LoraModel"
        assert model_status.peft_types == {"default": "LORA"}
        assert model_status.num_adapter_layers == 2
        assert model_status.trainable_params == 2 * (8 * 10 + 10 * 8)

    def test_model_status_with_modules_to_save(self, small_base_model_cls):
        # check that modules_to_save are correctly reported in layer status
        model = small_base_model_cls()
        num_base_params = sum(p.numel() for p in small_base_model_cls().parameters())
        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        model = get_peft_model(model, config)
        model_status = model.get_model_status()

        assert model_status.base_model_type == "SmallModel"
        assert model_status.adapter_model_type == "LoraModel"
        assert model_status.peft_types == {"default": "LORA"}
        # 2 x 80 for LoRA, 100 for modules_to_save.weight, 10 for modules_to_save.bias
        assert model_status.trainable_params == 2 * 80 + 100 + 10
        assert model_status.total_params == 2 * 80 + 100 + 10 + num_base_params
        assert model_status.num_adapter_layers == 2  # lin0 + lin1
        assert model_status.enabled is True
        assert model_status.active_adapters == ["default"]
        assert model_status.merged_adapters == []
        assert model_status.requires_grad == {"default": True}
        assert model_status.available_adapters == ["default"]
        assert model_status.devices == {"default": ["cpu"]}  # all on CPU

    def test_model_status_with_trainable_tokens(self, small_base_emb_model_cls):
        # check that trainable_token_indices are correctly reported in layer status
        model = small_base_emb_model_cls()
        num_base_params = sum(p.numel() for p in small_base_emb_model_cls().parameters())
        config = LoraConfig(target_modules=["lin0"], trainable_token_indices={"emb": [0, 1, 2]})
        model = get_peft_model(model, config)
        model_status = model.get_model_status()

        assert model_status.base_model_type == "SmallEmbModel"
        assert model_status.adapter_model_type == "LoraModel"
        assert model_status.peft_types == {"default": "LORA"}
        # 2 x 80 for LoRA, 3 x 10 for trainable tokens
        assert model_status.trainable_params == 2 * 80 + 3 * 10
        assert model_status.total_params == 2 * 80 + 3 * 10 + num_base_params
        assert model_status.num_adapter_layers == 2
        assert model_status.enabled is True
        assert model_status.active_adapters == ["default"]
        assert model_status.merged_adapters == []
        assert model_status.requires_grad == {"default": True}
        assert model_status.available_adapters == ["default"]
        assert model_status.devices == {"default": ["cpu"]}  # all on CPU

    def test_loha_model(self):
        # ensure that this also works with non-LoRA, it's not necessary to test all tuners
        class SmallModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin0 = nn.Linear(10, 10)
                self.lin1 = nn.Linear(10, 10)

        base_model = SmallModel()
        config = LoHaConfig(target_modules=["lin0", "lin1"], init_weights=False)
        model = get_peft_model(base_model, config)

        model_status = model.get_model_status()
        layer_status = model.get_layer_status()

        assert model_status.base_model_type == "SmallModel"
        assert model_status.adapter_model_type == "LoHaModel"
        assert model_status.peft_types == {"default": "LOHA"}
        assert model_status.trainable_params == 640
        assert model_status.total_params == 860
        assert model_status.num_adapter_layers == 2
        assert model_status.enabled is True
        assert model_status.active_adapters == ["default"]
        assert model_status.merged_adapters == []
        assert model_status.requires_grad == {"default": True}
        assert model_status.available_adapters == ["default"]
        assert model_status.devices == {"default": ["cpu"]}

        layer_status0 = layer_status[0]
        assert len(layer_status) == 2
        assert layer_status0.name == "model.lin0"
        assert layer_status0.module_type == "loha.Linear"
        assert layer_status0.enabled is True
        assert layer_status0.active_adapters == ["default"]
        assert layer_status0.merged_adapters == []
        assert layer_status0.requires_grad == {"default": True}
        assert layer_status0.available_adapters == ["default"]
        assert layer_status0.devices == {"default": ["cpu"]}

    @require_non_cpu
    def test_vera_model(self):
        # let's also test VeRA because it uses BufferDict
        class SmallModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin0 = nn.Linear(10, 10)
                self.lin1 = nn.Linear(10, 10)

        base_model = SmallModel()
        config = VeraConfig(target_modules=["lin0", "lin1"], init_weights=False)
        model = get_peft_model(base_model, config)

        # move the buffer dict to GPU
        model.lin0.vera_A["default"] = model.lin0.vera_A["default"].to(self.torch_device)

        model_status = model.get_model_status()
        layer_status = model.get_layer_status()

        assert model_status.base_model_type == "SmallModel"
        assert model_status.adapter_model_type == "VeraModel"
        assert model_status.peft_types == {"default": "VERA"}
        assert model_status.trainable_params == 532
        assert model_status.total_params == 752
        assert model_status.num_adapter_layers == 2
        assert model_status.enabled is True
        assert model_status.active_adapters == ["default"]
        assert model_status.merged_adapters == []
        assert model_status.requires_grad == {"default": True}
        assert model_status.available_adapters == ["default"]
        assert model_status.devices == {"default": ["cpu", self.torch_device]}

        layer_status0 = layer_status[0]
        assert len(layer_status) == 2
        assert layer_status0.name == "model.lin0"
        assert layer_status0.module_type == "vera.Linear"
        assert layer_status0.enabled is True
        assert layer_status0.active_adapters == ["default"]
        assert layer_status0.merged_adapters == []
        assert layer_status0.requires_grad == {"default": True}
        assert layer_status0.available_adapters == ["default"]
        assert layer_status0.devices == {"default": ["cpu", self.torch_device]}

    def test_model_quantization_backend_small(self, small_model):
        model_status = small_model.get_model_status()
        assert model_status.quantization_backend is None

    def test_model_quantization_backend_large(self, large_model):
        model_status = large_model.get_model_status()
        assert model_status.quantization_backend is None

    def test_model_quantization_backend_bnb(self, small_base_model_cls):
        # Manually inject an inconsistent quantization_backend instead of loading a model with bnb so that the test can run
        # without bnb
        model = small_base_model_cls()
        config = LoraConfig(target_modules=["lin0", "lin1"])
        model = get_peft_model(model, config)

        for module in model.modules():
            if isinstance(module, BaseTunerLayer):
                module.quantization_backend = Bnb8bitBackend()

        model_status = model.get_model_status()
        assert model_status.quantization_backend == "bnb 8bit"

    def test_model_quantization_backend_irregular(self, small_base_model_cls):
        # Manually inject an inconsistent quantization_backend to simulate irregular state. This is an invalid state, but we
        # should still test it.
        model = small_base_model_cls()
        config = LoraConfig(target_modules=["lin0", "lin1"])
        model = get_peft_model(model, config)

        # set quantization_backend on only one layer
        for module in model.modules():
            if isinstance(module, BaseTunerLayer):
                module.quantization_backend = Bnb8bitBackend()
                break

        model_status = model.get_model_status()
        assert model_status.quantization_backend == "irregular"

    ###################
    # non-PEFT models #
    ###################

    def test_transformers_model(self):
        model_id = "peft-internal-testing/gpt2-lora-random"
        # note that loading through AutoModelForCausalLM.from_pretrained does not enable training mode, hence
        # requires_grad=False
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id)
        model_status = get_model_status(model)
        layer_status = get_layer_status(model)

        assert model_status.base_model_type == "GPT2LMHeadModel"
        assert model_status.adapter_model_type == "None"
        assert model_status.peft_types == {}
        assert model_status.trainable_params == 0
        assert model_status.total_params == 124734720
        assert model_status.num_adapter_layers == 12
        assert model_status.enabled is True
        assert model_status.active_adapters == ["default"]
        assert model_status.merged_adapters == []
        assert model_status.requires_grad == {"default": False}
        assert model_status.available_adapters == ["default"]
        assert model_status.devices == {"default": ["cpu"]}

        layer_status0 = layer_status[0]
        assert len(layer_status) == 12
        assert layer_status0.name == "transformer.h.0.attn.c_attn"
        assert layer_status0.module_type == "lora.Linear"
        assert layer_status0.enabled is True
        assert layer_status0.active_adapters == ["default"]
        assert layer_status0.merged_adapters == []
        assert layer_status0.requires_grad == {"default": False}
        assert layer_status0.available_adapters == ["default"]
        assert layer_status0.devices == {"default": ["cpu"]}

    def test_model_with_injected_layers(self, large_model):
        model = large_model.base_model.model
        model_status = get_model_status(model)
        layer_status = get_layer_status(model)

        assert model_status.base_model_type == "other"
        assert model_status.adapter_model_type == "None"
        assert model_status.peft_types == {}
        assert model_status.trainable_params == 616
        assert model_status.total_params == 2236
        assert model_status.num_adapter_layers == 4
        assert model_status.enabled is True
        assert model_status.active_adapters == ["default"]
        assert model_status.merged_adapters == []
        assert model_status.requires_grad == {"default": True, "other": False}
        assert model_status.available_adapters == ["default", "other"]
        assert model_status.devices == {"default": ["cpu"], "other": ["cpu"]}

        layer_status1 = layer_status[1]
        assert len(layer_status) == 4
        assert layer_status1.name == "emb0"
        assert layer_status1.module_type == "lora.Embedding"
        assert layer_status1.enabled is True
        assert layer_status1.active_adapters == ["default"]
        assert layer_status1.merged_adapters == []
        assert layer_status1.requires_grad == {"default": True}
        assert layer_status1.available_adapters == ["default"]
        assert layer_status1.devices == {"default": ["cpu"]}

    ###############
    # error cases #
    ###############

    def test_vanilla_model_raises(self):
        model = nn.Linear(10, 10)
        # note: full error message is longer
        with pytest.raises(ValueError, match="No adapter layers found in the model"):
            get_layer_status(model)

        with pytest.raises(ValueError, match="No adapter layers found in the model"):
            get_model_status(model)

    def test_transformer_model_without_adapter_raises(self):
        model_id = "gpt2"
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id)
        # note: full error message is longer
        with pytest.raises(ValueError, match="No adapter layers found in the model"):
            get_layer_status(model)

        with pytest.raises(ValueError, match="No adapter layers found in the model"):
            get_model_status(model)

    def test_prefix_tuning(self):
        model_id = "peft-internal-testing/tiny-random-BartForConditionalGeneration"
        with hub_online_once(model_id):
            model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
        config = PromptTuningConfig(task_type="SEQ_2_SEQ_LM", num_virtual_tokens=10)
        model = get_peft_model(model, config)

        # note: full error message is longer
        with pytest.raises(TypeError, match=re.escape("get_layer_status() got an invalid PeftModel instance")):
            model.get_layer_status()

        with pytest.raises(TypeError, match=re.escape("get_model_status() got an invalid PeftModel instance")):
            model.get_model_status()

    def test_adaption_prompt(self):
        model_id = "peft-internal-testing/tiny-random-LlamaForCausalLM"
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id)
        config = AdaptionPromptConfig(adapter_layers=1, adapter_len=4)
        model = get_peft_model(model, config)

        # note: full error message is longer
        with pytest.raises(TypeError, match=re.escape("get_layer_status() got an invalid PeftModel instance")):
            model.get_layer_status()

        with pytest.raises(TypeError, match=re.escape("get_model_status() got an invalid PeftModel instance")):
            model.get_model_status()

    def test_mixed_model_raises(self):
        class SimpleNet(nn.Module):
            def __init__(self, bias=True):
                super().__init__()
                # note: out_features must be > rank or else OFT will be an identity transform
                self.lin0 = nn.Linear(10, 20, bias=bias)
                self.relu = nn.ReLU()
                self.lin1 = nn.Linear(20, 16, bias=bias)

            def forward(self, X):
                X = X.float()
                X = self.lin0(X)
                X = self.relu(X)
                X = self.lin1(X)
                return X

        base_model = SimpleNet()
        config0 = LoraConfig(target_modules=["lin0"], init_lora_weights=False)
        config1 = LoHaConfig(target_modules=["lin0", "lin1"], init_weights=False)
        model = get_peft_model(base_model, config0, adapter_name="adapter0", mixed="mixed")
        model.add_adapter("adapter1", config1)

        # note: full error message is longer
        with pytest.raises(TypeError, match="get_layer_status is not supported for PeftMixedModel"):
            model.get_layer_status()

        with pytest.raises(TypeError, match="get_model_status is not supported for PeftMixedModel"):
            model.get_model_status()


class TestHealthcheck:
    """
    Test for PEFT model healthcheck.

    Note: These tests don't cover all possible edge cases, as most of the functionality is provided by get_model_status
    and get_layer status, which are already extensively covered in TestModelAndLayerStatus.
    """

    PROMPT_MODEL_ID = "peft-internal-testing/tiny-random-LlamaForCausalLM"
    PROMPT_HEALTHCHECK_CASES = [
        (PromptTuningConfig, {"num_virtual_tokens": 4}, "PROMPT_TUNING"),
        (PrefixTuningConfig, {"num_virtual_tokens": 4}, "PREFIX_TUNING"),
        (PromptEncoderConfig, {"num_virtual_tokens": 4}, "P_TUNING"),
        (MultitaskPromptTuningConfig, {"num_virtual_tokens": 4}, "MULTITASK_PROMPT_TUNING"),
        (AdaptionPromptConfig, {"adapter_layers": 1, "adapter_len": 2}, "ADAPTION_PROMPT"),
    ]

    def get_model(self):
        class SmallModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin0 = nn.Linear(10, 10)
                self.lin1 = nn.Linear(10, 10)

        return SmallModel()

    def get_peft_model(self):
        # small rank or else number of trainable parameters exceeds pre-configured threshold for warning
        config = LoraConfig(target_modules=["lin0", "lin1"], r=4)
        return get_peft_model(self.get_model(), config)

    def get_tiny_llama_model(self):
        with hub_online_once(self.PROMPT_MODEL_ID):
            return AutoModelForCausalLM.from_pretrained(self.PROMPT_MODEL_ID)

    def test_healthcheck_returns_json_serializable_report(self):
        model = self.get_peft_model()

        healthcheck = model.healthcheck()
        json.dumps(healthcheck)  # does not raise

    def test_healthcheck_values(self):
        model = self.get_peft_model()
        healthcheck = model.healthcheck()

        assert healthcheck["is_ready"] is True
        assert healthcheck["summary"]["model_id"] == "other"
        assert healthcheck["summary"]["num_adapter_layers"] == 2
        assert healthcheck["summary"]["adapter_layer_types"] == {"default": {"lora.Linear": 2}}
        assert healthcheck["environment"]["peft_version"]  # exists and not empty
        assert healthcheck["environment"]["torch_version"]  # exists and not empty
        assert healthcheck["adapter_configurations"]["default"]["target_modules"] == ["lin0", "lin1"]
        assert healthcheck["model_runtime"]["parameter_devices"] == ["cpu"]
        assert healthcheck["findings"] == []

    def test_format_healthcheck(self):
        healthcheck = self.get_peft_model().healthcheck()

        output = format_healthcheck(healthcheck)

        assert "PEFT healthcheck" in output
        assert "Environment:" in output
        assert "findings" not in output.lower()

    def test_format_healthcheck_sep_indent_and_multiple_adapters(self):
        model = self.get_peft_model()
        model.add_adapter("other", LoraConfig(target_modules=["lin0"], r=4))
        model.merge_adapter()  # adds a finding
        healthcheck = model.healthcheck()

        # unusual values, so that they cannot match the defaults by accident
        output = format_healthcheck(healthcheck, sep=" <~SEP~> ", indent="..>")

        assert "Model:\n..>ID: other <~SEP~> type: SmallModel <~SEP~> adapters: default (LORA), other (LORA)" in output
        # every adapter in the layer types section starts on its own line
        assert "Layer types:\n..>default:\n..>..>lora.Linear=2\n..>other:\n..>..>lora.Linear=1\n" in output
        assert "Findings:\n..>WARNING: Adapter(s) 'default' is/are merged" in output

    def test_print_healthcheck(self):
        model = self.get_peft_model()

        sink = Mock()
        model.print_healthcheck(sink=sink)
        output = sink.call_args_list[0].args[0]

        assert "PEFT healthcheck" in output
        assert "Environment:" in output
        assert "findings" not in output.lower()

    def test_print_healthcheck_with_findings(self):
        model = self.get_peft_model()

        # Add irruglarities:
        # enable all requires_grad
        model.requires_grad_(True)
        # add partially active adapter
        model.add_adapter("other", LoraConfig(target_modules=["lin0", "lin1"]))
        adapter_layers = [module for module in model.modules() if isinstance(module, BaseTunerLayer)]
        adapter_layers[0].set_adapter("other")
        # merge an adapter, which is not advisable for training
        model.merge_adapter(["default"])

        sink = Mock()
        model.print_healthcheck(sink=sink)
        output = sink.call_args_list[0].args[0]

        assert "adapters: default (LORA), other (LORA)" in output
        assert "active: irregular" in output
        assert "merged: default" in output
        assert "WARNING: 65.71% of model parameters are trainable" in output
        assert "ERROR: Active adapters differ across adapter layers" in output
        assert "WARNING: Adapter(s) 'default' is/are merged; unmerge them before training." in output
        assert "ERROR: Adapter parameters do not consistently have requires_grad set across adapter layers" in output

    def test_merged_adapters_are_flagged(self):
        model = self.get_peft_model()
        model.merge_adapter()

        model.print_healthcheck()  # does not raise
        healthcheck = model.healthcheck()

        assert healthcheck["is_ready"] is True
        expected_findings = {"MERGED_ADAPTERS"}
        assert {finding["code"] for finding in healthcheck["findings"]} == expected_findings

    def test_merged_adapters_with_modules_to_save_not_irregular(self):
        # see #4303: merging a model with modules_to_save should only emit MERGED_ADAPTERS warning, not an error
        model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2))
        model = get_peft_model(model, LoraConfig(target_modules=["0"], modules_to_save=["2"]))
        model.merge_adapter()

        healthcheck = model.healthcheck(max_trainable_params_percent=100)

        assert healthcheck["is_ready"] is True
        assert healthcheck["adapter_state"]["merged_adapters"] == ["default"]
        assert {finding["code"] for finding in healthcheck["findings"]} == {"MERGED_ADAPTERS"}

    def test_irregular_merged_adapters_are_flagged(self):
        model = self.get_peft_model()
        adapter_layers = [module for module in model.modules() if isinstance(module, BaseTunerLayer)]
        adapter_layers[0].merge()

        model.print_healthcheck()  # does not raise
        healthcheck = model.healthcheck()

        assert healthcheck["is_ready"] is False
        expected_findings = {"IRREGULAR_MERGED_ADAPTERS"}
        assert {finding["code"] for finding in healthcheck["findings"]} == expected_findings

    def test_irregular_active_adapters_are_flagged(self):
        model = self.get_peft_model()
        model.add_adapter("other", LoraConfig(target_modules=["lin0", "lin1"]))
        adapter_layers = [module for module in model.modules() if isinstance(module, BaseTunerLayer)]
        adapter_layers[0].set_adapter("other")

        model.print_healthcheck()  # does not raise
        healthcheck = model.healthcheck()

        assert healthcheck["is_ready"] is False
        expected_findings = {"IRREGULAR_ACTIVE_ADAPTERS", "IRREGULAR_REQUIRES_GRAD"}
        assert {finding["code"] for finding in healthcheck["findings"]} == expected_findings

    def test_irregular_enabled_adapters_are_flagged(self):
        model = self.get_peft_model()
        adapter_layers = [module for module in model.modules() if isinstance(module, BaseTunerLayer)]
        adapter_layers[0].enable_adapters(False)

        model.print_healthcheck()  # does not raise
        healthcheck = model.healthcheck()

        assert healthcheck["is_ready"] is False
        expected_findings = {"IRREGULAR_ADAPTER_ENABLED_STATE", "IRREGULAR_REQUIRES_GRAD"}
        assert {finding["code"] for finding in healthcheck["findings"]} == expected_findings

    def test_all_adapters_disabled_is_flagged(self):
        model = self.get_peft_model()

        with model.disable_adapter():
            model.print_healthcheck()  # does not raise
            healthcheck = model.healthcheck()

            assert healthcheck["is_ready"] is False
            expected_findings = {"TOO_FEW_TRAINABLE_PARAMETERS", "ADAPTERS_DISABLED", "ACTIVE_ADAPTERS_NOT_TRAINABLE"}
            assert {finding["code"] for finding in healthcheck["findings"]} == expected_findings

    def test_zero_trainable_parameters_are_flagged(self):
        model = self.get_peft_model()
        model.set_requires_grad("default", requires_grad=False)

        model.print_healthcheck()  # does not raise
        healthcheck = model.healthcheck()

        assert healthcheck["is_ready"] is False
        expected_findings = {"TOO_FEW_TRAINABLE_PARAMETERS", "ACTIVE_ADAPTERS_NOT_TRAINABLE"}
        assert {finding["code"] for finding in healthcheck["findings"]} == expected_findings

    def test_high_trainable_parameter_fraction_is_flagged(self):
        model = self.get_peft_model()
        for parameter in model.parameters():
            parameter.requires_grad = True

        model.print_healthcheck()  # does not raise
        healthcheck = model.healthcheck()

        assert healthcheck["is_ready"] is True
        expected_findings = {"HIGH_TRAINABLE_PARAMETER_FRACTION"}
        assert {finding["code"] for finding in healthcheck["findings"]} == expected_findings

    def test_healthcheck_target_parameters(self):
        # for good measure: check with target_parameters
        model = self.get_model()
        config = LoraConfig(target_modules=["lin0"], target_parameters=["lin1.weight"])
        model = get_peft_model(model, config)
        model.add_adapter("other", LoraConfig(target_modules=[], target_parameters=["lin1.weight"]))

        model.print_healthcheck()  # does not raise
        healthcheck = model.healthcheck()

        adapter = healthcheck["adapter_configurations"]["default"]
        assert adapter["target_modules"] == ["lin0"]
        assert adapter["target_parameters"] == ["lin1.weight"]
        assert healthcheck["summary"]["adapter_layer_types"] == {
            "default": {"lora.Linear": 1, "lora.ParamWrapper": 1},
            "other": {"lora.ParamWrapper": 1},
        }
        assert healthcheck["summary"]["num_adapter_layers"] == 2

    def test_healthcheck_not_lora(self):
        model = self.get_model()
        config = LoHaConfig(target_modules=["lin0", "lin1"])
        model = get_peft_model(model, config)

        model.print_healthcheck()  # does not raise
        healthcheck = model.healthcheck()

        assert healthcheck["summary"]["adapter_model_type"] == "LoHaModel"
        assert healthcheck["summary"]["peft_types"] == {"default": "LOHA"}

    def test_healthcheck_transformers_peft_model(self):
        # check with a real Transformers model
        model_id = "peft-internal-testing/opt-125m"
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id)
            model = get_peft_model(model, LoraConfig(modules_to_save=["embed_tokens"]))

            model.print_healthcheck()  # does not raise
            healthcheck = model.healthcheck()

            assert healthcheck["is_ready"] is True
            assert healthcheck["summary"]["model_id"] == model_id
            assert healthcheck["summary"]["num_adapter_layers"] == 24 + 1  # 24 linear, 1 embedding
            assert healthcheck["summary"]["adapter_layer_types"] == {
                "default": {"lora.Linear": 24, "ModulesToSaveWrapper": 1}
            }
            assert healthcheck["environment"]["peft_version"]
            assert healthcheck["environment"]["torch_version"]
            assert healthcheck["adapter_configurations"]["default"]["target_modules"] == ["q_proj", "v_proj"]
            assert healthcheck["adapter_configurations"]["default"]["modules_to_save"] == ["embed_tokens"]
            assert healthcheck["model_runtime"]["parameter_devices"] == ["cpu"]
            assert healthcheck["findings"] == []
            # expected number of trainable parameters:
            # - LoRA: 24 layers, hidden size 768, rank 8, x2 for LoRA A and B
            # - embeddings: fully trainable, hidden size 768, vocab size 50272
            assert healthcheck["summary"]["trainable_params"] == 24 * 768 * 8 * 2 + 768 * 50272

    def test_healthcheck_transformers_model_injected_directly(self):
        # check with a model using the PEFT integration of Transformers directly; probably not very useful, as the check
        # is intended for training, but it doesn't hurt to ensure it works
        model_id = "peft-internal-testing/opt-125m"
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id)
            target_str = r".*\.k_proj"
            target_params = ["q_proj.weight"]
            model.add_adapter(
                LoraConfig(
                    target_modules=target_str, target_parameters=target_params, modules_to_save=["embed_tokens"]
                )
            )

            healthcheck = run_healthcheck(model)

            assert healthcheck["is_ready"] is True
            assert healthcheck["summary"]["model_id"] == model_id
            assert healthcheck["summary"]["num_adapter_layers"] == 24 + 1  # 12 linear, 12 params, 1 embedding
            assert healthcheck["summary"]["adapter_layer_types"] == {
                "default": {
                    "lora.Linear": 12,
                    "lora.ParamWrapper": 12,
                    "ModulesToSaveWrapper": 1,
                }
            }
            assert healthcheck["environment"]["peft_version"]
            assert healthcheck["environment"]["torch_version"]
            assert healthcheck["adapter_configurations"]["default"]["target_modules"] == target_str
            assert healthcheck["adapter_configurations"]["default"]["target_parameters"] == target_params
            assert healthcheck["adapter_configurations"]["default"]["modules_to_save"] == ["embed_tokens"]
            assert healthcheck["model_runtime"]["parameter_devices"] == ["cpu"]
            assert healthcheck["findings"] == []

    @pytest.mark.parametrize("config_cls, config_kwargs, peft_type", PROMPT_HEALTHCHECK_CASES)
    def test_healthcheck_prompt_learning(self, config_cls, config_kwargs, peft_type):
        base_model = self.get_tiny_llama_model()
        base_params = sum(parameter.numel() for parameter in base_model.parameters())
        config = config_cls(task_type="CAUSAL_LM", **config_kwargs)
        model = get_peft_model(base_model, config)

        healthcheck = model.healthcheck()
        json.dumps(healthcheck)  # does not raise

        assert set(healthcheck) == {
            "is_ready",
            "environment",
            "summary",
            "adapter_configurations",
            "model_runtime",
            "adapter_state",
            "findings",
        }
        assert healthcheck["is_ready"] is True
        assert healthcheck["summary"]["model_id"] == self.PROMPT_MODEL_ID
        assert healthcheck["summary"]["base_model_type"] == "LlamaForCausalLM"
        assert healthcheck["summary"]["peft_types"] == {"default": peft_type}
        if peft_type == "ADAPTION_PROMPT":
            assert healthcheck["summary"]["adapter_model_type"] == "AdaptionPromptModel"
        else:
            assert "adapter_model_type" not in healthcheck["summary"]
        assert healthcheck["summary"]["trainable_params"] > 0
        assert healthcheck["summary"]["trainable_params"] == healthcheck["summary"]["total_params"] - base_params
        assert healthcheck["summary"]["total_params"] > base_params
        assert "num_adapter_layers" not in healthcheck["summary"]
        assert "adapter_layer_types" not in healthcheck["summary"]
        assert healthcheck["adapter_state"] == {
            "active_adapters": ["default"],
            "available_adapters": ["default"],
        }
        assert healthcheck["adapter_configurations"]["default"]["task_type"] == "CAUSAL_LM"
        assert healthcheck["model_runtime"]["parameter_devices"] == ["cpu"]
        assert healthcheck["findings"] == []

    @pytest.mark.parametrize("config_cls, config_kwargs, peft_type", PROMPT_HEALTHCHECK_CASES)
    def test_print_healthcheck_prompt_learning(self, config_cls, config_kwargs, peft_type):
        config = config_cls(task_type="CAUSAL_LM", **config_kwargs)
        model = get_peft_model(self.get_tiny_llama_model(), config)
        trainable_params, total_params = model.get_nb_trainable_parameters()

        sink = Mock()
        model.print_healthcheck(sink=sink)
        sink.assert_called_once()
        output = sink.call_args.args[0]

        assert "PEFT healthcheck" in output
        assert f"default ({peft_type})" in output
        assert f"trainable: {trainable_params:,}" in output
        assert f"total: {total_params:,}" in output
        assert "adapter layers:" not in output
        assert "Layer types:" not in output

    @pytest.mark.parametrize("config_cls, config_kwargs, peft_type", PROMPT_HEALTHCHECK_CASES)
    def test_healthcheck_prompt_learning_with_findings(self, config_cls, config_kwargs, peft_type):
        base_model = self.get_tiny_llama_model()
        config = config_cls(task_type="CAUSAL_LM", **config_kwargs)
        model = get_peft_model(base_model, config)
        model.requires_grad_(False)
        healthcheck = model.healthcheck()

        assert healthcheck["summary"]["trainable_params"] == 0
        assert healthcheck["is_ready"] is False
        assert {finding["code"] for finding in healthcheck["findings"]} == {"TOO_FEW_TRAINABLE_PARAMETERS"}

    # randomly initialized classifier head, since the checkpoint is a causal LM
    _TASK_HEAD_MODEL_ID = "peft-internal-testing/tiny-random-OPTForCausalLM"

    def _get_model_with_new_task_head(self):
        with hub_online_once(self._TASK_HEAD_MODEL_ID):
            return AutoModelForSequenceClassification.from_pretrained(self._TASK_HEAD_MODEL_ID, num_labels=3)

    @staticmethod
    def finding_codes(model):
        return {finding["code"] for finding in model.healthcheck()["findings"]}

    def test_new_task_head_without_task_type_is_flagged(self):
        model = get_peft_model(self._get_model_with_new_task_head(), LoraConfig(target_modules=["q_proj"], r=2))

        model.print_healthcheck()  # does not raise
        healthcheck = model.healthcheck()

        assert healthcheck["is_ready"] is True  # warning only
        assert [finding["code"] for finding in healthcheck["findings"]] == ["TASK_HEAD_NOT_SAVED"]
        assert healthcheck["findings"][0]["severity"] == "warning"
        assert "'score'" in healthcheck["findings"][0]["message"]

    def test_new_task_head_targeted_by_adapter_is_flagged(self):
        # only the LoRA weights of the head are saved, not the random base weight
        config = LoraConfig(target_modules=["q_proj", "score"], r=2)
        model = get_peft_model(self._get_model_with_new_task_head(), config)

        assert self.finding_codes(model) == {"TASK_HEAD_NOT_SAVED"}

    def test_new_task_head_with_task_type_is_not_flagged(self):
        config = LoraConfig(target_modules=["q_proj"], r=2, task_type="SEQ_CLS")
        model = get_peft_model(self._get_model_with_new_task_head(), config)

        assert self.finding_codes(model) == set()

    def test_new_task_head_in_modules_to_save_is_not_flagged(self):
        config = LoraConfig(target_modules=["q_proj"], r=2, modules_to_save=["score"])
        model = get_peft_model(self._get_model_with_new_task_head(), config)

        assert self.finding_codes(model) == set()

    def test_pretrained_task_head_is_not_flagged(self):
        # a classifier checkpoint lists the classification class in `architectures`
        model_id = "peft-internal-testing/tiny-random-BertForSequenceClassification"
        with hub_online_once(model_id):
            base = AutoModelForSequenceClassification.from_pretrained(model_id)
        assert base.config.architectures == ["BertForSequenceClassification"]
        model = get_peft_model(base, LoraConfig(target_modules=["query"], r=2))

        assert self.finding_codes(model) == set()

    def test_task_head_without_architectures_is_not_flagged(self):
        config = GPT2Config(
            n_layer=1, n_embd=16, n_head=2, vocab_size=50, n_positions=16, pad_token_id=0, num_labels=3
        )
        base = GPT2ForSequenceClassification(config)  # created from a config, there is no checkpoint
        assert not base.config.architectures
        model = get_peft_model(base, LoraConfig(target_modules=["c_attn"], fan_in_fan_out=True, r=2))

        assert self.finding_codes(model) == set()


# Tests for BaseTuner
class MockModelConfig:
    config = {"mock_key": "mock_value"}

    def to_dict(self):
        return self.config


@dataclasses.dataclass
class MockModelDataclassConfig:
    mock_key: str


class ModelWithConfig(nn.Module):
    def __init__(self):
        self.config = MockModelConfig()


class ModelWithDictConfig(nn.Module):
    def __init__(self):
        self.config = MockModelConfig.config


class ModelWithDataclassConfig(nn.Module):
    def __init__(self):
        self.config = MockModelDataclassConfig(**MockModelConfig().to_dict())


class ModelWithNoConfig(nn.Module):
    pass


class TestBaseTunerGetModelConfig:
    def test_get_model_config_use_to_dict(self):
        config = BaseTuner.get_model_config(ModelWithConfig())
        assert config == MockModelConfig.config

    def test_get_model_config_as_dict(self):
        config = BaseTuner.get_model_config(ModelWithDictConfig())
        assert config == MockModelConfig.config

    def test_get_model_config_with_no_config(self):
        config = BaseTuner.get_model_config(ModelWithNoConfig())
        assert config == DUMMY_MODEL_CONFIG

    def test_get_model_config_with_dataclass(self):
        config = BaseTuner.get_model_config(ModelWithDataclassConfig())
        assert config == MockModelConfig.config


class TestBaseTunerWarnForTiedEmbeddings:
    model_id = "peft-internal-testing/tiny-random-LlamaForCausalLM"
    warn_end_merge = (
        "# Now use the original model but in untied format\n"
        "model = AutoModelForCausalLM.from_pretrained(untied_model_dir)\n```\n"
    )

    def _get_peft_model(self, tie_word_embeddings, target_module):
        with hub_online_once(self.model_id):
            base_model = AutoModelForCausalLM.from_pretrained(self.model_id, tie_word_embeddings=tie_word_embeddings)
        model = get_peft_model(
            base_model,
            LoraConfig(target_modules=[target_module]),
        )
        return model

    def _is_warn_triggered(self, warning_list, endswith):
        return any(str(warning.message).endswith(endswith) for warning in warning_list)

    def test_warn_for_tied_embeddings_merge(self, recwarn):
        model = self._get_peft_model(tie_word_embeddings=True, target_module="lm_head")
        model.merge_and_unload()
        assert self._is_warn_triggered(recwarn.list, self.warn_end_merge)

    def test_no_warn_for_untied_embeddings_merge(self, recwarn):
        model_not_tied = self._get_peft_model(tie_word_embeddings=False, target_module="lm_head")
        model_not_tied.merge_and_unload()
        assert not self._is_warn_triggered(recwarn.list, self.warn_end_merge)

    def test_no_warn_for_no_target_module_merge(self, recwarn):
        model_no_target_module = self._get_peft_model(tie_word_embeddings=True, target_module="q_proj")
        model_no_target_module.merge_and_unload()
        assert not self._is_warn_triggered(recwarn.list, self.warn_end_merge)


class TestFindMinimalTargetModules:
    @pytest.mark.parametrize(
        "target_modules, other_module_names, expected",
        [
            (["bar"], [], {"bar"}),
            (["foo"], ["bar"], {"foo"}),
            (["1.foo", "2.foo"], ["3.foo", "4.foo"], {"1.foo", "2.foo"}),
            # Could also return "bar.baz" but we want the shorter one
            (["bar.baz"], ["foo.bar"], {"baz"}),
            (["1.foo", "2.foo", "bar.baz"], ["3.foo", "bar.bla"], {"1.foo", "2.foo", "baz"}),
            # Case with longer suffix chains and nested suffixes
            (["a.b.c", "d.e.f", "g.h.i"], ["j.k.l", "m.n.o"], {"c", "f", "i"}),
            (["a.b.c", "d.e.f", "g.h.i"], ["a.b.x", "d.x.f", "x.h.i"], {"c", "e.f", "g.h.i"}),
            # Case with multiple items that can be covered by a single suffix
            (["foo.bar.baz", "qux.bar.baz"], ["baz.bar.foo"], {"baz"}),
            # Realistic examples
            # Only match k_proj
            (
                ["model.decoder.layers.{i}.self_attn.k_proj" for i in range(12)],
                (
                    ["model.decoder.layers.{i}.self_attn" for i in range(12)]
                    + ["model.decoder.layers.{i}.self_attn.v_proj" for i in range(12)]
                    + ["model.decoder.layers.{i}.self_attn.q_proj" for i in range(12)]
                ),
                {"k_proj"},
            ),
            # Match all k_proj except the one in layer 5 => no common suffix
            (
                ["model.decoder.layers.{i}.self_attn.k_proj" for i in range(12) if i != 5],
                (
                    ["model.decoder.layers.5.self_attn.k_proj"]
                    + ["model.decoder.layers.{i}.self_attn" for i in range(12)]
                    + ["model.decoder.layers.{i}.self_attn.v_proj" for i in range(12)]
                    + ["model.decoder.layers.{i}.self_attn.q_proj" for i in range(12)]
                ),
                {"{i}.self_attn.k_proj" for i in range(12) if i != 5},
            ),
        ],
    )
    def test_find_minimal_target_modules(self, target_modules, other_module_names, expected):
        # check all possible combinations of list and set
        result = find_minimal_target_modules(target_modules, other_module_names)
        assert result == expected

        result = find_minimal_target_modules(set(target_modules), other_module_names)
        assert result == expected

        result = find_minimal_target_modules(target_modules, set(other_module_names))
        assert result == expected

        result = find_minimal_target_modules(set(target_modules), set(other_module_names))
        assert result == expected

    def test_find_minimal_target_modules_empty_raises(self):
        with pytest.raises(ValueError, match="target_modules should be a list or set of strings"):
            find_minimal_target_modules([], ["foo"])

        with pytest.raises(ValueError, match="target_modules should be a list or set of strings"):
            find_minimal_target_modules(set(), ["foo"])

    def test_find_minimal_target_modules_contains_empty_string_raises(self):
        target_modules = ["", "foo", "bar.baz"]
        other_module_names = ["bar"]
        with pytest.raises(ValueError, match="target_modules should not contain an empty string"):
            find_minimal_target_modules(target_modules, other_module_names)

    def test_find_minimal_target_modules_string_raises(self):
        target_modules = "foo"
        other_module_names = ["bar"]
        with pytest.raises(ValueError, match="target_modules should be a list or set of strings"):
            find_minimal_target_modules(target_modules, other_module_names)

    @pytest.mark.parametrize(
        "target_modules, other_module_names",
        [
            (["foo"], ["foo"]),
            (["foo.bar"], ["foo.bar"]),
            (["foo.bar", "spam", "eggs"], ["foo.bar"]),
            (["foo.bar", "spam"], ["foo.bar", "eggs"]),
            (["foo.bar"], ["foo.bar", "spam", "eggs"]),
        ],
    )
    def test_find_minimal_target_modules_not_disjoint_raises(self, target_modules, other_module_names):
        msg = (
            "target_modules and other_module_names contain common elements, this should not happen, please "
            "open a GitHub issue at https://github.com/huggingface/peft/issues with the code to reproduce this issue"
        )
        with pytest.raises(ValueError, match=msg):
            find_minimal_target_modules(target_modules, other_module_names)

    def test_get_peft_model_applies_find_target_modules(self):
        # Check that when calling get_peft_model, the target_module optimization is indeed applied if the length of
        # target_modules is big enough. The resulting model itself should be unaffected.
        torch.manual_seed(0)
        model_id = "peft-internal-testing/opt-125m"  # must be big enough for optimization to trigger
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id)

        # base case: specify target_modules in a minimal fashion
        config = LoraConfig(init_lora_weights=False, target_modules=["q_proj", "v_proj"])
        model = get_peft_model(model, config)

        # this list contains all targeted modules listed separately
        big_target_modules = [name for name, module in model.named_modules() if isinstance(module, LoraLayer)]
        # sanity check
        assert len(big_target_modules) > MIN_TARGET_MODULES_FOR_OPTIMIZATION

        # make a "checksum" of the model for comparison
        model_check_sum_before = sum(p.sum() for p in model.parameters())

        # strip prefix so that the names they can be used as new target_modules
        prefix_to_strip = "base_model.model.model."
        big_target_modules = [name[len(prefix_to_strip) :] for name in big_target_modules]

        del model

        torch.manual_seed(0)
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id)
        # pass the big target_modules to config
        config = LoraConfig(init_lora_weights=False, target_modules=big_target_modules)
        model = get_peft_model(model, config)

        # check that target modules have been condensed
        assert model.peft_config["default"].target_modules == {"q_proj", "v_proj"}

        # check that the resulting model is still the same
        model_check_after = sum(p.sum() for p in model.parameters())
        assert model_check_sum_before == model_check_after

    def test_suffix_is_substring_of_other_suffix(self):
        # This test is based on a real world bug found in diffusers. The issue was that we needed the suffix
        # 'time_emb_proj' in the minimal target modules. However, if there already was the suffix 'proj' in the
        # required_suffixes, 'time_emb_proj' would not be added because the test was `endswith(suffix)` and
        # 'time_emb_proj' ends with 'proj'. The correct logic is to test if `endswith("." + suffix")`. The module names
        # chosen here are only a subset of the hundreds of actual module names but this subset is sufficient to
        # replicate the bug.
        target_modules = [
            "down_blocks.1.attentions.0.transformer_blocks.0.ff.net.0.proj",
            "mid_block.attentions.0.transformer_blocks.0.ff.net.0.proj",
            "up_blocks.0.attentions.0.transformer_blocks.0.ff.net.0.proj",
            "mid_block.attentions.0.proj_out",
            "up_blocks.0.attentions.0.proj_out",
            "down_blocks.1.attentions.0.proj_out",
            "up_blocks.0.resnets.0.time_emb_proj",
            "down_blocks.0.resnets.0.time_emb_proj",
            "mid_block.resnets.0.time_emb_proj",
        ]
        other_module_names = [
            "conv_in",
            "time_proj",
            "time_embedding",
            "time_embedding.linear_1",
            "add_time_proj",
            "add_embedding",
            "add_embedding.linear_1",
            "add_embedding.linear_2",
            "down_blocks",
            "down_blocks.0",
            "down_blocks.0.resnets",
            "down_blocks.0.resnets.0",
            "up_blocks",
            "up_blocks.0",
            "up_blocks.0.attentions",
            "up_blocks.0.attentions.0",
            "up_blocks.0.attentions.0.norm",
            "up_blocks.0.attentions.0.transformer_blocks",
            "up_blocks.0.attentions.0.transformer_blocks.0",
            "up_blocks.0.attentions.0.transformer_blocks.0.norm1",
            "up_blocks.0.attentions.0.transformer_blocks.0.attn1",
        ]
        expected = {"time_emb_proj", "proj", "proj_out"}
        result = find_minimal_target_modules(target_modules, other_module_names)
        assert result == expected

    def test_get_peft_modules_module_name_is_suffix_of_another_module(self):
        # Solves the following bug:
        # https://github.com/huggingface/diffusers/pull/9622#issuecomment-2404789721

        # The cause for the bug is as follows: When we have, say, a module called "bar.0.query" that we want to target
        # and another module called "foo_bar.0.query" that we don't want to target, there was potential for an error.
        # This is not caused by _find_minimal_target_modules directly, but rather the bug was inside of
        # BaseTuner.inject_adapter and how the names_no_target were chosen. Those used to be chosen based on suffix. In
        # our example, however, "bar.0.query" is a suffix of "foo_bar.0.query", therefore "foo_bar.0.query" was *not*
        # added to names_no_target when it should have. As a consequence, during the optimization, it looks like "query"
        # is safe to use as target_modules because we don't see that it wrongly matches "foo_bar.0.query".

        # ensure that we have sufficiently many modules to trigger the optimization
        n_layers = MIN_TARGET_MODULES_FOR_OPTIMIZATION + 1

        class InnerModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.query = nn.Linear(10, 10)

        class OuterModule(nn.Module):
            def __init__(self):
                super().__init__()
                # note that "transformer_blocks" is a suffix of "single_transformer_blocks"
                self.transformer_blocks = nn.ModuleList([InnerModule() for _ in range(n_layers)])
                self.single_transformer_blocks = nn.ModuleList([InnerModule() for _ in range(n_layers)])

        # we want to match all "transformer_blocks" layers but not "single_transformer_blocks"
        target_modules = [f"transformer_blocks.{i}.query" for i in range(n_layers)]
        model = get_peft_model(OuterModule(), LoraConfig(target_modules=target_modules))

        # sanity check: we should have n_layers PEFT layers in model.transformer_blocks
        transformer_blocks = model.base_model.model.transformer_blocks
        assert sum(isinstance(module, BaseTunerLayer) for module in transformer_blocks.modules()) == n_layers

        # we should not have any PEFT layers in model.single_transformer_blocks
        single_transformer_blocks = model.base_model.model.single_transformer_blocks
        assert not any(isinstance(module, BaseTunerLayer) for module in single_transformer_blocks.modules())

        # target modules should *not* be simplified to "query" as that would match "single_transformers_blocks" too
        assert model.peft_config["default"].target_modules != {"query"}

    def test_find_minimal_target_modules_does_not_error_with_ia3(self, tmp_path):
        # See #2429
        # There is an issue with the compression of the target_modules attribute when using IA³. There, we additionally
        # have the feedforward_modules attribute, which must be subset of target_modules. When target_modules is shrunk,
        # the subset check will fail. This test ensures that this doesn't happen.
        n_layers = MIN_TARGET_MODULES_FOR_OPTIMIZATION + 1

        class InnerModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.query = nn.Linear(10, 10)

        class OuterModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList([InnerModule() for _ in range(n_layers)])

        target_modules = [f"blocks.{i}.query" for i in range(n_layers)]
        feedforward_modules = [f"blocks.{i}.query" for i in range(n_layers)]
        # the subset check happens here
        config = IA3Config(target_modules=target_modules, feedforward_modules=feedforward_modules)
        # the optimization step happens here, after the subset check, so at first we're fine, but we will run into an
        # issue after a save/load roundtrip
        model = get_peft_model(OuterModule(), config)
        model.save_pretrained(tmp_path)
        del model

        # does not raise
        PeftModel.from_pretrained(OuterModule(), tmp_path)


class TestRankAndAlphaPattern:
    @pytest.fixture
    def model(self):
        # we always target the foo layers, the *bar* layers are used as a control group to ensure that they are not
        # accidentally targeted
        class Inner(nn.Module):
            def __init__(self):
                super().__init__()
                self.foo = nn.Linear(1, 1)
                self.barfoo = nn.Linear(1, 1)

        class Middle(nn.Module):
            def __init__(self):
                super().__init__()
                self.foo = nn.Linear(1, 1)
                self.foobar = nn.Linear(1, 1)
                self.module = Inner()

        class Outer(nn.Module):
            def __init__(self):
                super().__init__()
                self.foo = nn.Linear(1, 1)
                self.bar = nn.Linear(1, 1)
                self.module = Middle()

        # resulting model for overview:
        # Outer(
        #   (foo): Linear(...)
        #   (bar): Linear(...)
        #   (module): Middle(
        #     (foo): Linear(...)
        #     (foobar): Linear(...)
        #     (module): Inner(
        #       (foo): Linear(...)
        #       (barfoo): Linear(...)
        #     )
        #   )
        # )

        return Outer()

    def test_no_rank_nor_alpha_pattern(self, model):
        # sanity check the default case, no rank or alpha pattern
        config = LoraConfig(target_modules="all-linear")
        model = get_peft_model(model, config).base_model.model
        # r is the default rank and alpha, thus scaling is 1.0
        assert model.foo.r["default"] == 8
        assert model.foo.scaling["default"] == 1.0
        assert model.bar.r["default"] == 8
        assert model.bar.scaling["default"] == 1.0
        assert model.module.foo.r["default"] == 8
        assert model.module.foo.scaling["default"] == 1.0
        assert model.module.foobar.r["default"] == 8
        assert model.module.foobar.scaling["default"] == 1.0
        assert model.module.module.foo.r["default"] == 8
        assert model.module.module.foo.scaling["default"] == 1.0
        assert model.module.module.barfoo.r["default"] == 8
        assert model.module.module.barfoo.scaling["default"] == 1.0

    def test_rank_and_alpha_pattern_no_matching_keys(self, model):
        # sanity check for non-matching keys, no rank or alpha pattern
        config = LoraConfig(target_modules="all-linear", rank_pattern={"bla": 4, "oof": 6}, alpha_pattern={"baz": 3})
        model = get_peft_model(model, config).base_model.model
        # r is the default rank and alpha, thus scaling is 1.0
        assert model.foo.r["default"] == 8
        assert model.foo.scaling["default"] == 1.0
        assert model.bar.r["default"] == 8
        assert model.bar.scaling["default"] == 1.0
        assert model.module.foo.r["default"] == 8
        assert model.module.foo.scaling["default"] == 1.0
        assert model.module.foobar.r["default"] == 8
        assert model.module.foobar.scaling["default"] == 1.0
        assert model.module.module.foo.r["default"] == 8
        assert model.module.module.foo.scaling["default"] == 1.0
        assert model.module.module.barfoo.r["default"] == 8
        assert model.module.module.barfoo.scaling["default"] == 1.0

    # below, we test all permutations for rank_pattern of targeting outer, middle, and inner foo layers:

    def test_rank_pattern_target_all(self, model):
        config = LoraConfig(target_modules="all-linear", rank_pattern={"foo": 16})
        model = get_peft_model(model, config).base_model.model
        assert model.foo.r["default"] == 16
        assert model.bar.r["default"] == 8
        assert model.module.foo.r["default"] == 16
        assert model.module.foobar.r["default"] == 8
        assert model.module.module.foo.r["default"] == 16
        assert model.module.module.barfoo.r["default"] == 8

    def test_rank_pattern_target_outer(self, model):
        config = LoraConfig(target_modules="all-linear", rank_pattern={"^foo": 16})
        model = get_peft_model(model, config).base_model.model
        assert model.foo.r["default"] == 16
        assert model.bar.r["default"] == 8
        assert model.module.foo.r["default"] == 8
        assert model.module.foobar.r["default"] == 8
        assert model.module.module.foo.r["default"] == 8
        assert model.module.module.barfoo.r["default"] == 8

    def test_rank_pattern_target_middle(self, model):
        config = LoraConfig(target_modules="all-linear", rank_pattern={"^module.foo": 16})
        model = get_peft_model(model, config).base_model.model
        assert model.foo.r["default"] == 8
        assert model.bar.r["default"] == 8
        assert model.module.foo.r["default"] == 16
        assert model.module.foobar.r["default"] == 8
        assert model.module.module.foo.r["default"] == 8
        assert model.module.module.barfoo.r["default"] == 8

    def test_rank_pattern_target_inner(self, model):
        config = LoraConfig(target_modules="all-linear", rank_pattern={"module.module.foo": 16})
        model = get_peft_model(model, config).base_model.model
        assert model.foo.r["default"] == 8
        assert model.bar.r["default"] == 8
        assert model.module.foo.r["default"] == 8
        assert model.module.foobar.r["default"] == 8
        assert model.module.module.foo.r["default"] == 16
        assert model.module.module.barfoo.r["default"] == 8

    def test_rank_pattern_target_inner_with_caret(self, model):
        # same as before, but using the caret in the regex should also work
        config = LoraConfig(target_modules="all-linear", rank_pattern={"^module.module.foo": 16})
        model = get_peft_model(model, config).base_model.model
        assert model.foo.r["default"] == 8
        assert model.bar.r["default"] == 8
        assert model.module.foo.r["default"] == 8
        assert model.module.foobar.r["default"] == 8
        assert model.module.module.foo.r["default"] == 16
        assert model.module.module.barfoo.r["default"] == 8

    def test_rank_pattern_target_middle_inner(self, model):
        config = LoraConfig(target_modules="all-linear", rank_pattern={"module.foo": 16})
        model = get_peft_model(model, config).base_model.model
        assert model.foo.r["default"] == 8
        assert model.bar.r["default"] == 8
        assert model.module.foo.r["default"] == 16
        assert model.module.foobar.r["default"] == 8
        assert model.module.module.foo.r["default"] == 16
        assert model.module.module.barfoo.r["default"] == 8

    def test_rank_pattern_target_middle_inner_different_ranks(self, model):
        # same layers targeted as in previous test, but with different ranks
        config = LoraConfig(target_modules="all-linear", rank_pattern={"^module.foo": 16, "^module.module.foo": 24})
        model = get_peft_model(model, config).base_model.model
        assert model.foo.r["default"] == 8
        assert model.bar.r["default"] == 8
        assert model.module.foo.r["default"] == 16
        assert model.module.foobar.r["default"] == 8
        assert model.module.module.foo.r["default"] == 24
        assert model.module.module.barfoo.r["default"] == 8

    def test_rank_pattern_target_outer_middle(self, model):
        config = LoraConfig(target_modules="all-linear", rank_pattern={"^foo": 16, "^module.foo": 24})
        model = get_peft_model(model, config).base_model.model
        assert model.foo.r["default"] == 16
        assert model.bar.r["default"] == 8
        assert model.module.foo.r["default"] == 24
        assert model.module.foobar.r["default"] == 8
        assert model.module.module.foo.r["default"] == 8
        assert model.module.module.barfoo.r["default"] == 8

    def test_rank_pattern_target_outer_inner(self, model):
        config = LoraConfig(target_modules="all-linear", rank_pattern={"^foo": 16, "module.module.foo": 24})
        model = get_peft_model(model, config).base_model.model
        assert model.foo.r["default"] == 16
        assert model.bar.r["default"] == 8
        assert model.module.foo.r["default"] == 8
        assert model.module.foobar.r["default"] == 8
        assert model.module.module.foo.r["default"] == 24
        assert model.module.module.barfoo.r["default"] == 8

    def test_rank_pattern_target_outer_inner_with_caret(self, model):
        # same as before, but using the caret in the regex should also work
        config = LoraConfig(target_modules="all-linear", rank_pattern={"^foo": 16, "^module.module.foo": 24})
        model = get_peft_model(model, config).base_model.model
        assert model.foo.r["default"] == 16
        assert model.bar.r["default"] == 8
        assert model.module.foo.r["default"] == 8
        assert model.module.foobar.r["default"] == 8
        assert model.module.module.foo.r["default"] == 24
        assert model.module.module.barfoo.r["default"] == 8

    def test_rank_pattern_target_outer_middle_inner_with_caret(self, model):
        # indicate each layer with a different rank and use the caret in the regex
        config = LoraConfig(
            target_modules="all-linear", rank_pattern={"^foo": 16, "^module.foo": 24, "^module.module.foo": 32}
        )
        model = get_peft_model(model, config).base_model.model
        assert model.foo.r["default"] == 16
        assert model.bar.r["default"] == 8
        assert model.module.foo.r["default"] == 24
        assert model.module.foobar.r["default"] == 8
        assert model.module.module.foo.r["default"] == 32
        assert model.module.module.barfoo.r["default"] == 8

    def test_rank_pattern_target_outer_middle_inner_with_caret_dict_order(self, model):
        # same as before, but change the order of the rank_pattern dict
        config = LoraConfig(
            target_modules="all-linear", rank_pattern={"^module.module.foo": 32, "^module.foo": 24, "^foo": 16}
        )
        model = get_peft_model(model, config).base_model.model
        assert model.foo.r["default"] == 16
        assert model.bar.r["default"] == 8
        assert model.module.foo.r["default"] == 24
        assert model.module.foobar.r["default"] == 8
        assert model.module.module.foo.r["default"] == 32
        assert model.module.module.barfoo.r["default"] == 8

    # below, we test all permutations for alpha_pattern of targeting outer, middle, and inner foo layers:
    # these tests are analogous to the rank_pattern tests above

    def test_alpha_pattern_target_all(self, model):
        config = LoraConfig(target_modules="all-linear", alpha_pattern={"foo": 4})
        model = get_peft_model(model, config).base_model.model
        assert model.foo.scaling["default"] == 0.5
        assert model.bar.scaling["default"] == 1.0
        assert model.module.foo.scaling["default"] == 0.5
        assert model.module.foobar.scaling["default"] == 1.0
        assert model.module.module.foo.scaling["default"] == 0.5
        assert model.module.module.barfoo.scaling["default"] == 1.0

    def test_alpha_pattern_target_outer(self, model):
        config = LoraConfig(target_modules="all-linear", alpha_pattern={"^foo": 4})
        model = get_peft_model(model, config).base_model.model
        assert model.foo.scaling["default"] == 0.5
        assert model.bar.scaling["default"] == 1.0
        assert model.module.foo.scaling["default"] == 1.0
        assert model.module.foobar.scaling["default"] == 1.0
        assert model.module.module.foo.scaling["default"] == 1.0
        assert model.module.module.barfoo.scaling["default"] == 1.0

    def test_alpha_pattern_target_middle(self, model):
        config = LoraConfig(target_modules="all-linear", alpha_pattern={"^module.foo": 4})
        model = get_peft_model(model, config).base_model.model
        assert model.foo.scaling["default"] == 1.0
        assert model.bar.scaling["default"] == 1.0
        assert model.module.foo.scaling["default"] == 0.5
        assert model.module.foobar.scaling["default"] == 1.0
        assert model.module.module.foo.scaling["default"] == 1.0
        assert model.module.module.barfoo.scaling["default"] == 1.0

    def test_alpha_pattern_target_inner(self, model):
        config = LoraConfig(target_modules="all-linear", alpha_pattern={"module.module.foo": 4})
        model = get_peft_model(model, config).base_model.model
        assert model.foo.scaling["default"] == 1.0
        assert model.bar.scaling["default"] == 1.0
        assert model.module.foo.scaling["default"] == 1.0
        assert model.module.foobar.scaling["default"] == 1.0
        assert model.module.module.foo.scaling["default"] == 0.5
        assert model.module.module.barfoo.scaling["default"] == 1.0

    def test_alpha_pattern_target_inner_with_caret(self, model):
        # same as before, but using the caret in the regex should also work
        config = LoraConfig(target_modules="all-linear", alpha_pattern={"^module.module.foo": 4})
        model = get_peft_model(model, config).base_model.model
        assert model.foo.scaling["default"] == 1.0
        assert model.bar.scaling["default"] == 1.0
        assert model.module.foo.scaling["default"] == 1.0
        assert model.module.foobar.scaling["default"] == 1.0
        assert model.module.module.foo.scaling["default"] == 0.5
        assert model.module.module.barfoo.scaling["default"] == 1.0

    def test_alpha_pattern_target_middle_inner(self, model):
        config = LoraConfig(target_modules="all-linear", alpha_pattern={"module.foo": 4})
        model = get_peft_model(model, config).base_model.model
        assert model.foo.scaling["default"] == 1.0
        assert model.bar.scaling["default"] == 1.0
        assert model.module.foo.scaling["default"] == 0.5
        assert model.module.foobar.scaling["default"] == 1.0
        assert model.module.module.foo.scaling["default"] == 0.5
        assert model.module.module.barfoo.scaling["default"] == 1.0

    def test_alpha_pattern_target_middle_inner_different_alphas(self, model):
        # same layers targeted as in previous test, but with different alphas
        config = LoraConfig(target_modules="all-linear", alpha_pattern={"^module.foo": 4, "^module.module.foo": 2})
        model = get_peft_model(model, config).base_model.model
        assert model.foo.scaling["default"] == 1.0
        assert model.bar.scaling["default"] == 1.0
        assert model.module.foo.scaling["default"] == 0.5
        assert model.module.foobar.scaling["default"] == 1.0
        assert model.module.module.foo.scaling["default"] == 0.25
        assert model.module.module.barfoo.scaling["default"] == 1.0

    def test_alpha_pattern_target_outer_middle(self, model):
        config = LoraConfig(target_modules="all-linear", alpha_pattern={"^foo": 4, "^module.foo": 2})
        model = get_peft_model(model, config).base_model.model
        assert model.foo.scaling["default"] == 0.5
        assert model.bar.scaling["default"] == 1.0
        assert model.module.foo.scaling["default"] == 0.25
        assert model.module.foobar.scaling["default"] == 1.0
        assert model.module.module.foo.scaling["default"] == 1.0
        assert model.module.module.barfoo.scaling["default"] == 1.0

    def test_alpha_pattern_target_outer_inner(self, model):
        config = LoraConfig(target_modules="all-linear", alpha_pattern={"^foo": 4, "module.module.foo": 2})
        model = get_peft_model(model, config).base_model.model
        assert model.foo.scaling["default"] == 0.5
        assert model.bar.scaling["default"] == 1.0
        assert model.module.foo.scaling["default"] == 1.0
        assert model.module.foobar.scaling["default"] == 1.0
        assert model.module.module.foo.scaling["default"] == 0.25
        assert model.module.module.barfoo.scaling["default"] == 1.0

    def test_alpha_pattern_target_outer_inner_with_caret(self, model):
        # same as before, but using the caret in the regex should also work
        config = LoraConfig(target_modules="all-linear", alpha_pattern={"^foo": 4, "^module.module.foo": 2})
        model = get_peft_model(model, config).base_model.model
        assert model.foo.scaling["default"] == 0.5
        assert model.bar.scaling["default"] == 1.0
        assert model.module.foo.scaling["default"] == 1.0
        assert model.module.foobar.scaling["default"] == 1.0
        assert model.module.module.foo.scaling["default"] == 0.25
        assert model.module.module.barfoo.scaling["default"] == 1.0

    def test_alpha_pattern_target_outer_middle_inner_with_caret(self, model):
        # indicate each layer with a different alpha and use the caret in the regex
        config = LoraConfig(
            target_modules="all-linear", alpha_pattern={"^foo": 4, "^module.foo": 2, "^module.module.foo": 1}
        )
        model = get_peft_model(model, config).base_model.model
        assert model.foo.scaling["default"] == 0.5
        assert model.bar.scaling["default"] == 1.0
        assert model.module.foo.scaling["default"] == 0.25
        assert model.module.foobar.scaling["default"] == 1.0
        assert model.module.module.foo.scaling["default"] == 0.125
        assert model.module.module.barfoo.scaling["default"] == 1.0

    def test_alpha_pattern_target_outer_middle_inner_with_caret_dict_order(self, model):
        # same as before, but change the order of the alpha_pattern dict
        config = LoraConfig(
            target_modules="all-linear", alpha_pattern={"^module.module.foo": 1, "^module.foo": 2, "^foo": 4}
        )
        model = get_peft_model(model, config).base_model.model
        assert model.foo.scaling["default"] == 0.5
        assert model.bar.scaling["default"] == 1.0
        assert model.module.foo.scaling["default"] == 0.25
        assert model.module.foobar.scaling["default"] == 1.0
        assert model.module.module.foo.scaling["default"] == 0.125
        assert model.module.module.barfoo.scaling["default"] == 1.0

    @pytest.mark.parametrize("pattern", ["rank_pattern", "alpha_pattern"])
    def test_overlapping_pattern_keys_order_survives_save_load(self, model, pattern, tmp_path):
        # When more than one key matches a module, the first key in dict order wins. The order used to be lost on
        # save, since the keys were written sorted, so the reloaded adapter resolved to a different rank or alpha.
        # See #3818. Here, the keys are not in alphabetical order.
        base_model = deepcopy(model)
        config = LoraConfig(
            target_modules="all-linear", init_lora_weights=False, **{pattern: {"module.foo": 16, "foo": 4}}
        )
        model = get_peft_model(model, config)
        model.save_pretrained(tmp_path)

        with open(tmp_path / "adapter_config.json") as f:
            assert list(json.load(f)[pattern]) == ["module.foo", "foo"]

        # Before the fix, loading failed with a shape mismatch for rank_pattern, since module.foo was created with
        # rank 4 instead of 16. For alpha_pattern, loading worked but the scaling of module.foo was incorrect.
        loaded = PeftModel.from_pretrained(base_model, tmp_path)
        for name in ["foo", "module.foo", "module.module.foo"]:
            layer, layer_loaded = (
                model.get_submodule(f"base_model.model.{name}"),
                loaded.get_submodule(f"base_model.model.{name}"),
            )
            assert layer.r["default"] == layer_loaded.r["default"]
            assert layer.scaling["default"] == layer_loaded.scaling["default"]

        x = torch.rand(5, 1)
        outer, outer_loaded = model.base_model.model, loaded.base_model.model
        for name in ["foo", "module.foo", "module.module.foo"]:
            assert torch.allclose(outer.get_submodule(name)(x), outer_loaded.get_submodule(name)(x))


class TestTunerStateDictKeyPrefixes:
    # Unit tests for the helper functions that structurally determine which state dict keys belong to the PEFT method,
    # see BaseTuner._get_adapter_state_dict and friends for how they are used.

    def test_filter_state_dict_by_key_prefixes(self):
        state_dict = {"a": 0, "a.b": 1, "a.b.c": 2, "a.bc": 3, "ab": 4, "x.a.b": 5, "b.c": 6}
        # matching respects "." boundaries: "a.b" matches "a.b" and "a.b.c", but not "a.bc", "ab" or "x.a.b"
        assert _filter_state_dict_by_key_prefixes(state_dict, {"a.b"}) == {"a.b": 1, "a.b.c": 2}
        assert _filter_state_dict_by_key_prefixes(state_dict, {"a"}) == {"a": 0, "a.b": 1, "a.b.c": 2, "a.bc": 3}
        assert _filter_state_dict_by_key_prefixes(state_dict, {"a.b", "b.c"}) == {"a.b": 1, "a.b.c": 2, "b.c": 6}
        assert _filter_state_dict_by_key_prefixes(state_dict, set()) == {}
        assert _filter_state_dict_by_key_prefixes({}, {"a.b"}) == {}

    def test_prefixes_lora(self):
        model = get_peft_model(MLP(), LoraConfig(target_modules=["lin0"]))
        prefixes = _get_tuner_state_dict_key_prefixes(model)
        assert "base_model.model.lin0.lora_A" in prefixes
        assert "base_model.model.lin0.lora_B" in prefixes
        # the wrapped base layer and modules that are not targeted don't belong to the PEFT method
        assert not any("base_layer" in prefix for prefix in prefixes)
        assert not any(prefix.startswith("base_model.model.lin1") for prefix in prefixes)

    def test_prefixes_select_correct_state_dict_keys(self):
        model = get_peft_model(MLP(), LoraConfig(target_modules=["lin0"]))
        prefixes = _get_tuner_state_dict_key_prefixes(model)
        state_dict = _filter_state_dict_by_key_prefixes(model.state_dict(), prefixes)
        expected = ["base_model.model.lin0.lora_A.default.weight", "base_model.model.lin0.lora_B.default.weight"]
        assert sorted(state_dict) == expected

    def test_prefixes_model_with_injected_layers_only(self):
        # the helper also works when the passed model is not a PeftModel but only has the PEFT layers injected
        model = get_peft_model(MLP(), LoraConfig(target_modules=["lin0"]))
        prefixes = _get_tuner_state_dict_key_prefixes(model.base_model.model)
        assert "lin0.lora_A" in prefixes
        assert not any(prefix.startswith("base_model") for prefix in prefixes)

    def test_prefixes_module_named_like_peft_prefix_not_included(self):
        # a base model module whose name contains the PEFT prefix does not belong to the PEFT method
        class MyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin0 = nn.Linear(10, 10)
                self.lora_foobar = nn.Linear(10, 10)

            def forward(self, x):
                return self.lora_foobar(self.lin0(x))

        model = get_peft_model(MyModel(), LoraConfig(target_modules=["lin0"]))
        prefixes = _get_tuner_state_dict_key_prefixes(model)
        assert len(prefixes) > 0  # sanity check
        assert not any("lora_foobar" in prefix for prefix in prefixes)

    def test_prefixes_multiple_adapters_and_adapter_name_narrowing(self):
        model = get_peft_model(MLP(), LoraConfig(target_modules=["lin0"]))
        model.add_adapter("other", LoraConfig(target_modules=["lin0", "lin1"]))

        # without adapter_name, the adapter containers are included as a whole, i.e. covering all adapters
        prefixes = _get_tuner_state_dict_key_prefixes(model)
        assert "base_model.model.lin0.lora_A" in prefixes
        assert "base_model.model.lin1.lora_A" in prefixes

        # with adapter_name, the containers are narrowed down to the entries of the given adapter
        prefixes = _get_tuner_state_dict_key_prefixes(model, adapter_name="other")
        assert "base_model.model.lin0.lora_A.other" in prefixes
        assert "base_model.model.lin1.lora_A.other" in prefixes
        assert not any(prefix.endswith(".default") for prefix in prefixes)

        # lin1 is only targeted by the "other" adapter
        prefixes = _get_tuner_state_dict_key_prefixes(model, adapter_name="default")
        assert "base_model.model.lin0.lora_A.default" in prefixes
        assert not any(prefix.startswith("base_model.model.lin1") for prefix in prefixes)

    def test_prefixes_model_level_containers_vera(self):
        # VeRA stores the shared projections on the BaseTuner instance itself, which is covered as well
        model = get_peft_model(MLP(), VeraConfig(target_modules=["lin0"], r=2))
        prefixes = _get_tuner_state_dict_key_prefixes(model)
        assert "base_model.vera_A" in prefixes
        assert "base_model.vera_B" in prefixes
        prefixes = _get_tuner_state_dict_key_prefixes(model, adapter_name="default")
        assert "base_model.vera_A.default" in prefixes

    def test_prefixes_torch_wrapper_names_removed(self):
        # The state dict keys don't contain the names of torch's wrappers, see #3876. The wrapper name is the last part
        # of the module name if the wrapper is directly around the tuner layer, whereas a module whose name merely
        # contains the wrapper name must be left alone.
        class MyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.my_checkpoint_wrapped_module = nn.ModuleList([nn.Linear(10, 10)])

        model = get_peft_model(MyModel(), LoraConfig(target_modules=["0"]))
        prefixes = _get_tuner_state_dict_key_prefixes(model)
        assert "base_model.model.my_checkpoint_wrapped_module.0.lora_A" in prefixes

        apply_activation_checkpointing(model, check_fn=lambda module: isinstance(module, BaseTunerLayer))
        assert any(name.endswith("0._checkpoint_wrapped_module") for name, _ in model.named_modules())  # sanity check
        assert _get_tuner_state_dict_key_prefixes(model) == prefixes

    def test_prefixes_auxiliary_modules_not_included(self):
        # auxiliary modules like ModulesToSaveWrapper are handled separately and thus not included
        model = get_peft_model(MLP(), LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"]))
        assert isinstance(model.base_model.model.lin1, ModulesToSaveWrapper)  # sanity check
        prefixes = _get_tuner_state_dict_key_prefixes(model)
        assert len(prefixes) > 0  # sanity check
        assert not any(prefix.startswith("base_model.model.lin1") for prefix in prefixes)

    def test_prefixes_tuner_layer_inside_auxiliary_module_not_included(self):
        # tuner layers nested inside an auxiliary module (here: the token_adapter of the TrainableTokensWrapper) are
        # handled by the auxiliary module and thus not included
        class ModelWithEmbedding(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(10, 10)
                self.lin0 = nn.Linear(10, 10)

            def forward(self, x):
                return self.lin0(self.emb(x))

        config = LoraConfig(target_modules=["lin0"], trainable_token_indices={"emb": [0, 1]})
        model = get_peft_model(ModelWithEmbedding(), config)
        # sanity check: the wrapped embedding contains a nested tuner layer
        assert any(isinstance(module, BaseTunerLayer) for module in model.base_model.model.emb.modules())
        prefixes = _get_tuner_state_dict_key_prefixes(model)
        assert len(prefixes) > 0  # sanity check
        assert not any(prefix.startswith("base_model.model.emb") for prefix in prefixes)


class TestMarkAdaptersTrainableCustomNamedParameters:
    # See issue #4181

    @pytest.mark.xfail(
        reason="Adapter parameters are found by matching named_parameters() names against named_modules() names",
        raises=AssertionError,
        strict=True,
    )
    def test_named_parameters_without_wrapper_level_keeps_adapter_trainable(self):
        # Adapter parameters are found by name: a name from named_parameters() has to lie under the name its tuner
        # layer has in named_modules(). Any named_parameters() override that changes that part of the name breaks the
        # match, and the adapter parameters are frozen together with the base model. The wrapper below is one example:
        # it reports the parameters of its inner model without its own name level.
        class Inner(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin0 = nn.Linear(10, 10)

            def forward(self, x):
                return self.lin0(x)

        class Wrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = Inner()

            def forward(self, x):
                return self.model(x)

            def named_parameters(self, prefix="", recurse=True, remove_duplicate=True):
                return self.model.named_parameters(prefix=prefix, recurse=recurse, remove_duplicate=remove_duplicate)

        model = get_peft_model(Wrapper(), LoraConfig(target_modules=["lin0"]))
        lora_params = [
            param
            for module in model.modules()
            if isinstance(module, LoraLayer)
            for param in [*module.lora_A.parameters(), *module.lora_B.parameters()]
        ]
        assert len(lora_params) == 2  # sanity check
        assert all(not param.requires_grad for param in model.base_model.model.model.lin0.base_layer.parameters())
        assert all(param.requires_grad for param in lora_params)
