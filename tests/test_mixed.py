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
import itertools
import os
import platform
import re
import tempfile
import unittest

import pytest
import torch
from parameterized import parameterized
from torch import nn
from transformers import AutoModelForCausalLM

from peft import (
    AdaLoraConfig,
    LoHaConfig,
    LoKrConfig,
    LoraConfig,
    OFTConfig,
    PeftMixedModel,
    PeftModel,
    PrefixTuningConfig,
    ShiraConfig,
    get_peft_model,
)
from peft.tuners.tuners_utils import BaseTunerLayer
from peft.utils import AuxiliaryTrainingWrapper, infer_device

from .test_custom_models import ModelMha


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


def _param_name_func(testcase_func, param_num, params):
    # for parameterized tests in TextMixedAdapterTypes
    config0, config1 = params[0]
    name0 = config0.__class__.__name__[: -len("Config")]
    name1 = config1.__class__.__name__[: -len("Config")]
    if name0 != name1:
        return f"{testcase_func.__name__}_{param_num}_{name0}_{name1}"
    return f"{testcase_func.__name__}_{param_num}_{name0}_x2"


class TestMixedAdapterTypes(unittest.TestCase):
    torch_device = infer_device()

    def _get_model(self, model_cls, peft_config=None, adapter_name=None, seed=0, mixed=True):
        torch.manual_seed(0)  # always use seed 0 for base model, seed for adapters may differ
        base_model = model_cls().eval().to(self.torch_device)
        if peft_config is None:
            return base_model

        torch.manual_seed(seed)
        assert adapter_name is not None
        peft_model = get_peft_model(base_model, peft_config, adapter_name=adapter_name, mixed=mixed)
        return peft_model.eval().to(self.torch_device)

    def _check_mixed_outputs(self, model_cls, config0, config1, input, *, is_commutative):
        # This test checks different combinations of adapter0, adapter1, or combinations of the two, and whether
        # outputs are the same/different, depending on context. If we pass is_commutative=True, it means that the order
        # of adapters does not matter, and we expect the same output regardless of the order in which adapters are
        # applied.
        # We have to very careful with resetting the random seed each time it is used, otherwise the adapters may be
        # initialized with different values, and the test will fail.

        atol = 1e-5
        rtol = 1e-5
        seed0 = 0
        seed1 = 1

        # base model
        base_model = self._get_model(model_cls)
        output_base = base_model(input)
        assert torch.isfinite(output_base).all()

        # adapter 0
        peft_model_0 = self._get_model(model_cls, config0, "adapter0", seed=seed0)
        output_config0 = peft_model_0(input)

        assert torch.isfinite(output_config0).all()
        assert not torch.allclose(output_base, output_config0, atol=atol, rtol=rtol)

        # adapter 1
        peft_model_1 = self._get_model(model_cls, config1, "adapter1", seed=seed1)
        output_config1 = peft_model_1(input)

        assert torch.isfinite(output_config1).all()
        assert not torch.allclose(output_base, output_config1, atol=atol, rtol=rtol)
        assert not torch.allclose(output_config0, output_config1, atol=atol, rtol=rtol)

        # adapter 0 + 1
        peft_model_01 = self._get_model(model_cls, config0, "adapter0", seed=seed0)
        torch.manual_seed(seed1)
        peft_model_01.add_adapter("adapter1", config1)
        peft_model_01.set_adapter(["adapter0", "adapter1"])
        output_mixed_01 = peft_model_01(input)

        # check the number of tuner layer types
        tuner_layers = [mod for mod in peft_model_01.modules() if isinstance(mod, BaseTunerLayer)]
        tuner_types = {type(tuner_layer) for tuner_layer in tuner_layers}
        if type(config0) is type(config1):
            assert len(tuner_types) == 1
        else:
            assert len(tuner_types) == 2

        assert peft_model_01.active_adapters == ["adapter0", "adapter1"]
        assert torch.isfinite(output_mixed_01).all()
        assert not torch.allclose(output_config0, output_mixed_01, atol=atol, rtol=rtol)
        assert not torch.allclose(output_config1, output_mixed_01, atol=atol, rtol=rtol)
        if is_commutative:
            delta0 = output_config0 - output_base
            delta1 = output_config1 - output_base
            delta_mixed_01 = output_mixed_01 - output_base
            assert torch.allclose((delta0 + delta1), delta_mixed_01, atol=atol, rtol=rtol)

        # adapter 1 + 0
        peft_model_10 = self._get_model(model_cls, config1, "adapter1", seed=seed1)
        torch.manual_seed(seed0)
        peft_model_10.add_adapter("adapter0", config0)
        peft_model_10.set_adapter(["adapter1", "adapter0"])
        output_mixed_10 = peft_model_10(input)

        # check the number of tuner layer types
        tuner_layers = [mod for mod in peft_model_10.modules() if isinstance(mod, BaseTunerLayer)]
        tuner_types = {type(tuner_layer) for tuner_layer in tuner_layers}
        if type(config0) is type(config1):
            assert len(tuner_types) == 1
        else:
            assert len(tuner_types) == 2

        assert peft_model_10.active_adapters == ["adapter1", "adapter0"]
        assert torch.isfinite(output_mixed_10).all()
        assert not torch.allclose(output_config0, output_mixed_10, atol=atol, rtol=rtol)
        assert not torch.allclose(output_config1, output_mixed_10, atol=atol, rtol=rtol)
        if is_commutative:
            assert torch.allclose(output_mixed_01, output_mixed_10, atol=atol, rtol=rtol)

        # turn around the order of the adapters of the 0 + 1 mixed model, should behave like the 0 + 1 mixed model
        peft_model_10.set_adapter(["adapter0", "adapter1"])
        output_mixed_reversed = peft_model_10(input)

        # check the number of tuner layer types
        tuner_layers = [mod for mod in peft_model_10.modules() if isinstance(mod, BaseTunerLayer)]
        tuner_types = {type(tuner_layer) for tuner_layer in tuner_layers}
        if type(config0) is type(config1):
            assert len(tuner_types) == 1
        else:
            assert len(tuner_types) == 2

        assert peft_model_10.active_adapters == ["adapter0", "adapter1"]
        assert torch.isfinite(output_mixed_reversed).all()
        assert not torch.allclose(output_mixed_reversed, output_config0, atol=atol, rtol=rtol)
        assert not torch.allclose(output_mixed_reversed, output_config1, atol=atol, rtol=rtol)
        if is_commutative:
            assert torch.allclose(output_mixed_reversed, output_mixed_01, atol=atol, rtol=rtol)
            assert torch.allclose(output_mixed_reversed, output_mixed_10, atol=atol, rtol=rtol)

    def test_inference_mode_controls_mixed_adapter_dropouts(self):
        model = get_peft_model(
            SimpleNet(),
            LoraConfig(target_modules=["lin0"], lora_dropout=0.5),
            adapter_name="adapter_lora",
            mixed=True,
        )
        model.add_adapter("adapter_oft", OFTConfig(target_modules=["lin1"], module_dropout=0.5, oft_block_size=20))
        model.set_adapter(["adapter_lora", "adapter_oft"], inference_mode=True)

        assert not model.base_model.model.lin0.lora_dropout["adapter_lora"].training
        assert not model.base_model.model.lin1.oft_dropout["adapter_oft"].training
        assert model.base_model.model.lin0.training
        assert model.base_model.model.lin1.training

        model.set_adapter(["adapter_lora", "adapter_oft"], inference_mode=False)
        assert model.base_model.model.lin0.lora_dropout["adapter_lora"].training
        assert model.base_model.model.lin1.oft_dropout["adapter_oft"].training

    def _check_merging(self, model_cls, config0, config1, input):
        # Ensure that when merging mixed adapters, the result is the same as when applying the adapters separately.
        # Merging requires a bit higher tolerance for some adapters, which can also vary depending on CPU vs GPU.
        atol = 1e-4
        rtol = 1e-4
        seed0 = 0
        seed1 = 1

        # adapter 0 + 1
        peft_model_01 = self._get_model(model_cls, config0, "adapter0", seed=seed0)
        torch.manual_seed(seed1)
        peft_model_01.add_adapter("adapter1", config1)
        peft_model_01.set_adapter(["adapter0", "adapter1"])
        output_mixed_01 = peft_model_01(input)

        model_copy = copy.deepcopy(peft_model_01)
        model_copy.merge_adapter()
        assert torch.allclose(output_mixed_01, model_copy(input), atol=atol, rtol=rtol)
        model_copy.unmerge_adapter()
        assert torch.allclose(output_mixed_01, model_copy(input), atol=atol, rtol=rtol)

        model_merged_01 = peft_model_01.merge_and_unload()
        output_merged_01 = model_merged_01(input)
        assert torch.allclose(output_mixed_01, output_merged_01, atol=atol, rtol=rtol)

        # adapter 1 + 0
        peft_model_10 = self._get_model(model_cls, config1, "adapter1", seed=seed1)
        torch.manual_seed(seed0)
        peft_model_10.add_adapter("adapter0", config0)
        peft_model_10.set_adapter(["adapter1", "adapter0"])
        output_mixed_10 = peft_model_10(input)

        model_copy = copy.deepcopy(peft_model_10)
        model_copy.merge_adapter()
        assert torch.allclose(output_mixed_10, model_copy(input), atol=atol, rtol=rtol)
        model_copy.unmerge_adapter()
        assert torch.allclose(output_mixed_10, model_copy(input), atol=atol, rtol=rtol)

        model_merged_10 = peft_model_10.merge_and_unload()
        output_merged_10 = model_merged_10(input)
        assert torch.allclose(output_mixed_10, output_merged_10, atol=atol, rtol=rtol)

    def _check_unload(self, model_cls, config0, config1, input):
        # Ensure that we can unload the base model without merging
        atol = 1e-5
        rtol = 1e-5
        seed0 = 0
        seed1 = 1

        base_model = self._get_model(model_cls)
        output_base = base_model(input)

        # adapter 0 + 1
        peft_model_01 = self._get_model(model_cls, config0, "adapter0", seed=seed0)
        torch.manual_seed(seed1)
        peft_model_01.add_adapter("adapter1", config1)
        peft_model_01.set_adapter(["adapter0", "adapter1"])
        output_mixed = peft_model_01(input)

        # unload
        model_unloaded = peft_model_01.unload()
        output_unloaded = model_unloaded(input)

        assert not torch.allclose(output_mixed, output_unloaded, atol=atol, rtol=rtol)
        assert torch.allclose(output_base, output_unloaded, atol=atol, rtol=rtol)

    def _check_disable(self, model_cls, config0, config1, input):
        # Ensure that we can disable adapters
        atol = 1e-5
        rtol = 1e-5
        seed0 = 0
        seed1 = 1

        # base model
        base_model = self._get_model(model_cls)
        output_base = base_model(input)

        # adapter 0
        peft_model_0 = self._get_model(model_cls, config0, "adapter0", seed=seed0)
        output_config0 = peft_model_0(input)
        with peft_model_0.disable_adapter():
            output_disabled0 = peft_model_0(input)

        assert not torch.allclose(output_base, output_config0, atol=atol, rtol=rtol)
        assert torch.allclose(output_base, output_disabled0, atol=atol, rtol=rtol)

        # adapter 1
        peft_model_1 = self._get_model(model_cls, config1, "adapter1", seed=seed1)
        output_config1 = peft_model_1(input)
        with peft_model_1.disable_adapter():
            output_disabled1 = peft_model_1(input)

        assert not torch.allclose(output_base, output_config1, atol=atol, rtol=rtol)
        assert torch.allclose(output_base, output_disabled1, atol=atol, rtol=rtol)

        # adapter 0 + 1
        peft_model_01 = self._get_model(model_cls, config0, "adapter0", seed=seed0)
        torch.manual_seed(seed1)
        peft_model_01.add_adapter("adapter1", config1)
        peft_model_01.set_adapter(["adapter0", "adapter1"])
        output_mixed_01 = peft_model_01(input)
        with peft_model_01.disable_adapter():
            output_disabled01 = peft_model_01(input)

        assert not torch.allclose(output_base, output_mixed_01, atol=atol, rtol=rtol)
        assert torch.allclose(output_base, output_disabled01, atol=atol, rtol=rtol)

        # adapter 1 + 0
        peft_model_10 = self._get_model(model_cls, config1, "adapter1", seed=seed1)
        torch.manual_seed(seed0)
        peft_model_10.add_adapter("adapter0", config0)
        peft_model_10.set_adapter(["adapter1", "adapter0"])
        output_mixed_10 = peft_model_10(input)
        with peft_model_10.disable_adapter():
            output_disabled10 = peft_model_10(input)

        assert not torch.allclose(output_base, output_mixed_10, atol=atol, rtol=rtol)
        assert torch.allclose(output_base, output_disabled10, atol=atol, rtol=rtol)

    def _check_loading(self, model_cls, config0, config1, input, *, is_commutative):
        # Check that we can load two adapters into the same model
        # Note that we save the adapters using a normal PeftModel because PeftMixModel doesn't support saving yet
        atol = 1e-5
        rtol = 1e-5
        seed0 = 0
        seed1 = 1

        with tempfile.TemporaryDirectory() as tmp_dirname:
            # SAVING
            # adapter 0: note that we set mixed=False because mixed models don't support saving (yet)
            peft_model_0 = self._get_model(model_cls, config0, "adapter0", seed=seed0, mixed=False)
            output_config0 = peft_model_0(input)
            peft_model_0.save_pretrained(os.path.join(tmp_dirname, "adapter0"))

            # adapter 1: note that we set mixed=False because mixed models don't support saving (yet)
            peft_model_1 = self._get_model(model_cls, config1, "adapter1", seed=seed1, mixed=False)
            output_config1 = peft_model_1(input)
            peft_model_1.save_pretrained(os.path.join(tmp_dirname, "adapter1"))

            # adapter 0 + 1
            peft_model_01 = self._get_model(model_cls, config0, "adapter0", seed=seed0)
            torch.manual_seed(seed1)
            peft_model_01.add_adapter("adapter1", config1)
            peft_model_01.set_adapter(["adapter0", "adapter1"])
            output_mixed_01 = peft_model_01(input)

            # adapter 1 + 0
            peft_model_10 = self._get_model(model_cls, config1, "adapter1", seed=seed1)
            torch.manual_seed(seed0)
            peft_model_10.add_adapter("adapter0", config0)
            peft_model_10.set_adapter(["adapter1", "adapter0"])
            output_mixed_10 = peft_model_10(input)

            # LOADING
            # adapter 0
            base_model = self._get_model(model_cls)
            # Notes:
            # Path is tmp_dirname/adapter0/adapter0 because non-default adapters are saved in a subfolder.
            # As a sanity check, we should set a completely different seed here. That way, we ensure that the the
            # weights are not just randomly initialized exactly to the same values as before.
            torch.manual_seed(123456)
            peft_model_loaded0 = PeftMixedModel.from_pretrained(
                base_model, os.path.join(tmp_dirname, "adapter0", "adapter0"), "adapter0"
            )
            output_loaded0 = peft_model_loaded0(input)
            assert torch.allclose(output_config0, output_loaded0, atol=atol, rtol=rtol)

            # adapter 1
            base_model = self._get_model(model_cls)
            torch.manual_seed(654321)  # setting a completely different seed here should not affect the result
            peft_model_loaded1 = PeftMixedModel.from_pretrained(
                base_model, os.path.join(tmp_dirname, "adapter1", "adapter1"), "adapter1"
            )
            output_loaded1 = peft_model_loaded1(input)
            assert torch.allclose(output_config1, output_loaded1, atol=atol, rtol=rtol)

            # adapter 0 + 1
            base_model = self._get_model(model_cls)
            torch.manual_seed(97531)  # setting a completely different seed here should not affect the result
            peft_model_loaded_01 = PeftMixedModel.from_pretrained(
                base_model, os.path.join(tmp_dirname, "adapter0", "adapter0"), "adapter0"
            )
            peft_model_loaded_01.load_adapter(os.path.join(tmp_dirname, "adapter1", "adapter1"), "adapter1")
            # at this point, "adapter0" should still be active
            assert peft_model_loaded_01.active_adapters == ["adapter0"]
            output_loaded01_0 = peft_model_loaded_01(input)
            assert torch.allclose(output_config0, output_loaded01_0, atol=atol, rtol=rtol)
            # activate adapter1
            peft_model_loaded_01.set_adapter(["adapter1"])
            assert peft_model_loaded_01.active_adapters == ["adapter1"]
            output_loaded01_1 = peft_model_loaded_01(input)
            assert torch.allclose(output_config1, output_loaded01_1, atol=atol, rtol=rtol)
            # activate both adapters
            peft_model_loaded_01.set_adapter(["adapter0", "adapter1"])
            output_loaded01 = peft_model_loaded_01(input)
            assert torch.allclose(output_mixed_01, output_loaded01, atol=atol, rtol=rtol)

            # adapter 1 + 0
            base_model = self._get_model(model_cls)
            torch.manual_seed(445566)  # setting a completely different seed here should not affect the result
            peft_model_loaded_10 = PeftMixedModel.from_pretrained(
                base_model, os.path.join(tmp_dirname, "adapter1", "adapter1"), "adapter1"
            )
            peft_model_loaded_10.load_adapter(os.path.join(tmp_dirname, "adapter0", "adapter0"), "adapter0")
            # at this point, "adapter1" should still be active
            assert peft_model_loaded_10.active_adapters == ["adapter1"]
            output_loaded10_1 = peft_model_loaded_10(input)
            assert torch.allclose(output_config1, output_loaded10_1, atol=atol, rtol=rtol)
            # activate adapter1
            peft_model_loaded_10.set_adapter(["adapter0"])
            assert peft_model_loaded_10.active_adapters == ["adapter0"]
            output_loaded10_0 = peft_model_loaded_10(input)
            assert torch.allclose(output_config0, output_loaded10_0, atol=atol, rtol=rtol)
            # activate both adapters
            peft_model_loaded_10.set_adapter(["adapter1", "adapter0"])
            output_loaded10 = peft_model_loaded_10(input)
            assert torch.allclose(output_mixed_10, output_loaded10, atol=atol, rtol=rtol)

            if is_commutative:
                assert torch.allclose(output_loaded01, output_loaded10, atol=atol, rtol=rtol)
                assert torch.allclose(output_loaded10, output_mixed_01, atol=atol, rtol=rtol)

    @parameterized.expand(
        itertools.combinations(
            [
                LoraConfig(target_modules=["lin0"], init_lora_weights=False),
                LoHaConfig(target_modules=["lin0"], init_weights=False),
                LoKrConfig(target_modules=["lin0"], init_weights=False),
                AdaLoraConfig(target_modules=["lin0"], init_lora_weights=False, total_step=1),
                OFTConfig(target_modules=["lin0"], init_weights=False, r=0, oft_block_size=2),
            ],
            r=2,
        ),
        name_func=_param_name_func,
    )
    def test_target_first_layer(self, config0, config1):
        input = torch.arange(90).reshape(9, 10).to(self.torch_device)
        self._check_mixed_outputs(SimpleNet, config0, config1, input, is_commutative=False)
        self._check_merging(SimpleNet, config0, config1, input)
        self._check_unload(SimpleNet, config0, config1, input)
        self._check_disable(SimpleNet, config1, config0, input)
        self._check_loading(SimpleNet, config0, config1, input, is_commutative=False)

    @parameterized.expand(
        itertools.combinations(
            [
                LoraConfig(target_modules=["lin1"], init_lora_weights=False),
                LoHaConfig(target_modules=["lin1"], init_weights=False),
                LoKrConfig(target_modules=["lin1"], init_weights=False),
                AdaLoraConfig(target_modules=["lin1"], init_lora_weights=False, total_step=1),
            ],
            r=2,
        ),
        name_func=_param_name_func,
    )
    def test_target_last_layer(self, config0, config1):
        # We are targeting the last layer of the SimpleNet. Therefore, since the adapters only add their activations
        # to the output, the results should be commutative. This would *not* work if the adapters do something more
        # complex or if we target an earlier layer, because of the non-linearity would destroy the commutativity.
        input = torch.arange(90).reshape(9, 10).to(self.torch_device)

        self._check_mixed_outputs(SimpleNet, config0, config1, input, is_commutative=True)
        self._check_merging(SimpleNet, config0, config1, input)
        self._check_unload(SimpleNet, config0, config1, input)
        self._check_disable(SimpleNet, config1, config0, input)
        self._check_loading(SimpleNet, config0, config1, input, is_commutative=True)

    @parameterized.expand(
        itertools.combinations(
            [
                LoraConfig(init_lora_weights=False),
                LoHaConfig(init_weights=False),
                LoKrConfig(init_weights=False),
                AdaLoraConfig(init_lora_weights=False, total_step=1),
                OFTConfig(init_weights=False, r=0, oft_block_size=2),
            ],
            r=2,
        ),
        name_func=_param_name_func,
    )
    def test_target_different_layers(self, config0, config1):
        input = torch.arange(90).reshape(9, 10).to(self.torch_device)

        config0.target_modules = ["lin0"]
        config1.target_modules = ["lin1"]
        self._check_mixed_outputs(SimpleNet, config0, config1, input, is_commutative=False)
        self._check_merging(SimpleNet, config0, config1, input)
        self._check_unload(SimpleNet, config0, config1, input)
        self._check_disable(SimpleNet, config0, config1, input)
        self._check_loading(SimpleNet, config0, config1, input, is_commutative=False)

        # same, but switch target_modules around
        config0.target_modules = ["lin1"]
        config1.target_modules = ["lin0"]
        self._check_mixed_outputs(SimpleNet, config1, config0, input, is_commutative=False)
        self._check_merging(SimpleNet, config1, config0, input)
        self._check_unload(SimpleNet, config1, config0, input)
        self._check_disable(SimpleNet, config1, config0, input)
        self._check_loading(SimpleNet, config1, config0, input, is_commutative=False)

    @parameterized.expand(
        [
            (
                LoraConfig(target_modules=["lin1"], init_lora_weights=False),
                LoraConfig(target_modules=["lin1"], init_lora_weights=False),
            ),
            (
                LoHaConfig(target_modules=["lin1"], init_weights=False),
                LoHaConfig(target_modules=["lin1"], init_weights=False),
            ),
            (
                LoKrConfig(target_modules=["lin1"], init_weights=False),
                LoKrConfig(target_modules=["lin1"], init_weights=False),
            ),
            (
                AdaLoraConfig(target_modules=["lin1"], init_lora_weights=False, total_step=1),
                AdaLoraConfig(target_modules=["lin1"], init_lora_weights=False, total_step=1),
            ),
        ],
        name_func=_param_name_func,
    )
    def test_target_last_layer_same_type(self, config0, config1):
        input = torch.arange(90).reshape(9, 10).to(self.torch_device)

        self._check_mixed_outputs(SimpleNet, config0, config1, input, is_commutative=True)
        self._check_merging(SimpleNet, config0, config1, input)
        self._check_unload(SimpleNet, config0, config1, input)
        self._check_disable(SimpleNet, config1, config0, input)

    @parameterized.expand(
        [
            (
                LoraConfig(target_modules=["lin0"], init_lora_weights=False),
                LoraConfig(target_modules=["lin0"], init_lora_weights=False),
            ),
            (
                LoHaConfig(target_modules=["lin0"], init_weights=False),
                LoHaConfig(target_modules=["lin0"], init_weights=False),
            ),
            (
                LoKrConfig(target_modules=["lin0"], init_weights=False),
                LoKrConfig(target_modules=["lin0"], init_weights=False),
            ),
            (
                AdaLoraConfig(target_modules=["lin0"], init_lora_weights=False, total_step=1),
                AdaLoraConfig(target_modules=["lin0"], init_lora_weights=False, total_step=1),
            ),
        ],
        name_func=_param_name_func,
    )
    def test_target_first_layer_same_type(self, config0, config1):
        input = torch.arange(90).reshape(9, 10).to(self.torch_device)
        self._check_mixed_outputs(SimpleNet, config0, config1, input, is_commutative=False)
        self._check_merging(SimpleNet, config0, config1, input)
        self._check_unload(SimpleNet, config0, config1, input)
        self._check_disable(SimpleNet, config1, config0, input)
        self._check_loading(SimpleNet, config0, config1, input, is_commutative=False)

    def test_deeply_nested(self):
        # a somewhat absurdly nested model using different adapter types
        if platform.system() == "Linux":
            pytest.skip("This test fails but only on GitHub CI with Linux systems.")

        atol = 1e-4
        rtol = 1e-5
        torch.manual_seed(0)

        model = SimpleNet().eval().to(self.torch_device)
        input = torch.arange(90).reshape(9, 10).to(self.torch_device)
        output_base = model(input)

        config0 = LoraConfig(r=4, lora_alpha=4, target_modules=["lin0", "lin1"], init_lora_weights=False)
        peft_model = get_peft_model(model, config0, "adapter0", mixed=True)

        config1 = LoHaConfig(r=4, alpha=4, target_modules=["lin0"], init_weights=False)
        peft_model.add_adapter("adapter1", config1)

        config2 = AdaLoraConfig(r=4, lora_alpha=4, target_modules=["lin1"], init_lora_weights=False, total_step=1)
        peft_model.add_adapter("adapter2", config2)

        # OFT is not commutative with the other adapters, add it before adapter4 so that it is in the middle of lin0
        config3 = OFTConfig(target_modules=["lin0"], init_weights=False, r=0, oft_block_size=2)
        peft_model.add_adapter("adapter3", config3)

        config4 = LoKrConfig(r=4, alpha=4, target_modules=["lin0", "lin1"], init_weights=False)
        peft_model.add_adapter("adapter4", config4)

        peft_model.set_adapter(["adapter0", "adapter1", "adapter2", "adapter3", "adapter4"])
        output_mixed = peft_model(input)
        assert torch.isfinite(output_base).all()
        assert not torch.allclose(output_base, output_mixed, atol=atol, rtol=rtol)

        # test disabling all adapters
        with peft_model.disable_adapter():
            output_disabled = peft_model(input)
        assert torch.isfinite(output_disabled).all()
        assert torch.allclose(output_base, output_disabled, atol=atol, rtol=rtol)
        assert not torch.allclose(output_mixed, output_disabled, atol=atol, rtol=rtol)

        # merge and unload all adapters
        model_copy = copy.deepcopy(peft_model)
        model = model_copy.merge_and_unload()
        output_merged = model(input)
        assert torch.isfinite(output_merged).all()
        assert torch.allclose(output_mixed, output_merged, atol=atol, rtol=rtol)

        # merge and unload only adapter1 and adapter4
        model_copy = copy.deepcopy(peft_model)
        model_copy.set_adapter(["adapter1", "adapter4"])
        output_14 = model_copy(input)
        assert torch.isfinite(output_14).all()
        assert not torch.allclose(output_mixed, output_14, atol=atol, rtol=rtol)

        model_copy.set_adapter(["adapter0", "adapter1", "adapter2", "adapter3", "adapter4"])
        model_merged_unloaded = model_copy.merge_and_unload(adapter_names=["adapter1", "adapter4"])
        output_merged_14 = model_merged_unloaded(input)
        assert torch.isfinite(output_merged_14).all()
        assert torch.allclose(output_14, output_merged_14, atol=atol, rtol=rtol)

        # test unloading
        model_copy = copy.deepcopy(peft_model)
        model_unloaded = model_copy.unload()
        output_unloaded = model_unloaded(input)
        assert torch.isfinite(output_unloaded).all()
        assert torch.allclose(output_base, output_unloaded, atol=atol, rtol=rtol)

    def test_merge_adapter_mha(self):
        # The LoRA MultiheadAttention layer also merges its out_proj child, so only nested base_layer chains may be
        # reordered when merging.
        atol = 1e-4
        rtol = 1e-4
        input = torch.rand(9, 2, 10).to(self.torch_device)
        peft_model = self._get_model(ModelMha, LoraConfig(target_modules=["mha"], init_lora_weights=False), "adapter0")
        torch.manual_seed(1)
        peft_model.add_adapter("adapter1", LoHaConfig(target_modules=["lin0"], init_weights=False))
        peft_model.set_adapter(["adapter0", "adapter1"])
        output_mixed = peft_model(input)

        peft_model.merge_adapter()
        assert torch.allclose(output_mixed, peft_model(input), atol=atol, rtol=rtol)
        peft_model.unmerge_adapter()
        assert torch.allclose(output_mixed, peft_model(input), atol=atol, rtol=rtol)

    @parameterized.expand([False, True])
    def test_disable_adapter_restores_state(self, modules_to_save):
        # Regression test for #3507: PeftMixedModel.disable_adapter() should restore the
        # adapter-enabled state that existed on entry, instead of unconditionally
        # re-enabling. Tests nested contexts and an already-disabled model.
        atol = 1e-5
        rtol = 1e-5
        input = torch.arange(90).reshape(9, 10).to(self.torch_device)

        config = LoraConfig(
            r=4,
            lora_alpha=4,
            target_modules=["lin0"],
            modules_to_save=["lin1"] if modules_to_save else None,
            init_lora_weights=False,
        )
        peft_model = self._get_model(SimpleNet, config, "adapter0", seed=0)
        adapter_layers = [m for m in peft_model.modules() if isinstance(m, (BaseTunerLayer, AuxiliaryTrainingWrapper))]

        output_adapter = peft_model(input)

        with peft_model.disable_adapter():
            output_base = peft_model(input)
            with peft_model.disable_adapter():
                assert all(m.disable_adapters for m in adapter_layers)
                assert torch.allclose(peft_model(input), output_base, atol=atol, rtol=rtol)
            output_after_inner = peft_model(input)
            assert all(m.disable_adapters for m in adapter_layers)

        assert all(not m.disable_adapters for m in adapter_layers)
        assert torch.allclose(peft_model(input), output_adapter, atol=atol, rtol=rtol)

        assert not torch.allclose(output_adapter, output_base, atol=atol, rtol=rtol)
        assert torch.allclose(output_after_inner, output_base, atol=atol, rtol=rtol)
        assert not torch.allclose(output_after_inner, output_adapter, atol=atol, rtol=rtol)

        peft_model.base_model.disable_adapter_layers()
        assert all(m.disable_adapters for m in adapter_layers)
        with peft_model.disable_adapter():
            assert all(m.disable_adapters for m in adapter_layers)
        assert all(m.disable_adapters for m in adapter_layers)
        assert torch.allclose(peft_model(input), output_base, atol=atol, rtol=rtol)

    @parameterized.expand(itertools.product([False, True], [False, True]))
    def test_disable_adapter_restores_state_after_exception(self, initially_disabled, modules_to_save):
        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"] if modules_to_save else None)
        peft_model = self._get_model(SimpleNet, config, "adapter0")
        adapter_layers = [m for m in peft_model.modules() if isinstance(m, (BaseTunerLayer, AuxiliaryTrainingWrapper))]
        if initially_disabled:
            peft_model.base_model.disable_adapter_layers()

        with pytest.raises(RuntimeError, match="outer context"):
            with peft_model.disable_adapter():
                with pytest.raises(RuntimeError, match="inner context"):
                    with peft_model.disable_adapter():
                        raise RuntimeError("inner context")
                assert all(m.disable_adapters for m in adapter_layers)
                raise RuntimeError("outer context")

        assert all(m.disable_adapters == initially_disabled for m in adapter_layers)

    def test_disable_adapter_irregular_state(self):
        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        peft_model = self._get_model(SimpleNet, config, "adapter0")
        adapter_layers = [m for m in peft_model.modules() if isinstance(m, (BaseTunerLayer, AuxiliaryTrainingWrapper))]
        peft_model.base_model.model.lin0.enable_adapters(False)
        assert {m.disable_adapters for m in adapter_layers} == {False, True}

        with pytest.warns(UserWarning, match="some adapter layers that are enabled and others that are disabled"):
            with peft_model.disable_adapter():
                assert all(m.disable_adapters for m in adapter_layers)

        # Like PeftModel, normalize inconsistent tuner and auxiliary states to enabled.
        assert all(not m.disable_adapters for m in adapter_layers)

    def test_delete_adapter(self):
        atol = 1e-5
        rtol = 1e-5
        torch.manual_seed(0)

        model = SimpleNet().eval().to(self.torch_device)
        input = torch.arange(90).reshape(9, 10).to(self.torch_device)
        output_base = model(input)

        # create adapter0
        torch.manual_seed(0)
        config0 = LoraConfig(r=4, lora_alpha=4, target_modules=["lin0", "lin1"], init_lora_weights=False)
        peft_model = get_peft_model(model, config0, "adapter0", mixed=True)
        output_0 = peft_model(input)
        assert not torch.allclose(output_base, output_0, atol=atol, rtol=rtol)

        # add adapter1
        torch.manual_seed(1)
        config1 = LoHaConfig(r=4, alpha=4, target_modules=["lin0"], init_weights=False)
        peft_model.add_adapter("adapter1", config1)
        peft_model.set_adapter(["adapter0", "adapter1"])
        output_01 = peft_model(input)
        assert not torch.allclose(output_base, output_01, atol=atol, rtol=rtol)
        assert not torch.allclose(output_0, output_01, atol=atol, rtol=rtol)

        # delete adapter1
        peft_model.delete_adapter("adapter1")
        assert peft_model.active_adapters == ["adapter0"]
        output_deleted_1 = peft_model(input)
        assert torch.allclose(output_0, output_deleted_1, atol=atol, rtol=rtol)

        msg = re.escape("Adapter(s) ['adapter1'] not found, available adapters: ['adapter0']")
        with pytest.raises(ValueError, match=msg):
            peft_model.set_adapter(["adapter0", "adapter1"])

        # re-add adapter1
        torch.manual_seed(1)
        peft_model.add_adapter("adapter1", config1)
        peft_model.set_adapter(["adapter0", "adapter1"])
        output_01_readded = peft_model(input)
        assert not torch.allclose(output_base, output_01_readded, atol=atol, rtol=rtol)

        # same as above, but this time delete adapter0 first
        torch.manual_seed(0)
        model = SimpleNet().eval().to(self.torch_device)
        torch.manual_seed(0)
        peft_model = get_peft_model(model, config0, "adapter0", mixed=True)
        torch.manual_seed(1)
        peft_model.add_adapter("adapter1", config1)
        peft_model.delete_adapter("adapter0")
        assert peft_model.active_adapters == ["adapter1"]
        output_deleted_0 = peft_model(input)
        assert not torch.allclose(output_deleted_0, output_base, atol=atol, rtol=rtol)
        assert not torch.allclose(output_deleted_0, output_01, atol=atol, rtol=rtol)

        msg = re.escape("Adapter(s) ['adapter0'] not found, available adapters: ['adapter1']")
        with pytest.raises(ValueError, match=msg):
            peft_model.set_adapter(["adapter0", "adapter1"])

        peft_model.delete_adapter("adapter1")
        assert peft_model.active_adapters == []
        output_deleted_01 = peft_model(input)
        assert torch.allclose(output_deleted_01, output_base, atol=atol, rtol=rtol)

    @parameterized.expand(["set_adapter", "merge_adapter", "merge_and_unload"])
    def test_duplicate_adapter_names_rejected(self, operation):
        model = self._get_model(
            SimpleNet, LoraConfig(target_modules=["lin0", "lin1"], init_lora_weights=False), "adapter0"
        )
        model.add_adapter("adapter1", LoHaConfig(target_modules=["lin0"], init_weights=False))
        model.set_adapter(["adapter0", "adapter1"])
        model.base_model.merge_adapter()
        weights = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        layers = [layer for layer in model.modules() if isinstance(layer, BaseTunerLayer)]
        merged = [list(layer.merged_adapters) for layer in layers]
        requires_grad = {name: parameter.requires_grad for name, parameter in model.named_parameters()}

        msg = "Adapter names must be unique. Duplicate adapter names: ['adapter0']."
        with pytest.raises(ValueError, match=re.escape(msg)):
            if operation == "set_adapter":
                model.set_adapter(["adapter0", "adapter1", "adapter0"])
            else:
                getattr(model, operation)(adapter_names=["adapter0", "adapter1", "adapter0"])

        # initial state of the model is preserved
        assert model.active_adapters == ["adapter0", "adapter1"]
        assert [layer.active_adapters for layer in layers] == [["adapter0", "adapter1"]] * len(layers)
        assert [layer.merged_adapters for layer in layers] == merged
        assert model.state_dict().keys() == weights.keys()
        for name, tensor in model.state_dict().items():
            assert torch.equal(tensor, weights[name]), name
        assert {name: parameter.requires_grad for name, parameter in model.named_parameters()} == requires_grad

    def test_export_replaces_previously_merged_adapter(self):
        # When calling mere_and_unload with adapter1, we should get back a model with exactly adapter1 merged, even if
        # adapter0 was merged at the time of the call.
        torch.manual_seed(0)
        model = get_peft_model(
            SimpleNet().eval().to(self.torch_device),
            LoraConfig(target_modules=["lin0", "lin1"], init_lora_weights=False),
            adapter_name="adapter0",
            mixed=True,
        )
        model.add_adapter("adapter1", LoHaConfig(target_modules=["lin0"], init_weights=False))
        inputs = torch.randn(2, 10, device=self.torch_device)
        model.eval()
        model.set_adapter(["adapter1"])
        with torch.inference_mode():
            expected = model(inputs)

        model.set_adapter(["adapter0"])
        model.base_model.merge_adapter()
        exported = model.merge_and_unload(adapter_names=["adapter1"])
        assert torch.allclose(exported(inputs), expected, atol=1e-5, rtol=1e-5)
        assert not any(isinstance(layer, BaseTunerLayer) for layer in exported.modules())

    def test_delete_merged_adapter_is_atomic(self):
        model = SimpleNet().eval().to(self.torch_device)
        config0 = LoraConfig(target_modules=["lin0"])
        peft_model = get_peft_model(model, config0, "adapter0", mixed=True)
        config1 = LoHaConfig(target_modules=["lin1"])
        peft_model.add_adapter("adapter1", config1)
        peft_model.set_adapter(["adapter1"])
        peft_model.base_model.merge_adapter(adapter_names=["adapter1"])

        msg = "Cannot delete adapter(s) ['adapter1'] while they are merged. Please unmerge them first."
        with pytest.raises(ValueError, match=re.escape(msg)):
            peft_model.delete_adapter(["adapter0", "adapter1"])

        assert set(peft_model.peft_config) == {"adapter0", "adapter1"}
        available_adapters = set()
        for module in peft_model.modules():
            if isinstance(module, BaseTunerLayer):
                available_adapters.update(module._all_available_adapter_names())
        assert available_adapters == {"adapter0", "adapter1"}

        # "adapter0" is not merged, so deleting it on its own works while "adapter1" stays merged
        peft_model.delete_adapter(["adapter0"])
        assert set(peft_model.peft_config) == {"adapter1"}

        peft_model.base_model.unmerge_adapter()
        peft_model.delete_adapter(["adapter1"])
        assert not peft_model.peft_config

    def test_delete_active_adapter_keeps_remaining_adapter_active(self):
        # Deleting the active LoRA adapter must keep the surviving LoHa adapter active even though it lives on a
        # different layer and is therefore absent from the first tuner layer visited during deletion.
        model = SimpleNet().eval().to(self.torch_device)
        peft_model = get_peft_model(model, LoraConfig(target_modules=["lin0"]), "adapter0", mixed=True)
        peft_model.add_adapter("adapter1", LoHaConfig(target_modules=["lin1"]))
        peft_model.base_model.set_adapter("adapter0")

        peft_model.delete_adapter("adapter0")

        assert set(peft_model.peft_config) == {"adapter1"}
        assert peft_model.active_adapters == ["adapter1"]
        for module in peft_model.modules():
            if isinstance(module, BaseTunerLayer) and "adapter1" in module._all_available_adapter_names():
                assert module.active_adapters == ["adapter1"]

    @parameterized.expand(["modules_to_save", "trainable_tokens"])
    def test_delete_multiple_adapters_removes_every_auxiliary_adapter(self, auxiliary_type):
        # Deleting multiple adapters in one call must remove every auxiliary entry in either input order. Previously,
        # cleanup ran only for the final loop item and left the other adapter's auxiliary entry behind.
        for names in (["adapter0", "adapter1"], ["adapter1", "adapter0"]):
            model = SimpleNet().eval().to(self.torch_device)
            if auxiliary_type == "modules_to_save":
                config0 = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
                config1 = LoHaConfig(target_modules=["lin0"], modules_to_save=["lin1"])
            else:
                model.emb = nn.Embedding(10, 10).to(self.torch_device)
                config0 = LoraConfig(target_modules=["lin0"], trainable_token_indices={"emb": [0, 1]})
                config1 = LoraConfig(target_modules=["lin0"], trainable_token_indices={"emb": [0, 1]})

            peft_model = get_peft_model(model, config0, "adapter0", mixed=True)
            peft_model.add_adapter("adapter1", config1)

            wrappers = [m for m in peft_model.modules() if isinstance(m, AuxiliaryTrainingWrapper)]
            assert wrappers
            assert all(w._all_available_adapter_names() == ["adapter0", "adapter1"] for w in wrappers)

            peft_model.delete_adapter(names)

            assert not peft_model.peft_config
            for wrapper in wrappers:
                assert not wrapper._all_available_adapter_names(), f"leftover after deleting {names}"

    def test_modules_to_save(self):
        model = SimpleNet().eval().to(self.torch_device)
        config0 = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        peft_model = get_peft_model(model, config0, "adapter0", mixed=True)

        # adding a second adapter with same modules_to_save is not allowed
        # TODO: theoretically, we could allow this if it's the same target layer
        config1 = LoHaConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        peft_model.add_adapter("adapter1", config1)
        with pytest.raises(ValueError, match="Only one adapter can be set at a time for ModulesToSaveWrapper"):
            peft_model.set_adapter(["adapter0", "adapter1"])

    def test_unload_modules_to_save_when_active_adapter_does_not_use_it(self):
        # Unloading used to crash when the active adapter did not use modules_to_save on a wrapped module; see
        # TestModulesToSaveUnloadNoActiveAdapter in test_other.py. This covers MixedModel's separate unload path.
        atol = 1e-5
        rtol = 1e-5
        input = torch.arange(90).reshape(9, 10).to(self.torch_device)

        config0 = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        peft_model = self._get_model(SimpleNet, config0, "adapter0")
        torch.manual_seed(1)
        config1 = LoHaConfig(target_modules=["lin0"], init_weights=False)
        peft_model.add_adapter("adapter1", config1)
        peft_model.set_adapter(["adapter1"])

        # modify the modules_to_save copy of adapter0 to ensure that unloading does not use it
        lin1_weight_before = peft_model.base_model.model.lin1.original_module.weight.data.clone()
        peft_model.base_model.model.lin1.modules_to_save["adapter0"].weight.data.fill_(42.0)
        output_peft = peft_model(input)

        model_merged = copy.deepcopy(peft_model).merge_and_unload()
        assert isinstance(model_merged.lin1, nn.Linear)
        assert torch.equal(model_merged.lin1.weight.data, lin1_weight_before)
        output_merged = model_merged(input)
        # merging must reproduce the output of the model with adapter1 active; merging requires a bit higher
        # tolerance, like in _check_merging
        assert torch.allclose(output_peft, output_merged, atol=1e-4, rtol=1e-4)

        model_unloaded = peft_model.unload()
        assert isinstance(model_unloaded.lin1, nn.Linear)
        assert torch.equal(model_unloaded.lin1.weight.data, lin1_weight_before)
        output_unloaded = model_unloaded(input)
        # unloading without merging must restore the base model output
        output_base = self._get_model(SimpleNet)(input)
        assert torch.allclose(output_base, output_unloaded, atol=atol, rtol=rtol)

    def test_get_nb_trainable_parameters(self):
        model = SimpleNet().eval().to(self.torch_device)
        params_base = sum(p.numel() for p in model.parameters())

        config0 = LoraConfig(target_modules=["lin0"])
        peft_model = get_peft_model(model, config0, "adapter0", mixed=True)
        trainable_params0, all_param0 = peft_model.get_nb_trainable_parameters()

        params_lora = sum(p.numel() for n, p in model.named_parameters() if "adapter0" in n)
        assert trainable_params0 == params_lora
        assert all_param0 == (params_base + params_lora)

        config1 = LoHaConfig(target_modules=["lin1"])
        peft_model.add_adapter("adapter1", config1)
        peft_model.set_adapter(["adapter0", "adapter1"])
        params_loha = sum(p.numel() for n, p in model.named_parameters() if "adapter1" in n)
        trainable_params1, all_param1 = peft_model.get_nb_trainable_parameters()
        assert trainable_params1 == (params_lora + params_loha)
        assert all_param1 == ((params_base + params_lora) + params_loha)

        config2 = AdaLoraConfig(target_modules=["lin0", "lin1"], total_step=1)
        peft_model.add_adapter("adapter2", config2)
        peft_model.set_adapter(["adapter0", "adapter1", "adapter2"])
        params_adalora = sum(p.numel() for n, p in model.named_parameters() if "adapter2" in n)
        trainable_params2, all_param2 = peft_model.get_nb_trainable_parameters()
        # remove 2 params because we need to exclude "ranknum" for AdaLora trainable params
        assert trainable_params2 == (((params_lora + params_loha) + params_adalora) - 2)
        assert all_param2 == (((params_base + params_lora) + params_loha) + params_adalora)

    def test_bias_only_honored_for_non_lora_tuner(self):
        # `bias="<prefix>_only"` should be honored for any mixed-compatible tuner, not just LoRA. Previously the
        # mixed model hardcoded `bias == "lora_only"` and raised `ValueError: Requested bias: oft_only, is not
        # implemented.` for e.g. OFT, even though standalone OFT supports `bias="oft_only"`.
        model = SimpleNet().eval().to(self.torch_device)
        config = OFTConfig(target_modules=["lin1"], oft_block_size=8, bias="oft_only")
        peft_model = get_peft_model(model, config, "adapter0", mixed=True)

        trainable_biases = [n for n, p in peft_model.named_parameters() if n.endswith("bias") and p.requires_grad]
        assert trainable_biases, "expected at least one trainable bias with bias='oft_only'"

    def test_incompatible_config_raises(self):
        model = SimpleNet().eval().to(self.torch_device)
        config0 = LoraConfig(target_modules=["lin0"])
        peft_model = get_peft_model(model, config0, "adapter0", mixed=True)

        config1 = PrefixTuningConfig()
        msg = "The provided `peft_type` 'PREFIX_TUNING' is not compatible with the `PeftMixedModel`."
        with pytest.raises(ValueError, match=msg):
            peft_model.add_adapter("adapter1", config1)

    def test_decoder_model(self):
        # test a somewhat realistic model instead of a toy model
        torch.manual_seed(0)

        model_id = "peft-internal-testing/tiny-random-OPTForCausalLM"
        model = AutoModelForCausalLM.from_pretrained(model_id).eval().to(self.torch_device)
        input_ids = torch.tensor([[1, 1, 1], [1, 2, 1]]).to(self.torch_device)
        attention_mask = torch.tensor([[1, 1, 1], [1, 0, 1]]).to(self.torch_device)
        input_dict = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        output_base = model.generate(**input_dict)

        torch.manual_seed(0)
        config0 = LoraConfig(task_type="CAUSAL_LM", init_lora_weights=False)
        peft_model = get_peft_model(model, config0, "adapter0", mixed=True)
        output0 = peft_model.generate(**input_dict)
        assert torch.isfinite(output0).all()
        assert not torch.allclose(output_base, output0)

        torch.manual_seed(1)
        config1 = LoHaConfig(task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"], init_weights=False)
        peft_model.add_adapter("adapter1", config1)
        peft_model.set_adapter(["adapter0", "adapter1"])
        output1 = peft_model.generate(**input_dict)
        assert torch.isfinite(output1).all()
        assert not torch.allclose(output0, output1)

        torch.manual_seed(2)
        config2 = AdaLoraConfig(task_type="CAUSAL_LM", init_lora_weights=False, total_step=1)
        peft_model.add_adapter("adapter2", config2)
        peft_model.set_adapter(["adapter0", "adapter1", "adapter2"])
        output2 = peft_model.generate(**input_dict)
        assert torch.isfinite(output2).all()
        assert not torch.allclose(output1, output2)

        torch.manual_seed(3)
        config3 = LoKrConfig(task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"], init_weights=False)
        peft_model.add_adapter("adapter3", config3)
        peft_model.set_adapter(["adapter0", "adapter1", "adapter2", "adapter3"])
        output3 = peft_model.generate(**input_dict)
        assert torch.isfinite(output3).all()
        assert not torch.allclose(output2, output3)

        torch.manual_seed(4)
        peft_model.set_adapter(["adapter0", "adapter1", "adapter2", "adapter3"])

        with peft_model.disable_adapter():
            output_disabled = peft_model.generate(**input_dict)
        assert torch.isfinite(output_disabled).all()
        assert torch.allclose(output_base, output_disabled)

        model_unloaded = peft_model.merge_and_unload()
        output_unloaded = model_unloaded.generate(**input_dict)
        assert torch.isfinite(output_unloaded).all()

        with tempfile.TemporaryDirectory() as tmp_dir:
            # save adapter0 (use normal PeftModel, because PeftMixedModel does not support saving)
            torch.manual_seed(0)
            model = AutoModelForCausalLM.from_pretrained(model_id).eval().to(self.torch_device)
            torch.manual_seed(0)
            peft_model = get_peft_model(model, config0, "adapter0")
            output0_save = peft_model(**input_dict).logits
            assert torch.isfinite(output0_save).all()
            peft_model.save_pretrained(tmp_dir)

            # save adapter1
            torch.manual_seed(0)
            model = AutoModelForCausalLM.from_pretrained(model_id).eval().to(self.torch_device)
            torch.manual_seed(1)
            peft_model = get_peft_model(model, config1, "adapter1")
            output1_save = peft_model(**input_dict).logits
            assert torch.isfinite(output1_save).all()
            peft_model.save_pretrained(tmp_dir)

            # load adapter0 and adapter1
            model = AutoModelForCausalLM.from_pretrained(model_id).eval().to(self.torch_device)
            peft_model = PeftMixedModel.from_pretrained(model, os.path.join(tmp_dir, "adapter0"), "adapter0")
            peft_model.load_adapter(os.path.join(tmp_dir, "adapter1"), "adapter1")
            peft_model.set_adapter(["adapter0", "adapter1"])
            output01_loaded = peft_model(**input_dict).logits

            atol, rtol = 1e-3, 1e-3
            assert torch.isfinite(output01_loaded).all()
            assert not torch.allclose(output0_save, output01_loaded, atol=atol, rtol=rtol)
            assert not torch.allclose(output1_save, output01_loaded, atol=atol, rtol=rtol)

    def test_merge_and_unload_with_parametrized_weight_raises(self):
        # Mixed models have their own merge_and_unload, which must also check for parametrized tensors before merging.
        config0 = LoraConfig(target_modules=["lin0"], init_lora_weights=False)
        config1 = LoHaConfig(target_modules=["lin0", "lin1"], init_weights=False)
        peft_model = self._get_model(SimpleNet, config0, "adapter0")
        peft_model.add_adapter("adapter1", config1)
        peft_model.set_adapter(["adapter0", "adapter1"])
        torch.nn.utils.parametrizations.weight_norm(peft_model.base_model.model.lin1.get_base_layer())

        with pytest.raises(ValueError, match=r"`lin1\.base_layer\.weight`"):
            peft_model.merge_and_unload()
        assert not any(module.merged for module in peft_model.modules() if isinstance(module, BaseTunerLayer))

        # adapter0 doesn't target lin1, so it can be merged on its own, even while adapter1 is active
        input = torch.arange(90).reshape(9, 10).to(self.torch_device)
        peft_model.set_adapter("adapter0")
        output_adapter0 = peft_model(input)
        peft_model.set_adapter(["adapter0", "adapter1"])
        model_merged = peft_model.merge_and_unload(adapter_names=["adapter0"])
        assert torch.allclose(output_adapter0, model_merged(input), atol=1e-4, rtol=1e-4)


class TestMixedAdapterLoading:
    @pytest.mark.parametrize("is_trainable", [False, True])
    @pytest.mark.parametrize(
        "config",
        [
            LoraConfig(target_modules=["lin0"], init_lora_weights=False),
            LoHaConfig(target_modules=["lin0"], init_weights=False),
            LoKrConfig(target_modules=["lin0"], init_weights=False),
            AdaLoraConfig(target_modules=["lin0"], init_lora_weights=False, total_step=1),
            ShiraConfig(target_modules=["lin0"], r=2, init_weights=False),
            LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"], init_lora_weights=False),
        ],
        ids=["lora", "loha", "lokr", "adalora", "shira", "modules_to_save"],
    )
    def test_from_pretrained_trainability(self, tmp_path, config, is_trainable):
        # Regression for #3823: PeftMixedModel must preserve requires_grad just as PeftModel does.
        base_model = SimpleNet()
        saved_model = get_peft_model(copy.deepcopy(base_model), config)
        saved_model.save_pretrained(tmp_path)

        regular_model = PeftModel.from_pretrained(copy.deepcopy(base_model), tmp_path, is_trainable=is_trainable)
        mixed_model = PeftMixedModel.from_pretrained(copy.deepcopy(base_model), tmp_path, is_trainable=is_trainable)

        expected = {name: param.requires_grad for name, param in regular_model.named_parameters()}
        actual = {name: param.requires_grad for name, param in mixed_model.named_parameters()}
        assert actual == expected
        assert mixed_model.active_adapters == ["default"]
        assert mixed_model.peft_config["default"].inference_mode == (not is_trainable)
        inputs = torch.ones(2, 10)
        torch.testing.assert_close(mixed_model(inputs), regular_model(inputs))

    @pytest.mark.parametrize("first_trainable", [False, True])
    @pytest.mark.parametrize("second_trainable", [False, True])
    @pytest.mark.parametrize("modules_to_save", [None, ["lin1"]])
    @pytest.mark.parametrize("second_config_class", [LoHaConfig, OFTConfig])
    def test_load_adapter_preserves_trainability(
        self, tmp_path, first_trainable, second_trainable, modules_to_save, second_config_class
    ):
        # first_trainable=True leaves the first adapter trainable except for lora_A, frozen below; False freezes it all.
        # second_trainable sets requires_grad for the second adapter, which stays inactive in both cases.
        # Vary modules_to_save and the second adapter type for coverage.
        base_model = SimpleNet()

        first_config = LoraConfig(target_modules=["lin0"], modules_to_save=modules_to_save, init_lora_weights=False)
        first_model = get_peft_model(copy.deepcopy(base_model), first_config)
        first_model.save_pretrained(tmp_path / "first")

        second_config = second_config_class(
            target_modules=["lin0"], modules_to_save=modules_to_save, init_weights=False
        )
        second_model = get_peft_model(copy.deepcopy(base_model), second_config)
        second_model.save_pretrained(tmp_path / "second")

        model = PeftMixedModel.from_pretrained(copy.deepcopy(base_model), tmp_path / "first")
        model.set_adapter("default", inference_mode=not first_trainable)
        # Loading must also preserve a caller's freeze on one parameter of an otherwise trainable adapter.
        model.base_model.model.lin0.lora_A["default"].weight.requires_grad_(False)
        existing = [(param, param.requires_grad) for param in model.parameters()]
        inputs = torch.ones(2, 10)
        expected_output = model(inputs)

        model.load_adapter(tmp_path / "second", "second", is_trainable=second_trainable)

        assert all(param.requires_grad == requires_grad for param, requires_grad in existing)
        second_parameters = [param for name, param in model.named_parameters() if "second" in name.split(".")]
        assert second_parameters
        assert all(param.requires_grad == second_trainable for param in second_parameters)
        assert model.active_adapters == ["default"]
        torch.testing.assert_close(model(inputs), expected_output)
