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
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors import SafetensorError
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import (
    AutoModelForCausalLM,
    AutoModelForQuestionAnswering,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    BertConfig,
    BertForQuestionAnswering,
    BertForSequenceClassification,
    BertForTokenClassification,
    BertModel,
    GPT2Config,
    GPT2LMHeadModel,
    LlavaForConditionalGeneration,
    T5Config,
    T5ForConditionalGeneration,
)

from peft import (
    AdaLoraConfig,
    HiraConfig,
    IA3Config,
    LoHaConfig,
    LoraConfig,
    MultitaskPromptTuningConfig,
    PeftModel,
    PrefixTuningConfig,
    PromptEncoderConfig,
    PromptTuningConfig,
    TrainableTokensConfig,
    VeraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    load_peft_weights,
)
from peft.utils.other import (
    ModulesToSaveWrapper,
    _get_module_names_tied_with_embedding,
    _get_no_split_modules,
    infer_device,
    prepare_model_for_kbit_training,
)

from .testing_utils import hub_online_once


class ModelWithModuleDict(nn.Module):
    def __init__(self):
        super().__init__()
        self.other_layer = nn.Linear(10, 10)
        self.module = nn.ModuleDict({"foo": nn.Linear(10, 10)})

    def forward(self):
        return self.module["foo"](torch.rand(1, 10))


class ModelWithModuleList(nn.Module):
    def __init__(self):
        super().__init__()
        self.other_layer = nn.Linear(10, 10)
        self.module = nn.ModuleList([nn.Linear(10, 10)])

    def forward(self):
        return self.module[0](torch.rand(1, 10))


class ModelWithParameterDict(nn.Module):
    def __init__(self):
        super().__init__()
        self.other_layer = nn.Linear(10, 10)
        self.module = nn.ParameterDict({"foo": nn.Parameter(torch.rand(10, 10))})

    def forward(self):
        return self.module["foo"]


class ModelWithParameterList(nn.Module):
    def __init__(self):
        super().__init__()
        self.other_layer = nn.Linear(10, 10)
        self.module = nn.ParameterList([nn.Parameter(torch.rand(10, 10))])

    def forward(self):
        return self.module[0]


@pytest.mark.parametrize(
    "cls", [ModelWithModuleDict, ModelWithModuleList, ModelWithParameterDict, ModelWithParameterList]
)
def test_modules_to_save_targets_module_dict_raises(cls):
    model = cls()
    peft_config = LoraConfig(
        target_modules=["other_layer"],
        modules_to_save=["module"],
    )
    model()  # sanity check that the model would normally work

    msg = "modules_to_save cannot be applied to modules of type"
    with pytest.raises(TypeError, match=msg):
        get_peft_model(model=model, peft_config=peft_config)


def test_get_peft_model_revision_warning(tmp_path):
    base_model_id = "peft-internal-testing/tiny-random-BertModel"
    base_revision = "v2.0.0"
    base_model = AutoModelForCausalLM.from_pretrained(base_model_id, revision=base_revision).eval()
    lora_config = LoraConfig(revision=base_revision)

    overwrite_revision = "main"
    overwrite_warning = f"peft config has already set base model revision to {base_revision}, overwriting with revision {overwrite_revision}"
    with pytest.warns(UserWarning, match=overwrite_warning):
        _ = get_peft_model(base_model, lora_config, revision=overwrite_revision)


def test_load_multiple_adapters_different_modules_to_save(tmp_path):
    # This tests the error described in #2422 where loading multiple adapters with different modules_to_save
    # attributes fails (due to a regression from #2376).

    model = AutoModelForCausalLM.from_pretrained("peft-internal-testing/tiny-random-LlamaForCausalLM")

    def peft_config(**kwargs):
        return LoraConfig(target_modules="all-linear", **kwargs)

    original_model = copy.deepcopy(model)

    peft_config_0 = peft_config(modules_to_save=["0.post_attention_layernorm"])
    peft_config_1 = peft_config(modules_to_save=["0.post_attention_layernorm"])
    peft_config_2 = peft_config(modules_to_save=["1.post_attention_layernorm"])

    # Save adapter 0, nothing fancy, should be equal to base model weighs
    peft_model = get_peft_model(copy.deepcopy(original_model), peft_config_0)
    peft_model.save_pretrained(tmp_path / "adapter_0")

    # Save adapter 1, modules to save weights are modified randomly, should be unique to adapter 1
    peft_model = get_peft_model(copy.deepcopy(original_model), peft_config_1)
    peft_model.model.model.layers[0].post_attention_layernorm.weight.data = torch.rand_like(
        peft_model.model.model.layers[0].post_attention_layernorm.weight.data
    )
    adapter_1_saved = peft_model.model.model.layers[0].post_attention_layernorm.weight.data.clone()
    peft_model.save_pretrained(tmp_path / "adapter_1")

    # Save adapter 2, modules to save weights are modified randomly, should be unique to adapter 2
    peft_model = get_peft_model(copy.deepcopy(original_model), peft_config_2)
    peft_model.model.model.layers[1].post_attention_layernorm.weight.data = torch.rand_like(
        peft_model.model.model.layers[1].post_attention_layernorm.weight.data
    )
    adapter_2_saved = peft_model.model.model.layers[1].post_attention_layernorm.weight.data.clone()
    peft_model.save_pretrained(tmp_path / "adapter_2")

    del peft_model

    combined_model = PeftModel.from_pretrained(original_model, tmp_path / "adapter_0", adapter_name="adapter_0")
    combined_model.load_adapter(tmp_path / "adapter_1", adapter_name="adapter_1")
    combined_model.load_adapter(tmp_path / "adapter_2", adapter_name="adapter_2")

    # For adapter 0 we expect every mentioned modules to save layer of this test to be equal to the original model
    # since we didn't modify it for adapter 0 and only adapter 0 is active.
    combined_model.set_adapter("adapter_0")
    assert torch.allclose(
        combined_model.model.model.layers[0].post_attention_layernorm.weight,
        original_model.model.layers[0].post_attention_layernorm.weight,
    )
    assert torch.allclose(
        combined_model.model.model.layers[1].post_attention_layernorm.weight,
        original_model.model.layers[1].post_attention_layernorm.weight,
    )

    # For adapter 1 we expect that the modified module to save 0.post_attention_layernorm is modified, the other
    # module to save layers mentioned above should be untouched.
    combined_model.set_adapter("adapter_1")
    assert torch.allclose(
        combined_model.model.model.layers[0].post_attention_layernorm.weight,
        adapter_1_saved,
    )
    assert torch.allclose(
        combined_model.model.model.layers[1].post_attention_layernorm.weight,
        original_model.model.layers[1].post_attention_layernorm.weight,
    )

    # For adapter 2 we expect its module to save layer (1.post_attention_layernorm) to be modified but the other
    # module to save weights should be kept original.
    combined_model.set_adapter("adapter_2")
    assert torch.allclose(
        combined_model.model.model.layers[0].post_attention_layernorm.weight,
        original_model.model.layers[0].post_attention_layernorm.weight,
    )
    assert torch.allclose(
        combined_model.model.model.layers[1].post_attention_layernorm.weight,
        adapter_2_saved,
    )


class TestModulesToSaveAttributeAccess:
    """Test attribute access on the ModulesToSaveWrapper class.

    When we have modules_to_save, the original module is wrapped. As long as only forward was called on this wrapped
    module, we were good. However, if, for instance, model parameters were directly accessed by another module, this
    would typically fail, as the wrapper does not have this attribute. We had special properties for weight and bias,
    but this is not enough. Therefore, attribute access is now transiently delegated to the active adapter (or original
    module, if the adapter is disabled).

    For one example, see #2099.

    """

    @pytest.fixture
    def mlp(self):
        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin0 = nn.Linear(1, 2)
                self.lin1 = nn.Linear(3, 4)

        return MLP()

    def test_transient_attribute_access_default_adapter(self, mlp):
        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        model = get_peft_model(mlp, config)
        assert model.lin1.weight is model.lin1.modules_to_save["default"].weight
        assert model.lin1.bias is model.lin1.modules_to_save["default"].bias

    def test_transient_attribute_access_non_default_adapter(self, mlp):
        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        model = get_peft_model(mlp, config)
        model.add_adapter("other", config)

        # at this point, default is still active
        assert model.lin1.weight is model.lin1.modules_to_save["default"].weight
        assert model.lin1.bias is model.lin1.modules_to_save["default"].bias
        assert model.lin1.weight is not model.lin1.modules_to_save["other"].weight
        assert model.lin1.bias is not model.lin1.modules_to_save["other"].bias

        model.set_adapter("other")
        assert model.lin1.weight is not model.lin1.modules_to_save["default"].weight
        assert model.lin1.bias is not model.lin1.modules_to_save["default"].bias
        assert model.lin1.weight is model.lin1.modules_to_save["other"].weight
        assert model.lin1.bias is model.lin1.modules_to_save["other"].bias

    def test_transient_attribute_access_disabled_adapter(self, mlp):
        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        model = get_peft_model(mlp, config)

        # at this point, default is still active
        assert model.lin1.weight is model.lin1.modules_to_save["default"].weight
        assert model.lin1.bias is model.lin1.modules_to_save["default"].bias
        assert model.lin1.weight is not model.lin1.original_module.weight
        assert model.lin1.bias is not model.lin1.original_module.bias

        with model.disable_adapter():
            assert model.lin1.weight is not model.lin1.modules_to_save["default"].weight
            assert model.lin1.bias is not model.lin1.modules_to_save["default"].bias
            assert model.lin1.weight is model.lin1.original_module.weight
            assert model.lin1.bias is model.lin1.original_module.bias

    def test_transient_attribute_access_uninitialized_adapter(self, mlp):
        # ensure that there is no weird infinite recursion when accessing a non-existing attribute on the class itself
        with pytest.raises(AttributeError, match="has no attribute 'original_module'"):
            ModulesToSaveWrapper.original_module

    def test_transient_attribute_access_attr_does_not_exist_on_modules_to_save(self, mlp):
        # ensure that there is no weird infinite recursion when accessing a non-existing attribute on the
        # ModelToSaveWrapper instance
        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        model = get_peft_model(mlp, config)

        with pytest.raises(AttributeError, match="has no attribute 'foo'"):
            model.lin1.foo

    def test_transient_attribute_access_attr_does_not_exist_on_original_module(self, mlp):
        # ensure that there is no weird infinite recursion when accessing a non-existing attribute on the
        # original module of the ModelToSaveWrapper instance
        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        model = get_peft_model(mlp, config)

        with pytest.raises(AttributeError, match="has no attribute 'foo'"):
            with model.disable_adapter():
                model.lin1.foo

    def test_transient_attribute_access_non_existing_adapter(self, mlp):
        # This should normally never happen, as the active adapter should always exist, but it's a failsafe
        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        model = get_peft_model(mlp, config)
        model.base_model.model.lin1._active_adapter = "does-not-exist"
        with pytest.raises(AttributeError, match="has no attribute 'weight'"):
            model.lin1.weight


class TestModulesToSaveKwargsOnlyForward:
    """Regression test for #3191: modules listed in `modules_to_save` whose parent calls them with keyword arguments
    only (e.g. Gemma's `vision_tower(pixel_values=...)`) used to crash with `TypeError: forward() missing 1 required
    positional argument: 'x'` because the wrapper required a positional first arg. The wrapper now forwards `*args,
    **kwargs` as-is.
    """

    @pytest.fixture
    def model(self):
        class KwargsOnly(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(8, 8)

            def forward(self, *, pixel_values):
                return self.lin(pixel_values)

        class Outer(nn.Module):
            def __init__(self):
                super().__init__()
                self.trunk = nn.Linear(8, 8)
                self.vision = KwargsOnly()

            def forward(self, x):
                return self.vision(pixel_values=self.trunk(x))

        return Outer()

    def test_kwargs_only_forward_active_adapter(self, model):
        config = LoraConfig(target_modules=["trunk"], modules_to_save=["vision"])
        peft_model = get_peft_model(model, config)
        # would previously raise TypeError about missing positional 'x'
        out = peft_model(torch.randn(2, 8))
        assert out.shape == (2, 8)

    def test_kwargs_only_forward_disabled_adapter(self, model):
        config = LoraConfig(target_modules=["trunk"], modules_to_save=["vision"])
        peft_model = get_peft_model(model, config)
        with peft_model.disable_adapter():
            out = peft_model(torch.randn(2, 8))
        assert out.shape == (2, 8)

    def test_kwargs_only_forward_multi_adapter(self, model):
        config = LoraConfig(target_modules=["trunk"], modules_to_save=["vision"])
        peft_model = get_peft_model(model, config)
        peft_model.add_adapter("other", config)
        peft_model.set_adapter("other")
        out = peft_model(torch.randn(2, 8))
        assert out.shape == (2, 8)


class TestModulesToSaveUnloadNoActiveAdapter:
    """Regression test for unloading when a ModulesToSaveWrapper has no active adapter.

    When the model's active adapter does not use modules_to_save on a given module (e.g. adapter "other" below), the
    wrapper's list of active adapters is empty. Unloading used to crash with `TypeError: unhashable type: 'list'`
    because the empty list was used to index the ModuleDict of saved modules. Instead, unloading should restore the
    original module, which is also what forward uses when no adapter is active on the wrapper.
    """

    @pytest.fixture
    def mlp(self):
        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin0 = nn.Linear(8, 8)
                self.lin1 = nn.Linear(8, 8)

            def forward(self, x):
                return self.lin1(self.lin0(x))

        torch.manual_seed(0)
        return MLP()

    @pytest.mark.parametrize("unload_method", ["unload", "merge_and_unload"])
    def test_unload_with_inactive_modules_to_save(self, mlp, unload_method):
        x = torch.randn(4, 8)
        out_base = mlp(x)
        lin1_weight_before = mlp.lin1.weight.data.clone()

        # adapter "default" uses modules_to_save for lin1 but adapter "other", which is active, does not
        config_default = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        model = get_peft_model(mlp, config_default)
        config_other = LoraConfig(target_modules=["lin0"], init_lora_weights=False)
        model.add_adapter("other", config_other)
        model.set_adapter("other")

        # modify the modules_to_save copy of adapter "default" to ensure that unloading does not use it
        model.base_model.model.lin1.modules_to_save["default"].weight.data.fill_(42.0)
        out_peft = model(x)

        unloaded = getattr(model, unload_method)()

        assert isinstance(unloaded.lin1, nn.Linear)
        # the original module is restored, not the modules_to_save copy of the inactive adapter "default"
        assert torch.equal(unloaded.lin1.weight.data, lin1_weight_before)

        out_unloaded = unloaded(x)
        if unload_method == "merge_and_unload":
            # merging must reproduce the output of the model with adapter "other" active
            assert torch.allclose(out_unloaded, out_peft, atol=1e-6, rtol=1e-6)
        else:
            # unloading without merging must restore the base model output
            assert torch.allclose(out_unloaded, out_base, atol=1e-6, rtol=1e-6)


class TestModulesToSaveUnloadCompositeModule:
    """Test unloading a modules_to_save module that is a composite module without a weight attribute.

    For all PEFT methods that rely on BaseTuner._replace_module (i.e. all except a few like LoRA), unloading used to
    raise an AttributeError for such modules, e.g. RobertaClassificationHead.
    """

    @pytest.fixture
    def model(self):
        class Head(nn.Module):
            # composite module without a weight attribute
            def __init__(self):
                super().__init__()
                self.dense = nn.Linear(8, 8)
                self.out_proj = nn.Linear(8, 2)

            def forward(self, x):
                return self.out_proj(self.dense(x))

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin0 = nn.Linear(8, 8)
                self.head = Head()

            def forward(self, x):
                return self.head(self.lin0(x))

        torch.manual_seed(0)
        return Model()

    # The bug was in BaseTuner._replace_module, which is shared by all PEFT methods that don't override it, so checking
    # a few of them is enough. LoRA, AdaLoRA, and HiRA override it, therefore they are checked explicitly.
    @pytest.mark.parametrize(
        "config_cls, config_kwargs",
        [
            (LoHaConfig, {}),
            (IA3Config, {"feedforward_modules": []}),
            (VeraConfig, {}),
            (LoraConfig, {}),
            (AdaLoraConfig, {"total_step": 1}),
            (HiraConfig, {}),
        ],
    )
    @pytest.mark.parametrize("unload_method", ["unload", "merge_and_unload"])
    def test_unload_composite_modules_to_save(self, model, config_cls, config_kwargs, unload_method):
        x = torch.randn(4, 8)
        out_base = model(x)
        original_head = model.head
        # default init, i.e. the PEFT method is a no-op
        config = config_cls(target_modules=["lin0"], modules_to_save=["head"], **config_kwargs)
        peft_model = get_peft_model(model, config).eval()

        # change the modules_to_save copy of the head so that it produces a different output
        trained_head = peft_model.base_model.model.head.modules_to_save["default"]
        with torch.no_grad():
            trained_head.out_proj.bias.add_(1.0)
        out_peft = peft_model(x)

        unloaded = getattr(peft_model, unload_method)()
        out_unloaded = unloaded(x)

        if unload_method == "unload":
            # the base model is restored
            assert unloaded.head is original_head
            assert torch.allclose(out_unloaded, out_base, atol=1e-6, rtol=1e-6)
        else:
            # the trained copy of the head is kept
            assert unloaded.head is trained_head
            assert torch.allclose(out_unloaded, out_peft, atol=1e-6, rtol=1e-6)
            assert not torch.allclose(out_unloaded, out_base, atol=1e-6, rtol=1e-6)


class TestModulesToSaveUnloadOriginalModule:
    """Test that unload() restores the original modules_to_save module, while merge_and_unload() keeps the trained
    copy."""

    @pytest.fixture
    def mlp(self):
        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin0 = nn.Linear(8, 8)
                self.lin1 = nn.Linear(8, 8)

            def forward(self, x):
                return self.lin1(self.lin0(x))

        torch.manual_seed(0)
        return MLP()

    @pytest.fixture
    def model_with_embedding(self):
        class ModelWithEmbedding(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(10, 8)
                self.lin0 = nn.Linear(8, 8)

            def forward(self, x):
                return self.lin0(self.emb(x))

        torch.manual_seed(0)
        return ModelWithEmbedding()

    # It is sufficient to test LoHa because all PEFT methods share the same code path. Exceptions are LoRA, AdaLoRA, and
    # HiRA, which override BaseTuner._replace_module and are thus tested explicitly.
    @pytest.mark.parametrize(
        "config_cls, config_kwargs",
        [(LoHaConfig, {}), (LoraConfig, {}), (AdaLoraConfig, {"total_step": 1}), (HiraConfig, {})],
    )
    @pytest.mark.parametrize("unload_method", ["unload", "merge_and_unload"])
    def test_unload_modules_to_save(self, mlp, config_cls, config_kwargs, unload_method):
        x = torch.randn(4, 8)
        out_base = mlp(x)
        original_lin1 = mlp.lin1
        # default init, i.e. the PEFT method is a no-op
        config = config_cls(target_modules=["lin0"], modules_to_save=["lin1"], **config_kwargs)
        model = get_peft_model(mlp, config).eval()

        # change the modules_to_save copy so that it produces a different output
        trained_lin1 = model.base_model.model.lin1.modules_to_save["default"]
        trained_lin1.weight.data.fill_(55.5)
        out_peft = model(x)

        unloaded = getattr(model, unload_method)()
        out_unloaded = unloaded(x)

        if unload_method == "unload":
            # the base model is restored
            assert unloaded.lin1 is original_lin1
            assert not (unloaded.lin1.weight == 55.5).any()
            assert torch.allclose(out_unloaded, out_base, atol=1e-6, rtol=1e-6)
        else:
            # the trained copy is kept
            assert unloaded.lin1 is trained_lin1
            assert torch.allclose(out_unloaded, out_peft, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize(
        "active_adapter, adapter_names",
        [
            ("default", ["other"]),
            ("default", []),
            ("other", ["other", "default"]),
        ],
    )
    def test_merge_modules_to_save_partial_selection(self, mlp, active_adapter, adapter_names):
        # Only "default" has a saved lin1 copy. Export must follow adapter_names rather than the active adapter:
        # ["other"] and [] restore the original lin1, while ["other", "default"] retains the saved copy.
        x = torch.randn(4, 8)
        original_lin1 = mlp.lin1
        model = get_peft_model(mlp, LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])).eval()
        model.add_adapter("other", LoraConfig(target_modules=["lin0"]))
        saved_lin1 = model.base_model.model.lin1.modules_to_save["default"]
        saved_lin1.reset_parameters()

        expected_module = saved_lin1 if "default" in adapter_names else original_lin1
        # Both backbone adapters are no-ops, so only the selected saved module affects the expected output.
        expected = expected_module(model.base_model.model.lin0(x))
        model.set_adapter(active_adapter)

        merged = model.merge_and_unload(adapter_names=adapter_names)

        assert merged.lin1 is expected_module
        torch.testing.assert_close(merged(x), expected)

    def test_merge_modules_to_save_ambiguous_selection_leaves_model_unchanged(self, mlp):
        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"], init_lora_weights=False)
        other_config = copy.deepcopy(config)
        model = get_peft_model(mlp, config).eval()
        model.add_adapter("other", other_config)
        state_dict = {key: value.clone() for key, value in model.state_dict().items()}

        with pytest.raises(ValueError, match="Only one adapter"):
            model.merge_and_unload(adapter_names=["default", "other"])

        assert model.state_dict().keys() == state_dict.keys()
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, state_dict[key])

    # Trainable tokens are used either alongside LoRA via trainable_token_indices, or as a standalone PEFT method
    @pytest.mark.parametrize(
        "config_cls, config_kwargs",
        [
            (LoraConfig, {"target_modules": ["lin0"], "trainable_token_indices": {"emb": [0, 1]}}),
            (TrainableTokensConfig, {"target_modules": ["emb"], "token_indices": [0, 1]}),
        ],
    )
    @pytest.mark.parametrize("unload_method", ["unload", "merge_and_unload"])
    def test_unload_trainable_tokens(self, model_with_embedding, config_cls, config_kwargs, unload_method):
        x = torch.arange(10).unsqueeze(0)
        out_base = model_with_embedding(x)
        emb_weight = model_with_embedding.emb.weight.detach().clone()
        config = config_cls(**config_kwargs)
        model = get_peft_model(model_with_embedding, config).eval()

        # change the trainable tokens so that they produce a different output
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "trainable_tokens_delta" in name:
                    param.add_(1.0)
        out_peft = model(x)

        unloaded = getattr(model, unload_method)()
        out_unloaded = unloaded(x)

        assert isinstance(unloaded.emb, nn.Embedding)
        if unload_method == "unload":
            # the base model is restored
            assert torch.equal(unloaded.emb.weight, emb_weight)
            assert torch.allclose(out_unloaded, out_base, atol=1e-6, rtol=1e-6)
        else:
            # the trained tokens are merged
            assert torch.allclose(out_unloaded, out_peft, atol=1e-6, rtol=1e-6)
            assert not torch.allclose(out_unloaded, out_base, atol=1e-6, rtol=1e-6)


class TestModulesToSaveNameSubstringBug:
    """Test a bug that could occur with multiple modules to save where one adapter's name is a substring of another
    adapter's name.

    This bug was the result of an error in the logic of modifying the state_dict for modules_to_save in
    set_peft_model_state_dict. The error in the logic was that it was checked if an entry from modules_to_save (a set
    of strings) is a substring of a key of the state_dict. If it was, a new name was assigned to that key in the
    state_dict, which would allow to load the weight later.

    The issue that stems from the substring check occurs if there are multiple modules_to_save, and one of them has a
    name that is a substring of another. So e.g. if one is named "classifier" and the other is named "classifier2",
    there could be a false match.


    This bug was reported in #2289.

    """

    def get_model(self):
        class MyModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(5, 4)
                # important: "classifier" is a substring of "classifier2", "classifier3", "classifier4"
                self.classifier = nn.Linear(4, 2)
                self.classifier2 = nn.Linear(4, 2)
                self.classifier3 = nn.Linear(4, 2)
                self.classifier4 = nn.Linear(4, 2)

            def forward(self, x):
                x = self.lin(x)
                return self.classifier(x) + self.classifier2(x) + self.classifier3(x) + self.classifier4(x)

        torch.manual_seed(0)
        return MyModule()

    @pytest.fixture
    def path_merged_and_unmerged(self, tmp_path):
        # Create 2 checkpoints:
        # 1. merged: the model after calling merge_and_unload
        # 2. unmerged: the PEFT model saved without calling merge_and_unload
        path = tmp_path / "model.pt"

        lora_config = LoraConfig(
            target_modules=["lin"],
            # important: "classifier" is a substring of "classifier2", "classifier3", "classifier4"
            modules_to_save=["classifier", "classifier2", "classifier3", "classifier4"],
        )
        model = get_peft_model(self.get_model(), lora_config)
        # mock training
        for _ in range(5):
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
            output = model(torch.randn(10, 5))
            loss = output.sum()
            loss.backward()
            optimizer.step()

        # save the peft model without merging
        path_unmerged = tmp_path / "unmerged"
        model.save_pretrained(path_unmerged)

        # merge the model and save state_dict
        path_merged = tmp_path / "merged"
        merged = model.merge_and_unload()
        state_dict = merged.state_dict()
        torch.save(state_dict, path_merged)

        return path_merged, path_unmerged

    def test_load_merged_and_unmerged_same_weights(self, path_merged_and_unmerged):
        # Note that this test is quasi flaky, it has a 1 in 4 chance of passing even without the bugfix. It passes when
        # "classifier" happens to be the last element of the set model.modules_to_save. The order of the set is random.
        # It is not possible just run this test multiple times to minimize the probability of this happening, because
        # within the same process, the hash order is consistent. With the bug fix, this doesn't matter, as the test will
        # always pass, but if there is a regression, there is a 1 in 4 chance of not catching it. Since the CI runs many
        # tests, it is overall very unlikely that none will catch it though. If you see this test failing in CI, thus be
        # aware that some of the passing tests may just pass owing to randomness.
        path_merged, path_unmerged = path_merged_and_unmerged

        # load the merged model directly
        state_dict = torch.load(path_merged, weights_only=True)
        model = self.get_model()
        model.load_state_dict(state_dict)
        sd_merged = model.state_dict()
        del model

        # load the unmerged model and merge it
        unmerged = PeftModel.from_pretrained(self.get_model(), path_unmerged)
        sd_unmerged = unmerged.merge_and_unload().state_dict()

        assert sd_merged.keys() == sd_unmerged.keys()
        for key in sd_merged.keys():
            param_merged = sd_merged[key]
            param_unmerged = sd_unmerged[key]
            assert torch.allclose(param_merged, param_unmerged)


class TestAuxiliaryTrainingWrapperParamsOnlyStateDict:
    """Saving with a state_dict that only contains parameters, e.g. one built from gathered FSDP2 DTensors via
    named_parameters().

    ModulesToSaveWrapper used to raise a bare KeyError when the modules_to_save module has a persistent buffer, since
    the buffer is part of the module's state_dict but not of the passed dict. The buffer is not sharded, so it is taken
    from the module itself. A missing parameter cannot be recovered that way and should raise an informative error.

    This bug was reported in #3805.
    """

    def get_model(self):
        class Router(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(4, 8))
                # persistent buffer, like the score correction bias of an MoE router
                self.register_buffer("e_score_correction_bias", torch.zeros(4))

            def forward(self, x):
                return x @ self.weight.T + self.e_score_correction_bias

        class MyModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(10, 8)
                self.proj = nn.Linear(8, 8)
                self.router = Router()

            def forward(self, x):
                return self.router(self.proj(self.emb(x)))

        torch.manual_seed(0)
        return MyModule()

    def get_peft_model(self):
        config = LoraConfig(
            target_modules=["proj"],
            modules_to_save=["router"],
            trainable_token_indices={"emb": [0]},
            init_lora_weights=False,
        )
        model = get_peft_model(self.get_model(), config)
        # use a non-default buffer value to check that the actual value is saved and loaded
        model.base_model.model.router.modules_to_save["default"].e_score_correction_bias.fill_(3.0)
        return model

    def test_params_only_state_dict_includes_buffer(self):
        model = self.get_peft_model()
        sd_full = get_peft_model_state_dict(model)
        sd_params_only = get_peft_model_state_dict(model, state_dict=dict(model.named_parameters()))

        buffer_key = "base_model.model.router.e_score_correction_bias"
        assert buffer_key in sd_params_only
        assert sd_full.keys() == sd_params_only.keys()
        for key in sd_full:
            assert torch.equal(sd_full[key], sd_params_only[key])

    def test_params_only_save_and_load_restores_buffer(self, tmp_path):
        model = self.get_peft_model()
        x = torch.arange(4).unsqueeze(0)
        output_before = model(x)
        model.save_pretrained(tmp_path, state_dict=dict(model.named_parameters()))

        loaded = PeftModel.from_pretrained(self.get_model(), tmp_path)
        buffer = loaded.base_model.model.router.modules_to_save["default"].e_score_correction_bias
        assert torch.equal(buffer, torch.full((4,), 3.0))
        assert torch.allclose(loaded(x), output_before)

    def test_modules_to_save_missing_parameter_raises(self):
        model = self.get_peft_model()
        state_dict = dict(model.named_parameters())
        del state_dict["base_model.model.router.modules_to_save.default.weight"]

        msg = "Expected key 'modules_to_save.default.weight' of modules_to_save adapter 'default'"
        with pytest.raises(KeyError, match=msg):
            get_peft_model_state_dict(model, state_dict=state_dict)

    def test_trainable_tokens_missing_parameter_raises(self):
        model = self.get_peft_model()
        state_dict = dict(model.named_parameters())
        del state_dict["base_model.model.emb.token_adapter.trainable_tokens_delta.default"]

        msg = "Expected key 'token_adapter.trainable_tokens_delta.default' of trainable tokens adapter 'default'"
        with pytest.raises(KeyError, match=msg):
            get_peft_model_state_dict(model, state_dict=state_dict)

    def test_params_only_state_dict_includes_buffer_registered_under_two_names(self):
        # See PR #3816 review: a buffer that is the same tensor registered under two submodule paths (aliased)
        # must be recognized under both, module.named_buffers() de-duplicates by tensor identity by default and
        # would silently drop the second path, wrongly leaving it out of buffer_names.
        class AliasedRouter(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(4, 8))
                self.head_a = nn.Module()
                self.head_b = nn.Module()
                bias = torch.zeros(4)
                self.head_a.register_buffer("bias", bias)
                self.head_b.register_buffer("bias", bias)  # same tensor, second registration path

            def forward(self, x):
                return x @ self.weight.T + self.head_a.bias

        class MyModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(8, 8)
                self.router = AliasedRouter()

            def forward(self, x):
                return self.router(self.proj(x))

        torch.manual_seed(0)
        model = get_peft_model(
            MyModule(), LoraConfig(target_modules=["proj"], modules_to_save=["router"], init_lora_weights=False)
        )
        sd_full = get_peft_model_state_dict(model)
        sd_params_only = get_peft_model_state_dict(model, state_dict=dict(model.named_parameters()))

        assert "base_model.model.router.head_a.bias" in sd_params_only
        assert "base_model.model.router.head_b.bias" in sd_params_only
        assert sd_full.keys() == sd_params_only.keys()


class TestTargetingAuxiliaryTrainingWrapper:
    """AuxiliaryTrainingWrapper such as ModulesToSaveWrapper and TrainableTokensWrapper are
    in general not to be targeted by PEFT methods such as adapters. For example, a ModulesToSaveWrapper's children
    modules should not be targeted by `LoraConfig(target_modules='all-linear')`, among other things.
    """

    @pytest.fixture
    def plain_model_cls(self):
        class PlainModel(nn.Module):
            def __init__(self, i, o):
                super().__init__()
                self.layer1 = nn.Linear(i, o)

            def forward(self, x):
                return self.layer1(x)

        return PlainModel

    @pytest.fixture
    def nested_model_cls(self, plain_model_cls):
        class NestedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer1 = nn.Linear(10, 20)
                self.layer2 = nn.Linear(20, 5)
                self.layer3 = plain_model_cls(5, 10)

            def forward(self, x):
                x = self.layer1(x)
                x = self.layer2(x)
                x = self.layer3(x)
                return x

        return NestedModel

    def test_nested_ignores_modules_to_save(self, nested_model_cls, plain_model_cls):
        # Make sure that `target_modules` is not targeting the nested modules of a module marked as module to save.
        model = nested_model_cls()
        config = LoraConfig(
            target_modules=["layer1"],
            modules_to_save=["layer3"],
        )

        peft_model = get_peft_model(model, config)
        assert isinstance(peft_model.model.layer3.modules_to_save.default, plain_model_cls)

    def test_targeting_module_to_save_raises(self, nested_model_cls):
        model = nested_model_cls()
        config = LoraConfig(
            target_modules=["layer1"],
            modules_to_save=["layer1"],
        )
        msg = "No modules were targeted for adaptation. This might be caused by a combination"
        with pytest.raises(ValueError, match=msg):
            get_peft_model(model, config)

    def test_modules_to_save_targets_tuner_layer_raises(self):
        # See e.g. issue 2027 and 2477
        # Prevent users from (accidentally) targeting the same layer both with a tuner and modules_to_save. Normally, PEFT
        # will not target the same layer with both a tuner and ModulesToSaveWrapper. However, if modules_to_save is
        # automatically inferred, e.g. when using AutoModelForSequenceClassification, the ModulesToSaveWrapper is applied ex
        # post, which can lead to the double wrapping.
        model_id = "peft-internal-testing/tiny-random-OPTForCausalLM"
        model = AutoModelForSequenceClassification.from_pretrained(model_id)

        # Note: target_modules="all-linear" would also work and is closer to the original issue, but let's explicitly target
        # "score" here in case that "all-linear" will be fixed to no longer target the score layer.
        peft_config = LoraConfig(target_modules=["score"], task_type="SEQ_CLS")

        # Since the `score` layer is in `model.modules_to_save` it should be ignored when targeted,
        # therefore the layer should not be adapted.
        msg = "No modules were targeted for adaptation. This might be caused by a combination"
        with pytest.raises(ValueError, match=msg) as e:
            get_peft_model(model, peft_config)

    def test_targeting_trainable_tokens_raises(self):
        model_id = "peft-internal-testing/tiny-random-OPTForCausalLM"
        model = AutoModelForSequenceClassification.from_pretrained(model_id)

        peft_config = LoraConfig(target_modules=["embed_tokens"], task_type="SEQ_CLS", trainable_token_indices=[0, 1])

        # While this message might not be the most helpful message, at least it is not silently failing
        msg = "trainable_token_indices cannot be applied to modules of type <class 'peft.tuners.lora.layer.Embedding'>"
        with pytest.raises(TypeError, match=msg) as e:
            get_peft_model(model, peft_config)


class TestAdapterTargeting:
    """Make sure that already existing adapters cannot be targeted to avoid conflicts."""

    @pytest.fixture
    def base_model_cls(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.l1 = torch.nn.Linear(10, 20)
                self.l2 = torch.nn.Conv2d(1, 1, 2)

            def forward(self, x):
                return self.l2(self.l1(x))

        return M

    @pytest.mark.parametrize(
        "config_cls, config_kwargs",
        [
            (LoraConfig, {"target_modules": "l1.*"}),
            (LoraConfig, {"target_modules": "l2.*"}),
            (VeraConfig, {"target_modules": "l1.*"}),
            (VeraConfig, {"target_modules": "(l1|vera_A).*"}),  # also target the shared layer
        ],
    )
    def test_self_targeting_is_ignored(self, base_model_cls, config_cls, config_kwargs):
        base_model = base_model_cls()
        config1 = config_cls(**config_kwargs)
        config2 = config_cls(**config_kwargs)

        adapter1_name = "ADAPTER_1_512858"  # sufficiently unique names to make reliable testing easier
        adapter2_name = "ADAPTER_2_845781"

        peft_model = get_peft_model(base_model, config1, adapter_name=adapter1_name)
        state_dict_keys_1 = peft_model.state_dict().keys()

        peft_model.add_adapter(adapter2_name, config2)
        state_dict_keys_2 = peft_model.state_dict().keys()

        # Ideally there should be no new modules targeted beyond existing ModuleDicts. Therefore the keys
        # of the new state dict should only differ after the adapter name portion of the keys - not before.
        # Expected:
        # - a.b.<adapter_name_1>.xyz
        # - a.b.<adapter_name_2>.xyz
        # We're not expecting this to happen and test against it:
        # - a.b.<adapter_name_1>.xyz
        # - a.<adapter_name_2>.xyz
        def remove_adapter_portion(adapter_name, key):
            if key.endswith(f".{adapter_name}"):
                return key.removesuffix(f".{adapter_name}")
            return key.split(f".{adapter_name}.")[0]

        adapter_invariant_keys1 = {remove_adapter_portion(adapter1_name, key) for key in state_dict_keys_1}
        adapter_invariant_keys2 = {
            remove_adapter_portion(adapter2_name, remove_adapter_portion(adapter1_name, key))
            for key in state_dict_keys_2
        }

        assert adapter_invariant_keys1 == adapter_invariant_keys2


class TestGetNoSplitModules:
    # Ensure that children are considered when determining _no_split_modules
    # see https://github.com/huggingface/transformers/pull/38141

    def test_get_no_split_modules_simple(self):
        # choose a model where recursively visiting children is *not* required
        model_id = "peft-internal-testing/opt-125m"
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id)
        assert list(model._no_split_modules) == ["OPTDecoderLayer"]
        no_split_modules = _get_no_split_modules(model)
        assert no_split_modules == {"OPTDecoderLayer"}

    def test_get_no_split_modules_recursive(self):
        # choose a model where recursively visiting children is required
        model_id = "hf-internal-testing/tiny-random-LlavaForConditionalGeneration"
        model = LlavaForConditionalGeneration.from_pretrained(model_id)

        assert _get_no_split_modules(model) == {
            "CLIPEncoderLayer",
            "CLIPTextEmbeddings",
            "CLIPVisionEmbeddings",
            "LlamaDecoderLayer",
        }


class TestGetModuleNamesTiedWithEmbedding:
    # TODO remove mapping when transformers <5 is not supported anymore as it is the default
    # from there on. also remove the 'list' tied weights type
    model_tied_weights_mapping = {
        "peft-internal-testing/tiny-random-BertModel": {
            "cls.predictions.decoder.weight": "bert.embeddings.word_embeddings.weight",
            "cls.predictions.decoder.bias": "bert.embeddings.word_embeddings.bias",
        },
        "peft-internal-testing/opt-125m": {
            "lm_head.weight": "model.decoder.embed_tokens.weight",
        },
        "peft-internal-testing/tiny-random-t5": {
            "lm_head.weight": "shared.weight",
            "encoder.embed_tokens.weight": "shared.weight",
            "decoder.embed_tokens.weight": "shared.weight",
        },
    }

    model_ids = [
        "peft-internal-testing/opt-125m",
        "peft-internal-testing/tiny-random-BertModel",
        "peft-internal-testing/tiny-random-t5",
    ]

    @contextmanager
    def patch_model(self, model_id, tied_weights_type):
        with hub_online_once(model_id):
            if "t5" in model_id:
                model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
            else:
                model = AutoModelForCausalLM.from_pretrained(model_id)

            tied_weights_keys = list(self.model_tied_weights_mapping[model_id].keys())
            expected_module_names = sorted({k.rpartition(".")[0] for k in tied_weights_keys})

            if tied_weights_type == "list":
                # for transformers >=5 this tests compatibility with transformers <5
                with patch.object(model, "_tied_weights_keys", list(tied_weights_keys)):
                    yield model, expected_module_names

            elif tied_weights_type == "mapping":
                # for transformers <5 this tests compatibility with transformers >=5
                mapping = self.model_tied_weights_mapping[model_id]

                with patch.object(model, "_tied_weights_keys", mapping):
                    yield model, expected_module_names

            else:
                raise RuntimeError("Invalid fixture request")

    @pytest.mark.parametrize("tied_weights_type", ["list", "mapping"])
    @pytest.mark.parametrize("model_id", model_ids)
    def test_get_modules_tied_to_embedding(self, model_id, tied_weights_type):
        with self.patch_model(model_id, tied_weights_type) as (model, expected):
            if tied_weights_type == "mapping":
                assert isinstance(model._tied_weights_keys, dict)

            # transformers defines the bias as tied even if it doesn't exist, filter out in that case
            if not hasattr(model.get_input_embeddings(), "bias"):
                expected = list(filter(lambda k: "bias" not in k, expected))

            modules = _get_module_names_tied_with_embedding(model)

            assert expected == modules

    @pytest.mark.parametrize("tied_weights_type", ["list", "mapping"])
    @pytest.mark.parametrize("model_id", model_ids)
    def test_get_modules_tied_to_embedding_peft(self, model_id, tied_weights_type):
        with self.patch_model(model_id, tied_weights_type) as (model, expected):
            if tied_weights_type == "mapping":
                assert isinstance(model._tied_weights_keys, dict)

            # transformers defines the bias as tied even if it doesn't exist, filter out in that case
            if not hasattr(model.get_input_embeddings(), "bias"):
                expected = list(filter(lambda k: "bias" not in k, expected))

            peft_model = get_peft_model(model, LoraConfig())

            modules = peft_model._get_module_names_tied_with_embedding()

            assert expected == modules

    @pytest.mark.parametrize("tied_weights_type", ["list", "mapping"])
    @pytest.mark.parametrize("model_id", model_ids)
    def test_get_modules_tied_returns_empty_when_tying_disabled(self, model_id, tied_weights_type):
        # When tie_word_embeddings=False, no tied modules should be reported even if _tied_weights_keys exists
        # Linked to origin issue #2944
        with self.patch_model(model_id, tied_weights_type) as (model, _):
            # Model has _tied_weights_keys (architectural capability) but tying is disabled
            model.config.tie_word_embeddings = False

            modules = _get_module_names_tied_with_embedding(model)
            assert modules == []


class TestPrepareModelForKbitTraining:
    """CPU tests for prepare_model_for_kbit_training.

    GPU tests for this function (issue #3265 memory fix) live in test_common_gpu.py.
    """

    @pytest.fixture
    def fp16_model(self):
        model = nn.Sequential(
            nn.Linear(64, 64),
            nn.Linear(64, 64),
            nn.Linear(64, 32),
        ).to(torch.float16)
        model.is_loaded_in_8bit = True
        return model

    def test_fp32_cast(self, fp16_model):
        # all non-Params4bit fp16/bf16 params become fp32 after the call
        for param in fp16_model.parameters():
            assert param.dtype == torch.float16

        prepare_model_for_kbit_training(fp16_model, use_gradient_checkpointing=False)

        for param in fp16_model.parameters():
            if param.__class__.__name__ != "Params4bit":
                assert param.dtype == torch.float32

    def test_auto_clear_cache_default(self, fp16_model):
        # auto_clear_cache=True (default): empty_cache() is called after the fp32 casts
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.empty_cache") as mock_empty_cache,
        ):
            prepare_model_for_kbit_training(fp16_model, use_gradient_checkpointing=False)
        mock_empty_cache.assert_called_once()

    def test_auto_clear_cache_disabled(self, fp16_model):
        # auto_clear_cache=False: empty_cache() is never called
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.empty_cache") as mock_empty_cache,
        ):
            prepare_model_for_kbit_training(fp16_model, use_gradient_checkpointing=False, auto_clear_cache=False)
        mock_empty_cache.assert_not_called()

    def test_gradient_checkpointing_defaults_to_non_reentrant(self):
        # We want the default to be use_reentrant=False
        model_id = "peft-internal-testing/tiny-random-LlamaForCausalLM"
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id)

        with patch("transformers.modeling_utils.checkpoint", wraps=checkpoint) as mock_checkpoint:
            # Exercise k-bit checkpointing setup without requiring a quantization backend.
            with patch.object(model, "is_loaded_in_4bit", True, create=True):
                prepare_model_for_kbit_training(model)
            model = get_peft_model(model, LoraConfig())
            model.train()
            model(input_ids=torch.tensor([[1, 2, 3]]), use_cache=False)

        assert mock_checkpoint.call_count == 2  # 2 layers
        assert all(call.kwargs.get("use_reentrant") is False for call in mock_checkpoint.call_args_list)


# The task-type subclasses that add their head to modules_to_save. One tiny BERT checkpoint covers all three, since the
# auto classes build the matching head from the same config.
TASK_TYPE_CASES = [
    ("SEQ_CLS", AutoModelForSequenceClassification, ["classifier", "score", "pre_classifier"]),
    ("TOKEN_CLS", AutoModelForTokenClassification, ["classifier", "score", "pre_classifier"]),
    ("QUESTION_ANS", AutoModelForQuestionAnswering, ["qa_outputs"]),
]
TASK_TYPE_MODEL_ID = "peft-internal-testing/tiny-random-BertForSequenceClassification"


class TestTaskTypeModulesToSave:
    """Reusing one config must not mutate the caller's list or accumulate the head names in modules_to_save."""

    def get_model(self, auto_cls):
        with hub_online_once(TASK_TYPE_MODEL_ID):
            return auto_cls.from_pretrained(TASK_TYPE_MODEL_ID)

    @pytest.mark.parametrize("task_type, auto_cls, head_names", TASK_TYPE_CASES)
    def test_reusing_config_across_models(self, task_type, auto_cls, head_names):
        # e.g. the same config in every fold of a cross-validation loop
        user_list = ["my_head"]
        config = LoraConfig(task_type=task_type, target_modules=["query", "value"], modules_to_save=user_list)
        models = [get_peft_model(self.get_model(auto_cls), config) for _ in range(3)]

        assert user_list == ["my_head"]
        for model in models:
            assert model.peft_config["default"].modules_to_save == ["my_head"] + head_names

    @pytest.mark.parametrize("task_type, auto_cls, head_names", TASK_TYPE_CASES)
    def test_reusing_config_in_add_adapter(self, task_type, auto_cls, head_names):
        user_list = ["my_head"]
        config = LoraConfig(task_type=task_type, target_modules=["query", "value"], modules_to_save=user_list)
        model = get_peft_model(self.get_model(auto_cls), config)
        model.add_adapter("other", config)

        assert user_list == ["my_head"]
        assert model.peft_config["other"].modules_to_save == ["my_head"] + head_names


class TestInferDevice:
    """Verify `infer_device` checks `torch.accelerator` backends (such as `torch_tpu`) before CPU fallback."""

    def test_infer_device_torch_accelerator_tpu(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        if hasattr(torch.backends, "mps"):
            monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        monkeypatch.setattr("peft.utils.other.mlu_available", False)
        monkeypatch.setattr("peft.utils.other.is_xpu_available", lambda: False)
        monkeypatch.setattr("peft.utils.other.is_npu_available", lambda: False)

        class _FakeAccelerator:
            @staticmethod
            def is_available():
                return True

            @staticmethod
            def current_accelerator():
                return SimpleNamespace(type="tpu")

        monkeypatch.setattr(torch, "accelerator", _FakeAccelerator, raising=False)
        assert infer_device() == "tpu"

        monkeypatch.setattr(_FakeAccelerator, "is_available", staticmethod(lambda: False))
        assert infer_device() == "cpu"

    def test_load_adapter_when_torch_accelerator_is_a_device_safetensors_cannot_load_to(self, monkeypatch, tmp_path):
        # Out-of-tree accelerators, such as torch_neuronx ("neuron") or torch_tpu ("tpu"), are found through
        # `torch.accelerator`, but safetensors only loads to the device types it knows and raises for others. The
        # adapter should still load, and the weights should end up on the device of the model. "privateuseone" stands
        # in for such a backend: torch accepts it as a device type without the backend being installed.
        torch.manual_seed(0)
        config = LoraConfig(target_modules=["other_layer"], init_lora_weights=False)
        model = get_peft_model(ModelWithModuleDict(), config)
        model.save_pretrained(tmp_path)

        monkeypatch.setattr("peft.peft_model.infer_device", lambda: "privateuseone")
        loaded = PeftModel.from_pretrained(ModelWithModuleDict(), tmp_path)

        expected = get_peft_model_state_dict(model)
        actual = get_peft_model_state_dict(loaded)
        assert expected.keys() == actual.keys()
        for key, value in expected.items():
            assert actual[key].device.type == "cpu"
            assert torch.allclose(actual[key], value)

    @pytest.mark.parametrize(
        "error",
        [
            SafetensorError("Error while deserializing header: header too large"),
            RuntimeError("PyTorch is not linked with support for this device"),
        ],
    )
    def test_load_peft_weights_raises_errors_other_than_an_invalid_device(self, monkeypatch, tmp_path, error):
        # `load_peft_weights` retries on CPU only when safetensors raises "device <device> is invalid", which it does
        # for device types it doesn't support. Any other error, e.g. from a corrupt file or from torch when the backend
        # is not linked, must be raised instead of being hidden by loading to CPU.
        get_peft_model(ModelWithModuleDict(), LoraConfig(target_modules=["other_layer"])).save_pretrained(tmp_path)
        devices = []

        def safe_load_file(filename, device):
            devices.append(device)
            raise error

        monkeypatch.setattr("peft.utils.save_and_load.safe_load_file", safe_load_file)
        with pytest.raises(type(error), match=str(error)):
            load_peft_weights(str(tmp_path), device="cuda")
        assert devices == ["cuda"]


class TestPromptLearningTaskIdsAndDisableAdapter:
    """Regression tests for #4309: prompt learning task_ids forwarding and disable_adapter() across task types."""

    torch_device = infer_device()

    def _bert_config(self, **kwargs):
        return BertConfig(
            vocab_size=100,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=37,
            **kwargs,
        )

    def test_feature_extraction_multitask_prompt_tuning_forwards_task_ids(self):
        torch.manual_seed(0)
        base_model = BertModel(self._bert_config()).eval().to(self.torch_device)
        config = MultitaskPromptTuningConfig(task_type="FEATURE_EXTRACTION", num_virtual_tokens=4, num_tasks=2)
        model = get_peft_model(base_model, config).eval().to(self.torch_device)
        # Perturb task-specific weights so task 0 and task 1 produce distinct outputs
        with torch.no_grad():
            model.prompt_encoder["default"].prefix_task_cols.normal_(std=1.0)
            model.prompt_encoder["default"].prefix_task_rows.normal_(std=1.0)

        input_ids = torch.randint(5, 100, (2, 10), device=self.torch_device)
        with torch.inference_mode():
            out_0 = model(input_ids=input_ids, task_ids=torch.tensor([0, 0], device=self.torch_device))
            out_1 = model(input_ids=input_ids, task_ids=torch.tensor([1, 1], device=self.torch_device))
        assert out_0.last_hidden_state.shape == (2, 14, 32)
        assert not torch.allclose(out_0.last_hidden_state, out_1.last_hidden_state)

    @pytest.mark.parametrize(
        "task_type,model_cls,config_kwargs,output_attr",
        [
            ("SEQ_CLS", BertForSequenceClassification, {"num_labels": 3}, "logits"),
            ("TOKEN_CLS", BertForTokenClassification, {"num_labels": 3}, "logits"),
            ("QUESTION_ANS", BertForQuestionAnswering, {}, "start_logits"),
            ("FEATURE_EXTRACTION", BertModel, {}, "pooler_output"),
        ],
    )
    @pytest.mark.parametrize(
        "peft_cls,extra_kwargs",
        [
            (PromptTuningConfig, {}),
            (PromptEncoderConfig, {"encoder_hidden_size": 32}),
            (PrefixTuningConfig, {}),
        ],
    )
    def test_disable_adapter_encoder_tasks_and_modules_to_save(
        self, task_type, model_cls, config_kwargs, output_attr, peft_cls, extra_kwargs
    ):
        torch.manual_seed(0)
        base_model = model_cls(self._bert_config(**config_kwargs)).eval().to(self.torch_device)
        input_ids = torch.randint(5, 100, (2, 8), device=self.torch_device)

        with torch.inference_mode():
            base_out = getattr(base_model(input_ids=input_ids), output_attr)

        peft_config = peft_cls(task_type=task_type, num_virtual_tokens=4, **extra_kwargs)
        if task_type == "FEATURE_EXTRACTION":
            peft_config.modules_to_save = ["pooler"]
        model = get_peft_model(base_model, peft_config).eval().to(self.torch_device)

        # Perturb both prompt encoder and modules_to_save adapter copies so neither matches base weights
        with torch.no_grad():
            for p in model.prompt_encoder.parameters():
                p.add_(0.5)
            for m in model.modules():
                if isinstance(m, ModulesToSaveWrapper):
                    for p in m.modules_to_save["default"].parameters():
                        p.add_(1.0)

        with torch.inference_mode():
            peft_out = getattr(model(input_ids=input_ids), output_attr)
            if peft_out.shape == base_out.shape:
                assert not torch.allclose(peft_out, base_out)

            with model.disable_adapter():
                disabled_out = getattr(model(input_ids=input_ids), output_attr)
            assert torch.allclose(disabled_out, base_out, atol=1e-6, rtol=1e-6)

            restored_out = getattr(model(input_ids=input_ids), output_attr)
            assert torch.allclose(restored_out, peft_out, atol=1e-6, rtol=1e-6)

        assert "forward" not in model.__dict__

    @pytest.mark.parametrize(
        "peft_cls,extra_kwargs",
        [
            (PromptTuningConfig, {}),
            (PromptEncoderConfig, {"encoder_hidden_size": 32}),
            (MultitaskPromptTuningConfig, {"num_tasks": 2}),
            (PrefixTuningConfig, {}),
        ],
    )
    def test_disable_adapter_seq2seq_generate_and_modules_to_save(self, peft_cls, extra_kwargs):
        torch.manual_seed(0)
        cfg = T5Config(
            vocab_size=100,
            d_model=32,
            d_kv=16,
            d_ff=64,
            num_layers=2,
            num_heads=2,
            decoder_start_token_id=0,
            tie_word_embeddings=False,
        )
        base_model = T5ForConditionalGeneration(cfg).eval().to(self.torch_device)
        input_ids = torch.randint(5, 100, (2, 6), device=self.torch_device)

        with torch.inference_mode():
            base_scores = base_model.generate(
                input_ids=input_ids, max_new_tokens=1, return_dict_in_generate=True, output_scores=True
            ).scores[0]

        peft_config = peft_cls(
            task_type="SEQ_2_SEQ_LM", num_virtual_tokens=4, modules_to_save=["lm_head"], **extra_kwargs
        )
        model = get_peft_model(base_model, peft_config).eval().to(self.torch_device)
        with torch.no_grad():
            for p in model.prompt_encoder.parameters():
                p.add_(1.0)
            for p in model.base_model.lm_head.modules_to_save["default"].parameters():
                p.add_(1.0)

        gen_kwargs = {
            "input_ids": input_ids,
            "max_new_tokens": 1,
            "return_dict_in_generate": True,
            "output_scores": True,
        }
        peft_gen_kwargs = dict(gen_kwargs)
        if peft_cls is MultitaskPromptTuningConfig:
            peft_gen_kwargs["task_ids"] = torch.tensor([0, 1], device=self.torch_device)

        with torch.inference_mode():
            peft_scores = model.generate(**peft_gen_kwargs).scores[0]
            assert not torch.allclose(peft_scores, base_scores)

            with model.disable_adapter():
                disabled_scores = model.generate(**gen_kwargs).scores[0]
            assert torch.allclose(disabled_scores, base_scores, atol=1e-6, rtol=1e-6)

            restored_scores = model.generate(**peft_gen_kwargs).scores[0]
            assert torch.allclose(restored_scores, peft_scores, atol=1e-6, rtol=1e-6)

        assert "forward" not in model.__dict__
        assert "generate" not in model.__dict__
        assert "prepare_inputs_for_generation" not in model.__dict__

    def test_disable_adapter_causal_lm_modules_to_save_and_nesting(self):
        torch.manual_seed(0)
        cfg = GPT2Config(
            vocab_size=100, n_embd=32, n_layer=2, n_head=4, bos_token_id=0, eos_token_id=0, tie_word_embeddings=False
        )
        base_model = GPT2LMHeadModel(cfg).eval().to(self.torch_device)
        input_ids = torch.randint(5, 100, (2, 6), device=self.torch_device)

        with torch.inference_mode():
            base_logits = base_model(input_ids=input_ids).logits

        peft_config = PromptTuningConfig(task_type="CAUSAL_LM", num_virtual_tokens=4, modules_to_save=["lm_head"])
        model = get_peft_model(base_model, peft_config).eval().to(self.torch_device)
        with torch.no_grad():
            for p in model.prompt_encoder.parameters():
                p.add_(1.0)
            for p in model.base_model.lm_head.modules_to_save["default"].parameters():
                p.add_(1.0)

        with torch.inference_mode():
            peft_logits = model(input_ids=input_ids).logits

            # Nested disable_adapter must keep adapters disabled until outer context exits
            with model.disable_adapter():
                assert model._adapters_disabled
                assert model.base_model.lm_head.disable_adapters
                with model.disable_adapter():
                    inner_logits = model(input_ids=input_ids).logits
                    assert torch.allclose(inner_logits, base_logits, atol=1e-6, rtol=1e-6)
                assert model._adapters_disabled
                assert model.base_model.lm_head.disable_adapters
                outer_logits = model(input_ids=input_ids).logits
                assert torch.allclose(outer_logits, base_logits, atol=1e-6, rtol=1e-6)

            # Exception cleanup must restore full adapter state
            def _raise_inside_disable():
                with model.disable_adapter():
                    raise RuntimeError("boom")

            with pytest.raises(RuntimeError, match="boom"):
                _raise_inside_disable()

            assert not model._adapters_disabled
            assert not model.base_model.lm_head.disable_adapters
            restored_logits = model(input_ids=input_ids).logits
            assert torch.allclose(restored_logits, peft_logits, atol=1e-6, rtol=1e-6)
