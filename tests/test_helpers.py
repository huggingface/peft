# Copyright 2024-present the HuggingFace Inc. team.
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


import platform
from copy import deepcopy

import pytest
import torch
from diffusers import StableDiffusionPipeline
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from peft import LoraConfig, PromptTuningConfig, get_peft_model
from peft.helpers import (
    DoraCaching,
    MontecloraTrainerMixin,
    check_if_peft_model,
    create_dummy_lora_config,
    disable_input_dtype_casting,
    rescale_adapter_scale,
)
from peft.tuners.lora.config import MontecloraConfig
from peft.tuners.lora.layer import LoraLayer
from peft.tuners.lora.monteclora import MontecloraSampler
from peft.utils import infer_device
from peft.utils.hotswap import hotswap_adapter, prepare_model_for_compiled_hotswap

from .testing_utils import hub_online_once


class TestCheckIsPeftModel:
    def test_valid_hub_model(self):
        result = check_if_peft_model("peft-internal-testing/gpt2-lora-random")
        assert result is True

    def test_invalid_hub_model(self):
        result = check_if_peft_model("gpt2")
        assert result is False

    def test_nonexisting_hub_model(self):
        result = check_if_peft_model("peft-internal-testing/non-existing-model")
        assert result is False

    def test_local_model_valid(self, tmp_path):
        with hub_online_once("gpt2"):
            model = AutoModelForCausalLM.from_pretrained("gpt2")
        config = LoraConfig()
        model = get_peft_model(model, config)
        model.save_pretrained(tmp_path / "peft-gpt2-valid")
        result = check_if_peft_model(tmp_path / "peft-gpt2-valid")
        assert result is True

    def test_local_model_invalid(self, tmp_path):
        with hub_online_once("gpt2"):
            model = AutoModelForCausalLM.from_pretrained("gpt2")
        model.save_pretrained(tmp_path / "peft-gpt2-invalid")
        result = check_if_peft_model(tmp_path / "peft-gpt2-invalid")
        assert result is False

    def test_local_model_broken_config(self, tmp_path):
        with open(tmp_path / "adapter_config.json", "w") as f:
            f.write('{"foo": "bar"}')

        result = check_if_peft_model(tmp_path)
        assert result is False

    def test_local_model_non_default_name(self, tmp_path):
        with hub_online_once("gpt2"):
            model = AutoModelForCausalLM.from_pretrained("gpt2")
        config = LoraConfig()
        model = get_peft_model(model, config, adapter_name="other")
        model.save_pretrained(tmp_path / "peft-gpt2-other")

        # no default adapter here
        result = check_if_peft_model(tmp_path / "peft-gpt2-other")
        assert result is False

        # with adapter name
        result = check_if_peft_model(tmp_path / "peft-gpt2-other" / "other")
        assert result is True


class TestScalingAdapters:
    @pytest.fixture(scope="class")
    def tokenizer(self):
        with hub_online_once("peft-internal-testing/opt-125m_tokenizer"):
            return AutoTokenizer.from_pretrained("peft-internal-testing/opt-125m")

    def get_scale_from_modules(self, model):
        layer_to_scale_map = {}
        for name, module in model.named_modules():
            if isinstance(module, LoraLayer):
                layer_to_scale_map[name] = module.scaling

        return layer_to_scale_map

    def test_rescale_adapter_scale(self, tokenizer):
        with hub_online_once("peft-internal-testing/opt-125m"):
            model = AutoModelForCausalLM.from_pretrained("peft-internal-testing/opt-125m")
        lora_config = LoraConfig(
            r=4,
            lora_alpha=4,
            target_modules=["k_proj", "v_proj"],
            lora_dropout=0.1,
            bias="none",
            init_lora_weights=False,
        )

        model = get_peft_model(model, lora_config)
        model.eval()
        inputs = tokenizer("hello world", return_tensors="pt")

        with torch.no_grad():
            logits_before_scaling = model(**inputs).logits

        scales_before_scaling = self.get_scale_from_modules(model)

        with rescale_adapter_scale(model=model, multiplier=0.5):
            scales_during_scaling = self.get_scale_from_modules(model)
            for key in scales_before_scaling.keys():
                assert scales_before_scaling[key] != scales_during_scaling[key]

            with torch.no_grad():
                logits_during_scaling = model(**inputs).logits

            assert not torch.allclose(logits_before_scaling, logits_during_scaling)

        scales_after_scaling = self.get_scale_from_modules(model)
        for key in scales_before_scaling.keys():
            assert scales_before_scaling[key] == scales_after_scaling[key]

        with torch.no_grad():
            logits_after_scaling = model(**inputs).logits

        assert torch.allclose(logits_before_scaling, logits_after_scaling)

    def test_wrong_scaling_datatype(self):
        with hub_online_once("peft-internal-testing/opt-125m"):
            model = AutoModelForCausalLM.from_pretrained("peft-internal-testing/opt-125m")
        lora_config = LoraConfig(
            r=4,
            lora_alpha=4,
            target_modules=["k_proj", "v_proj"],
            lora_dropout=0.1,
            bias="none",
            init_lora_weights=False,
        )

        model = get_peft_model(model, lora_config)

        # we expect a type error here because of wrong datatype of multiplier
        multiplier = "a"
        with pytest.raises(TypeError, match=f"Argument multiplier should be of type float, got {type(multiplier)}"):
            with rescale_adapter_scale(model=model, multiplier=multiplier):
                pass

    def test_not_lora_model(self):
        with hub_online_once("peft-internal-testing/opt-125m"):
            model = AutoModelForCausalLM.from_pretrained("peft-internal-testing/opt-125m")

        # we expect a value error here because the model
        # does not have lora layers
        with pytest.raises(ValueError, match="scaling is only supported for models with `LoraLayer`s"):
            with rescale_adapter_scale(model=model, multiplier=0.5):
                pass

    def test_scaling_set_to_zero(self, tokenizer):
        with hub_online_once("peft-internal-testing/opt-125m"):
            base_model = AutoModelForCausalLM.from_pretrained("peft-internal-testing/opt-125m")
        inputs = tokenizer("hello world", return_tensors="pt")

        base_model.eval()

        with torch.no_grad():
            logits_base_model = base_model(**inputs).logits

        lora_config = LoraConfig(
            r=4,
            lora_alpha=4,
            target_modules=["k_proj", "v_proj"],
            lora_dropout=0.1,
            bias="none",
            init_lora_weights=False,
        )
        lora_model = get_peft_model(base_model, lora_config)
        lora_model.eval()

        with rescale_adapter_scale(model=lora_model, multiplier=0.0):
            with torch.no_grad():
                logits_lora_model = lora_model(**inputs).logits

        assert torch.allclose(logits_base_model, logits_lora_model)

    def test_diffusers_pipeline(self):
        model_id = "hf-internal-testing/tiny-sd-pipe"
        pipeline = StableDiffusionPipeline.from_pretrained(model_id)

        text_encoder_kwargs = {
            "r": 8,
            "lora_alpha": 32,
            "target_modules": ["k_proj", "q_proj", "v_proj", "out_proj", "fc1", "fc2"],
            "lora_dropout": 0.0,
            "bias": "none",
        }
        unet_kwargs = {
            "r": 8,
            "lora_alpha": 32,
            "target_modules": ["proj_in", "proj_out", "to_k", "to_q", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2"],
            "lora_dropout": 0.0,
            "bias": "none",
        }

        # Instantiate text_encoder adapter
        config_text_encoder = LoraConfig(**text_encoder_kwargs)
        pipeline.text_encoder = get_peft_model(pipeline.text_encoder, config_text_encoder)

        # Instantiate unet adapter
        config_unet = LoraConfig(**unet_kwargs)
        pipeline.unet = get_peft_model(pipeline.unet, config_unet)

        text_scales_before_scaling = self.get_scale_from_modules(pipeline.text_encoder)
        unet_scales_before_scaling = self.get_scale_from_modules(pipeline.unet)

        with (
            rescale_adapter_scale(model=pipeline.text_encoder, multiplier=0.5),
            rescale_adapter_scale(model=pipeline.unet, multiplier=0.5),
        ):
            text_scales_during_scaling = self.get_scale_from_modules(pipeline.text_encoder)
            unet_scales_during_scaling = self.get_scale_from_modules(pipeline.unet)
            for key in text_scales_before_scaling.keys():
                assert text_scales_before_scaling[key] != text_scales_during_scaling[key]
            for key in unet_scales_before_scaling.keys():
                assert unet_scales_before_scaling[key] != unet_scales_during_scaling[key]

        text_scales_fter_scaling = self.get_scale_from_modules(pipeline.text_encoder)
        unet_scales_after_scaling = self.get_scale_from_modules(pipeline.unet)
        for key in text_scales_before_scaling.keys():
            assert text_scales_before_scaling[key] == text_scales_fter_scaling[key]
        for key in unet_scales_before_scaling.keys():
            assert unet_scales_before_scaling[key] == unet_scales_after_scaling[key]

    def test_transformers_pipeline(self, tmp_path, tokenizer):
        # this uses a transformers model that loads the adapter directly
        model_id = "peft-internal-testing/opt-125m"
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id)
        config = LoraConfig(init_lora_weights=False)
        model = get_peft_model(model, config)
        model.save_pretrained(tmp_path / "opt-lora")
        del model

        # load directly into transformers model
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id)
        model.load_adapter(tmp_path / "opt-lora")

        inputs = tokenizer("hello world", return_tensors="pt")

        model = model.eval()

        with torch.no_grad():
            logits_before_scaling = model(**inputs).logits
        scales_before_scaling = self.get_scale_from_modules(model)

        with rescale_adapter_scale(model=model, multiplier=0.5):
            scales_during_scaling = self.get_scale_from_modules(model)
            for key in scales_before_scaling.keys():
                assert scales_before_scaling[key] != scales_during_scaling[key]
            with torch.no_grad():
                logits_during_scaling = model(**inputs).logits
            assert not torch.allclose(logits_before_scaling, logits_during_scaling)
        scales_after_scaling = self.get_scale_from_modules(model)

        for key in scales_before_scaling.keys():
            assert scales_before_scaling[key] == scales_after_scaling[key]

        with torch.no_grad():
            logits_after_scaling = model(**inputs).logits

        assert torch.allclose(logits_before_scaling, logits_after_scaling)

    def test_multi_adapters(self, tokenizer):
        with hub_online_once("peft-internal-testing/opt-125m"):
            model = AutoModelForCausalLM.from_pretrained("peft-internal-testing/opt-125m")
        lora_config = LoraConfig(
            r=4,
            lora_alpha=4,
            target_modules=["k_proj", "v_proj"],
            lora_dropout=0.1,
            bias="none",
            init_lora_weights=False,
        )
        model = get_peft_model(model, lora_config)
        inputs = tokenizer("hello world", return_tensors="pt")

        # add another adapter and activate it
        model.add_adapter("other", lora_config)
        model.set_adapter("other")

        scales_before_scaling = self.get_scale_from_modules(model)
        model.eval()
        with torch.no_grad():
            logits_before = model(**inputs).logits

        with rescale_adapter_scale(model=model, multiplier=0.5):
            scales_during_scaling = self.get_scale_from_modules(model)
            for key in scales_before_scaling.keys():
                assert scales_before_scaling[key] != scales_during_scaling[key]

            with torch.no_grad():
                logits_during = model(**inputs).logits

            assert not torch.allclose(logits_before, logits_during)

        scales_after_scaling = self.get_scale_from_modules(model)
        for key in scales_before_scaling.keys():
            assert scales_before_scaling[key] == scales_after_scaling[key]

        with torch.no_grad():
            logits_after = model(**inputs).logits

        assert torch.allclose(logits_before, logits_after)

    def test_rank_alpha_pattern(self, tokenizer):
        with hub_online_once("peft-internal-testing/opt-125m"):
            model = AutoModelForCausalLM.from_pretrained("peft-internal-testing/opt-125m")
        lora_config = LoraConfig(
            r=4,
            lora_alpha=4,
            target_modules=["k_proj", "v_proj"],
            lora_dropout=0.1,
            bias="none",
            init_lora_weights=False,
            rank_pattern={"k_proj": 2},
            alpha_pattern={"k_proj": 8},
        )

        model = get_peft_model(model, lora_config)
        model.eval()
        inputs = tokenizer("hello world", return_tensors="pt")

        with torch.no_grad():
            logits_before_scaling = model(**inputs).logits

        scales_before_scaling = self.get_scale_from_modules(model)

        with rescale_adapter_scale(model=model, multiplier=0.5):
            scales_during_scaling = self.get_scale_from_modules(model)
            for key in scales_before_scaling.keys():
                assert scales_before_scaling[key] != scales_during_scaling[key]

            with torch.no_grad():
                logits_during_scaling = model(**inputs).logits

            assert not torch.allclose(logits_before_scaling, logits_during_scaling)

        scales_after_scaling = self.get_scale_from_modules(model)
        for key in scales_before_scaling.keys():
            assert scales_before_scaling[key] == scales_after_scaling[key]

        with torch.no_grad():
            logits_after_scaling = model(**inputs).logits

        assert torch.allclose(logits_before_scaling, logits_after_scaling)

    def test_merging_adapter(self, tokenizer):
        with hub_online_once("peft-internal-testing/opt-125m"):
            model = AutoModelForCausalLM.from_pretrained("peft-internal-testing/opt-125m")
        lora_config = LoraConfig(
            r=4,
            lora_alpha=4,
            target_modules=["k_proj", "v_proj"],
            lora_dropout=0.1,
            bias="none",
            init_lora_weights=False,
        )

        model = get_peft_model(model, lora_config)
        model.eval()
        inputs = tokenizer("hello world", return_tensors="pt")

        with rescale_adapter_scale(model=model, multiplier=0.5):
            with torch.no_grad():
                logits_unmerged_scaling = model(**inputs).logits
            model = model.merge_and_unload()

        with torch.no_grad():
            logits_merged_scaling = model(**inputs).logits

        assert torch.allclose(logits_merged_scaling, logits_unmerged_scaling, atol=1e-4, rtol=1e-4)


class TestDisableInputDtypeCasting:
    """Test the context manager `disable_input_dtype_casting` that temporarily disables input dtype casting
    in the model.

    The test works as follows:

    We create a simple MLP and convert it to a PeftModel. The model dtype is set to float16. Then a pre-foward hook is
    added that casts the model parameters to float32. Moreover, a post-forward hook is added that casts the weights
    back to float16. The input dtype is float32.

    Without the disable_input_dtype_casting context, what would happen is that PEFT detects that the input dtype is
    float32 but the weight dtype is float16, so it casts the input to float16. Then the pre-forward hook casts the
    weight to float32, which results in a RuntimeError.

    With the disable_input_dtype_casting context, the input dtype is left as float32 and there is no error. We also add
    a hook to record the dtype of the result from the LoraLayer to ensure that it is indeed float32.

    """

    device = infer_device()
    dtype_record = []

    @torch.no_grad()
    def cast_params_to_fp32_pre_hook(self, module, input):
        for param in module.parameters(recurse=False):
            param.data = param.data.float()
        return input

    @torch.no_grad()
    def cast_params_to_fp16_hook(self, module, input, output):
        for param in module.parameters(recurse=False):
            param.data = param.data.half()
        return output

    def record_dtype_hook(self, module, input, output):
        self.dtype_record.append(output[0].dtype)

    @pytest.fixture
    def inputs(self):
        return torch.randn(4, 10, device=self.device, dtype=torch.float32)

    @pytest.fixture
    def base_model(self):
        class MLP(nn.Module):
            def __init__(self, bias=True):
                super().__init__()
                self.lin0 = nn.Linear(10, 20, bias=bias)
                self.lin1 = nn.Linear(20, 2, bias=bias)
                self.sm = nn.LogSoftmax(dim=-1)

            def forward(self, X):
                X = self.lin0(X)
                X = self.lin1(X)
                X = self.sm(X)
                return X

        return MLP()

    @pytest.fixture
    def model(self, base_model):
        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        model = get_peft_model(base_model, config).to(device=self.device, dtype=torch.float16)
        # Register hooks on the submodule that holds parameters
        for module in model.modules():
            if sum(p.numel() for p in module.parameters()) > 0:
                module.register_forward_pre_hook(self.cast_params_to_fp32_pre_hook)
                module.register_forward_hook(self.cast_params_to_fp16_hook)
            if isinstance(module, LoraLayer):
                module.register_forward_hook(self.record_dtype_hook)
        return model

    def test_disable_input_dtype_casting_active(self, model, inputs):
        self.dtype_record.clear()
        with disable_input_dtype_casting(model, active=True):
            model(inputs)
        assert self.dtype_record == [torch.float32]

    def test_no_disable_input_dtype_casting(self, model, inputs):
        msg = r"expected m.*1 and m.*2 to have the same dtype"
        with pytest.raises(RuntimeError, match=msg):
            model(inputs)

    def test_disable_input_dtype_casting_inactive(self, model, inputs):
        msg = r"expected m.*1 and m.*2 to have the same dtype"
        with pytest.raises(RuntimeError, match=msg):
            with disable_input_dtype_casting(model, active=False):
                model(inputs)

    def test_disable_input_dtype_casting_inactive_after_existing_context(self, model, inputs):
        # this is to ensure that when the context is left, we return to the previous behavior
        with disable_input_dtype_casting(model, active=True):
            model(inputs)

        # after the context exited, we're back to the error
        msg = r"expected m.*1 and m.*2 to have the same dtype"
        with pytest.raises(RuntimeError, match=msg):
            model(inputs)


class TestDoraCaching:
    # Check that DoRA caching works (same results with and without caching, cache is filled/cleared). Note that this test
    # does not check the actual runtime benefit of caching, because this could be flaky and measuring it reliably and in
    # realistic conditions is expensive. Run examples/dora_finetuning/dora-caching.py instead to measure this.
    device = infer_device()

    @pytest.fixture(autouse=True)
    def disable_dora_caching(self):
        # auto-fixture to ensure that no test accidentally permanently enables DoRA caching
        DoraCaching()(enabled=False)

    def get_caches(self, model):
        # utility function to collect all the caches in the model
        caches = []
        for module in model.modules():
            if hasattr(module, "_dora_cache"):
                caches.append(module._dora_cache)
        return caches

    def get_output(self, model, inputs):
        output = model(inputs)
        if hasattr(output, "logits"):
            return output.logits
        return output

    def test_dora_caching_linear(self):
        # ensure that the results don't change due to caching
        inputs = torch.arange(10).view(1, -1).to(self.device)
        model_id = "peft-internal-testing/tiny-random-LlamaForCausalLM"
        config = LoraConfig(init_lora_weights=False, use_dora=True)
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id).to(self.device)
            self.check_dora_caching(model, config, inputs)

    def test_dora_caching_embedding(self):
        # ensure that the results don't change due to caching
        inputs = torch.arange(10).view(1, -1).to(self.device)
        model_id = "peft-internal-testing/tiny-random-LlamaForCausalLM"
        config = LoraConfig(init_lora_weights=False, use_dora=True, target_modules=["model.embed_tokens"])
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id).to(self.device)
            self.check_dora_caching(model, config, inputs)

    def test_dora_caching_conv(self):
        # ensure that the results don't change due to caching
        # note: don't use something like small resnet, because batch norm affects outputs in train mode

        class ModelConv2D(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv0 = nn.Conv2d(3, 5, kernel_size=3, stride=1, padding=1)
                self.conv1 = nn.Conv2d(5, 5, kernel_size=3, stride=1, padding=1)
                self.linear = nn.Linear(5 * 3 * 3, 10)

            def forward(self, X):
                X = self.conv0(X)
                X = nn.functional.relu(X)
                X = self.conv1(X)
                X = nn.functional.relu(X)
                X = X.view(X.size(0), -1)
                X = self.linear(X)
                return X

        inputs = torch.randn(1, 3, 3, 3).to(self.device)
        config = LoraConfig(init_lora_weights=False, use_dora=True, target_modules=["conv0", "conv1"])
        model = ModelConv2D().to(self.device)
        self.check_dora_caching(model, config, inputs)

    def check_dora_caching(self, model, config, inputs):
        atol, rtol = 1e-6, 1e-6

        # BASE RESULT
        base_result = self.get_output(model, inputs)

        # DEFAULT: WITHOUT DoRA CACHING
        model = get_peft_model(model, config)
        caches = self.get_caches(model)
        dora_result = self.get_output(model, inputs)

        # sanity check: the results should be different
        assert not torch.allclose(base_result, dora_result, atol=atol, rtol=rtol)
        # ensure that there are dora caches but they're all empty
        assert caches
        assert not any(cache for cache in caches)

        # ENABLE DORA CACHING
        model.eval()
        with DoraCaching():
            cached_result = self.get_output(model, inputs)
            # the caches should be populated now
            assert all(cache for cache in caches)
        # the results should be the same
        assert torch.allclose(cached_result, dora_result, atol=atol, rtol=rtol)

        # AFTER EXITING THE CONTEXT
        cached_result_after_context = self.get_output(model, inputs)
        assert torch.allclose(cached_result_after_context, dora_result, atol=atol, rtol=rtol)
        # since we called forward outside of the context, the caches should be cleared
        assert not any(cache for cache in caches)

        # NO CACHING IN TRAIN MODE
        model.train()
        # switching to train model immediately clears the caches
        assert not any(cache for cache in caches)
        with DoraCaching():
            results_train_mode = self.get_output(model, inputs)
            # the caches should still be empty
            assert not any(cache for cache in caches)
        # results should not change
        assert torch.allclose(results_train_mode, dora_result, atol=atol, rtol=rtol)
        # still not any caches expected
        assert not any(cache for cache in caches)

        # PERMANENTLY ENABLE DORA CACHING
        DoraCaching()(enabled=True)
        model.eval()
        # putting the model in eval mode clears the caches
        assert not any(cache for cache in caches)
        # the results should be the same
        cached_result_permanent = self.get_output(model, inputs)
        assert torch.allclose(cached_result_permanent, dora_result, atol=atol, rtol=rtol)
        DoraCaching()(enabled=False)

    def test_dora_cache_cleared_on_state_dict_load_and_to(self):
        from peft import get_peft_model_state_dict, set_peft_model_state_dict

        torch.manual_seed(0)
        x = torch.randn(4, 16)
        cfg = LoraConfig(target_modules=["0"], r=4, use_dora=True, init_lora_weights=False)

        # 1. Reloading adapter weights in eval mode must invalidate _dora_cache
        m1 = get_peft_model(nn.Sequential(nn.Linear(16, 24)), cfg).eval()
        with torch.no_grad():
            with DoraCaching():
                _ = m1(x)
            sd2 = {k: torch.randn_like(v) for k, v in get_peft_model_state_dict(m1).items()}
            set_peft_model_state_dict(m1, sd2)
            with DoraCaching():
                y_cached = m1(x)
            y_uncached = m1(x)
        assert torch.allclose(y_cached, y_uncached, atol=1e-5, rtol=1e-5)

        # 2. Moving dtype via .to() in eval mode must invalidate _dora_cache
        m2 = get_peft_model(nn.Sequential(nn.Linear(16, 24)), cfg).eval()
        with torch.no_grad():
            with DoraCaching():
                _ = m2(x)
            m2.to(torch.bfloat16)
            with DoraCaching():
                y_bf16_cached = m2(x.to(torch.bfloat16))
                cached_norm = (
                    m2.base_model.model[0].lora_magnitude_vector["default"]._dora_cache["weight-norm-default"]
                )
                assert cached_norm.dtype == torch.bfloat16
            y_bf16_uncached = m2(x.to(torch.bfloat16))
        assert torch.allclose(y_bf16_cached, y_bf16_uncached, atol=1e-2, rtol=1e-2)


class _TinyLinearModel(nn.Module):
    """Tiny module containing several Linear layers with common projection names."""

    def __init__(self, d=16):
        super().__init__()
        # Common Transformer projection names
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.gate_proj = nn.Linear(d, d, bias=False)
        self.up_proj = nn.Linear(d, d, bias=False)
        self.down_proj = nn.Linear(d, d, bias=False)


@pytest.fixture
def small_model():
    """
    Small CPU-only model fixture for KappaTuneSelector tests.

    Keeping this tiny ensures it runs quickly on CPU-only CI.
    """
    torch.manual_seed(0)
    return _TinyLinearModel(d=16)


class TestKappaTuneSelector:
    """Tests for KappaTuneSelector and find_kappa_target_modules helper."""

    def test_find_kappa_target_modules_returns_dict(self, small_model):
        """Test the new return format of find_kappa_target_modules."""
        from peft.helpers import find_kappa_target_modules

        result = find_kappa_target_modules(small_model, top_p=0.5)

        assert isinstance(result, dict)
        assert "target_modules" in result
        assert "target_parameters" in result
        assert isinstance(result["target_modules"], list)
        assert result["target_parameters"] is None

    def test_find_kappa_target_modules_selects_modules(self, small_model):
        """Basic functionality test on regular nn.Linear layers."""
        from peft.helpers import find_kappa_target_modules

        result = find_kappa_target_modules(small_model, top_p=0.3)

        assert len(result["target_modules"]) > 0
        # All returned modules should exist in the model
        for name in result["target_modules"]:
            assert any(name in module_name for module_name, _ in small_model.named_modules())

    def test_kappatune_with_moe_layers(self):
        """Test support for fused MoE 3D parameters (target_parameters)."""
        import torch
        from torch import nn

        from peft.helpers import KappaTuneSelector, find_kappa_target_modules

        # Create a minimal dummy MoE model with fused 3D weights
        class DummyMoE(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_up_proj = nn.Parameter(torch.randn(2, 16, 32))
                self.down_proj = nn.Parameter(torch.randn(2, 32, 16))

        class DummyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([DummyMoE() for _ in range(2)])

        model = DummyModel()

        # Test selector directly
        selector = KappaTuneSelector(model)
        target_params = selector.get_best_target_parameters(top_p=0.5)
        assert len(target_params) > 0
        assert any("gate_up_proj" in name or "down_proj" in name for name in target_params)

        # Test convenience function
        result = find_kappa_target_modules(model, top_p=0.5)
        assert isinstance(result["target_parameters"], list)
        assert len(result["target_parameters"]) > 0
        assert any("gate_up_proj" in name or "down_proj" in name for name in result["target_parameters"])


class TestMontecloraTrainerMixin:
    def test_mixin_adds_variational_loss_to_trainer(self, tmp_path):
        class MontecloraTrainer(MontecloraTrainerMixin, Trainer):
            pass

        model_id = "peft-internal-testing/tiny-random-OPTForCausalLM"
        with hub_online_once(model_id):
            base_model = AutoModelForCausalLM.from_pretrained(model_id)
            config = LoraConfig(
                target_modules=["q_proj", "v_proj"],
                monteclora_config=MontecloraConfig(num_samples=2),
            )
            model = get_peft_model(base_model, config).train()
            assert any(isinstance(m, MontecloraSampler) for m in model.modules())

            training_args = TrainingArguments(
                output_dir=str(tmp_path),
                per_device_train_batch_size=2,
                num_train_epochs=1,
                save_strategy="no",
                report_to=[],
                use_cpu=True,
            )
            vanilla_trainer = Trainer(model=model, args=training_args)
            monteclora_trainer = MontecloraTrainer(model=model, args=training_args)

            torch.manual_seed(0)
            input_ids = torch.randint(0, base_model.config.vocab_size, (2, 8))
            inputs = {"input_ids": input_ids, "labels": input_ids.clone()}

            torch.manual_seed(0)
            task_loss = vanilla_trainer.compute_loss(model, inputs)
            torch.manual_seed(0)
            total_loss = monteclora_trainer.compute_loss(model, inputs)

            assert total_loss.item() != task_loss.item()
            total_loss.backward()


class TestCreateDummyLoraConfig:
    """Tests for create_dummy_lora_config, which is mainly intended for hotswapping."""

    def test_single_config_roundtrip(self, tmp_path):
        config = LoraConfig(r=4, target_modules=["q_proj"], use_rslora=True, alpha_pattern={"q_proj": 16})
        dummy = create_dummy_lora_config([config])
        dummy.save_pretrained(tmp_path)
        loaded = LoraConfig.from_pretrained(tmp_path)

        assert loaded.target_modules == {"q_proj"}
        assert loaded.r == 4
        assert loaded.use_rslora is True
        assert loaded.alpha_pattern == config.alpha_pattern

    def test_combines_targets_and_rank_patterns_without_mutating_inputs(self):
        configs = [
            LoraConfig(r=2, target_modules=["k_proj", "q_proj"], rank_pattern={"q_proj": 9}, init_lora_weights=False),
            LoraConfig(r=4, target_modules=["v_proj"], layers_to_transform=[1], exclude_modules=["layers.0.v_proj"]),
        ]
        original = deepcopy(configs)
        dummy = create_dummy_lora_config(configs)
        # sanity check
        assert configs == original

        assert dummy.target_modules == {"k_proj", "q_proj", "v_proj"}
        assert dummy.r == 9
        assert dummy.rank_pattern == {}
        assert dummy.layers_to_transform is None
        assert dummy.layers_pattern is None
        assert dummy.exclude_modules is None
        assert dummy.init_lora_weights is True
        assert dummy.inference_mode is True

    def test_empty_input_rejected(self):
        with pytest.raises(ValueError, match="At least one"):
            create_dummy_lora_config([])

    def test_non_lora_rejected(self):
        with pytest.raises(TypeError, match="must be a LoRA configuration"):
            create_dummy_lora_config([PromptTuningConfig()])

    @pytest.mark.parametrize("target_modules", [None, [], "q_proj", ".*q_proj", "all-linear"])
    def test_requires_explicit_target_names(self, target_modules):
        with pytest.raises(ValueError, match="nonempty target_modules"):
            create_dummy_lora_config([LoraConfig(target_modules=target_modules)])

    @pytest.mark.parametrize(
        "kwargs, field_name",
        [
            ({"use_dora": True}, "use_dora"),
            ({"bias": "all"}, "bias"),
            ({"lora_bias": True}, "lora_bias"),
            ({"modules_to_save": ["head"]}, "modules_to_save"),
            ({"target_parameters": ["weight"]}, "target_parameters"),
            ({"trainable_token_indices": [0]}, "trainable_token_indices"),
            ({"layer_replication": [(0, 1)]}, "layer_replication"),
        ],
    )
    def test_unsupported_features_rejected(self, kwargs, field_name):
        with pytest.raises(ValueError, match=field_name):
            create_dummy_lora_config([LoraConfig(target_modules=["q_proj"], **kwargs)])

    @pytest.mark.parametrize(
        "kwargs, field_name",
        [
            ({"use_rslora": True}, "use_rslora"),
            ({"lora_dropout": 0.1}, "lora_dropout"),
            ({"alpha_pattern": {"q_proj": 16}}, "alpha_pattern"),
            ({"fan_in_fan_out": True}, "fan_in_fan_out"),
            ({"base_model_name_or_path": "other"}, "base_model_name_or_path"),
            ({"revision": "other"}, "revision"),
            ({"task_type": "SEQ_2_SEQ_LM"}, "task_type"),
        ],
    )
    def test_incompatible_configs_rejected(self, kwargs, field_name):
        first = LoraConfig(
            target_modules=["q_proj"], base_model_name_or_path="base", revision="main", task_type="CAUSAL_LM"
        )
        second = deepcopy(first)
        for key, value in kwargs.items():
            setattr(second, key, value)
        with pytest.raises(ValueError, match=field_name):
            create_dummy_lora_config([first, second])

    @pytest.mark.skipif(platform.system() != "Linux", reason="Running test involving torch.compile only on Linux.")
    @pytest.mark.parametrize("do_compile", [False, True])
    @pytest.mark.parametrize("use_rslora", [False, True])
    def test_dummy_config_preserves_base_output_and_hotswaps_every_adapter(self, tmp_path, do_compile, use_rslora):
        # test is similar to test_hotswap_rank_and_alpha_patterns in test_initialization, but we check the dummy adapter
        # on top
        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin0 = nn.Linear(10, 20)
                self.relu = nn.ReLU()
                self.lin1 = nn.Linear(20, 2)
                self.sm = nn.LogSoftmax(dim=-1)

            def forward(self, X):
                X = self.lin0(X)
                X = self.relu(X)
                X = self.lin1(X)
                X = self.sm(X)
                return X

        base_model = MLP()
        inputs = torch.randn(2, 10)
        configs = [
            LoraConfig(r=3, lora_alpha=9, target_modules=["lin0", "lin1"], rank_pattern={"lin1": 5}),
            LoraConfig(r=2, lora_alpha=4, target_modules=["lin0"]),
            LoraConfig(r=1, lora_alpha=3, target_modules=["lin1"]),
        ]
        expected = []
        with torch.inference_mode():
            base_output = base_model(inputs)
            for index, config in enumerate(configs):
                config.init_lora_weights = False
                config.use_rslora = use_rslora
                adapter = get_peft_model(deepcopy(base_model), deepcopy(config)).eval()
                adapter.save_pretrained(tmp_path / str(index))

                with torch.inference_mode():
                    output = adapter(inputs)
                # sanity check
                assert not torch.allclose(output, base_output)
                expected.append(output)

        dummy_config = create_dummy_lora_config(configs)
        model = get_peft_model(deepcopy(base_model), dummy_config).eval()
        prepare_model_for_compiled_hotswap(model)
        if do_compile:
            # local import: it's a private class, we don't want a global import or else all tests will fail if torch
            # renames/removes this class.
            from torch._dynamo.testing import CompileCounter

            counter = CompileCounter()

        model = torch.compile(model, backend=counter, fullgraph=True) if do_compile else model
        with torch.inference_mode():
            torch.testing.assert_close(model(inputs), base_output)
            for index in [0, 1, 2, 0]:
                hotswap_adapter(model, tmp_path / str(index), adapter_name="default", torch_device="cpu")
                torch.testing.assert_close(model(inputs), expected[index])
        if do_compile:
            assert counter.frame_count == 1
