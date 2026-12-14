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

import re
import warnings

import pytest
import torch
import transformers
from safetensors.torch import load_file as safe_load_file
from safetensors.torch import save_file as safe_save_file
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    CLIPTextConfig,
    CLIPTextModel,
    CLIPTextModelWithProjection,
    LlavaConfig,
    LlavaForConditionalGeneration,
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2VLConfig,
    Qwen2VLForConditionalGeneration,
)

from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    get_peft_model_state_dict,
    inject_adapter_in_model,
    set_peft_model_state_dict,
)
from peft.tuners import lora
from peft.utils import infer_device
from peft.utils.integrations import init_empty_weights, skip_init_on_device

from .testing_utils import hub_online_once


class MLP(nn.Module):
    def __init__(self, bias=True):
        super().__init__()
        self.lin0 = nn.Linear(10, 20, bias=bias)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(0.5)
        self.lin1 = nn.Linear(20, 2, bias=bias)


def get_mlp():
    return MLP()


class TestInitEmptyWeights:
    def test_init_empty_weights_works(self):
        # this is a very rudimentary test, as init_empty_weights is copied almost 1:1 from accelerate and is tested
        # there
        with init_empty_weights():
            mlp = get_mlp()

        expected = torch.device("meta")
        assert all(p.device == expected for p in mlp.parameters())

    def test_skip_init_on_device_works(self):
        # when a function is decorated with skip_init_on_device, the parameters are not moved to meta device, even when
        # inside the context
        decorated_fn = skip_init_on_device(get_mlp)
        with init_empty_weights():
            mlp = decorated_fn()

        expected = torch.device("cpu")
        assert all(p.device == expected for p in mlp.parameters())

    def test_skip_init_on_device_works_outside_context(self):
        # same as before, but ensure that skip_init_on_device does not break when no init_empty_weights context is used
        decorated_fn = skip_init_on_device(get_mlp)
        mlp = decorated_fn()
        expected = torch.device("cpu")
        assert all(p.device == expected for p in mlp.parameters())

    def test_skip_init_on_device_not_permanent(self):
        # ensure that after skip_init_on_device has been used, init_empty_weights reverts to its original functionality

        # with decorator => cpu
        decorated_fn = skip_init_on_device(get_mlp)
        with init_empty_weights():
            mlp = decorated_fn()

        expected = torch.device("cpu")
        assert all(p.device == expected for p in mlp.parameters())

        # without decorator => meta
        with init_empty_weights():
            mlp = get_mlp()

        expected = torch.device("meta")
        assert all(p.device == expected for p in mlp.parameters())

    def test_skip_init_on_device_nested(self):
        # ensure that skip_init_on_device works even if the decorated function is nested inside another decorated
        # function
        @skip_init_on_device
        def outer_fn():
            @skip_init_on_device
            def inner_fn():
                return get_mlp()

            mlp0 = inner_fn()
            mlp1 = get_mlp()
            return mlp0, mlp1

        with init_empty_weights():
            mlp0, mlp1 = outer_fn()

        expected = torch.device("cpu")
        assert all(p.device == expected for p in mlp0.parameters())
        assert all(p.device == expected for p in mlp1.parameters())


class TestTransformersV5:
    """Unit tests intended to test proper working of PEFT with Transformers v5"""

    torch_device = infer_device()

    @pytest.fixture
    def model_dtype(self):
        # float16 is much slower than float32 on CPU for some ops, e.g. the baddbmm that folds the LoRA factors into
        # the expert weights here. These tests only check the logits of the converted weights, so the dtype of the
        # forward pass is irrelevant; on accelerators, keep the dtype of the checkpoint.
        if self.torch_device == "cpu":
            return torch.float32
        return torch.float16

    @pytest.fixture
    def expected_logits(self, model_dtype):
        # original logits were:
        # tensor([[[ 0.2676,  0.3870,  0.2956,  ...,  0.4624,  0.1966,  0.2539],
        #          [-0.6706, -0.0969, -0.6240,  ..., -0.0201,  0.7099, -0.3099],
        #          [ 0.0663,  0.1653,  0.7189,  ...,  0.5905,  0.0649,  0.5839],
        #          ...,
        #          [-0.2712, -0.6451, -0.0219,  ..., -0.4344,  0.5471, -0.9355],
        #          [-0.3607,  0.4526,  0.2750,  ...,  0.1082,  0.7179,  0.8487],
        #          [ 0.5826, -0.1407, -0.3131,  ...,  0.1026,  0.6878, -0.3382]]],
        #        device='cuda:0')
        expected_logits_0_to_3 = torch.Tensor(
            [
                [0.2676, 0.3870, 0.2956],
                [-0.6706, -0.0969, -0.6240],
                [0.0663, 0.1653, 0.7189],
            ]
        ).to(device=self.torch_device, dtype=model_dtype)
        return expected_logits_0_to_3

    def test_mixtral_v4_lora_weight_conversion_transformers_load_adapter(self, expected_logits, model_dtype):
        # Load a PEFT adapter trained with transformers v4 on Mixtral, which now has converted weights (MoE), using the
        # Transformers integration (model.load_adapter).
        inputs = torch.arange(10).view(1, -1).to(device=self.torch_device)
        model_id = "hf-internal-testing/Mixtral-tiny"
        lora_id = "peft-internal-testing/mixtral-pre-v5-lora"

        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=model_dtype)

        # test AutoModel.load_adapter
        model.load_adapter(lora_id)
        model.to(self.torch_device)
        with torch.inference_mode():
            output = model(inputs).logits

        # a little bit of deviation but that's fine
        atol, rtol = 1e-3, 1e-4
        assert torch.allclose(output[0, :3, :3], expected_logits, atol=atol, rtol=rtol)

    def test_mixtral_v4_lora_weight_conversion_peft_model_from_pretrained(self, expected_logits, model_dtype):
        # Load a PEFT adapter trained with transformers v4 on Mixtral, which now has converted weights (MoE), using
        # PeftModel.from_pretrained
        inputs = torch.arange(10).view(1, -1).to(device=self.torch_device)
        model_id = "hf-internal-testing/Mixtral-tiny"
        lora_id = "peft-internal-testing/mixtral-pre-v5-lora"

        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=model_dtype).to(self.torch_device)

        # test PeftModel.from_pretrained
        model = PeftModel.from_pretrained(model, lora_id)
        with torch.inference_mode():
            output = model(inputs).logits

        # a little bit of deviation but that's fine
        atol, rtol = 1e-3, 1e-4
        assert torch.allclose(output[0, :3, :3], expected_logits, atol=atol, rtol=rtol)

    def test_mixtral_v4_lora_weight_conversion_peft_model_load_adapter(self, expected_logits, model_dtype):
        # Same as the previous test, but using PeftModel.load_adapter
        inputs = torch.arange(10).view(1, -1).to(device=self.torch_device)
        model_id = "hf-internal-testing/Mixtral-tiny"
        lora_id = "peft-internal-testing/mixtral-pre-v5-lora"

        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=model_dtype).to(self.torch_device)

        # create a PeftModel instance
        model = get_peft_model(model, LoraConfig(target_modules=["q_proj"]))

        # test PeftModel.load_adapter
        model.load_adapter(lora_id, adapter_name="other")
        model.set_adapter("other")
        with torch.inference_mode():
            output = model(inputs).logits
        atol, rtol = 1e-3, 1e-4
        assert torch.allclose(output[0, :3, :3], expected_logits, atol=atol, rtol=rtol)

    def test_mixtral_save_load_roundtrip(self, expected_logits, model_dtype, tmp_path):
        # Load the v4 checkpoint with PEFT, save it (now v5 format) and load it again
        inputs = torch.arange(10).view(1, -1).to(device=self.torch_device)
        model_id = "hf-internal-testing/Mixtral-tiny"
        lora_id = "peft-internal-testing/mixtral-pre-v5-lora"

        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=model_dtype).to(self.torch_device)

        model = PeftModel.from_pretrained(model, lora_id)
        model.save_pretrained(tmp_path)
        del model

        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=model_dtype).to(self.torch_device)
        model = PeftModel.from_pretrained(model, tmp_path)

        with torch.inference_mode():
            output = model(inputs).logits

        # a little bit of deviation but that's fine
        atol, rtol = 1e-3, 1e-4
        assert torch.allclose(output[0, :3, :3], expected_logits, atol=atol, rtol=rtol)

    def test_add_lora_to_mixtral_v5_works(self, model_dtype):
        # Ensure that using LoRA directly with a v5 model still works
        inputs = torch.arange(10).view(1, -1).to(device=self.torch_device)
        model_id = "hf-internal-testing/Mixtral-tiny"

        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=model_dtype).to(self.torch_device)
        with torch.inference_mode():
            output_base = model(inputs).logits

        lora_config = LoraConfig(
            target_modules=["q_proj", "k_proj", "v_proj"],
            target_parameters=["gate.weight", "experts.gate_up_proj", "experts.down_proj"],
        )
        model = get_peft_model(model, lora_config).eval()  # no error

        with torch.inference_mode():
            output_lora = model(inputs).logits
        # sanity check
        assert torch.allclose(output_base, output_lora)

        num_lora_layers = len([m for m in model.modules() if isinstance(m, lora.LoraLayer)])
        # sanity check
        expected_num_lora_layers = 12  # 2 layers with 6 lora layers each
        assert num_lora_layers == expected_num_lora_layers

    def test_qwen_v4_lora_weight_conversion_peft_model_from_pretrained(self):
        # Load a PEFT adapter trained with transformers v4 on Qwen3 MoE, which now has converted weights (MoE), using
        # PeftModel.from_pretrained
        inputs = torch.arange(10).view(1, -1).to(device=self.torch_device)
        expected_logits = torch.Tensor(
            [
                [0.3644, -0.7487, -0.3190],
                [0.2413, -0.8686, -0.5683],
                [0.0333, -0.8790, -0.6361],
            ],
        ).to(device=self.torch_device)
        model_id = "hf-internal-testing/tiny-qwen3-moe"
        lora_id = "peft-internal-testing/qwen3-moe-pre-v5-lora"

        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id).to(self.torch_device)

        # test PeftModel.from_pretrained
        model = PeftModel.from_pretrained(model, lora_id)
        with torch.inference_mode():
            output = model(inputs).logits

        # a little bit of deviation but that's fine
        atol, rtol = 1e-3, 1e-4
        assert torch.allclose(output[0, :3, :3], expected_logits, atol=atol, rtol=rtol)

    def test_qwen2_5_vl_works(self):
        # https://github.com/huggingface/trl/issues/5428

        # It can happen that a model returns an entry for get_checkpoint_conversion_mapping but there is nothing further
        # to do because no weights are being fused (e.g. only renamed). In that case, we have no entry in
        # _MOE_TARGET_MODULE_MAPPING. The bug was that we would call dict.__getitem__ instead of dict.get.
        model_id = "peft-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration"
        with hub_online_once(model_id):
            model = AutoModelForImageTextToText.from_pretrained(model_id)
            config = LoraConfig(target_modules=["q_proj", "v_proj"])
            get_peft_model(model, config)  # does not raise

    @pytest.mark.parametrize(
        "target_modules", [["up_proj", "down_proj", "score"], r".*\.(up_proj|down_proj)"], ids=["list", "regex"]
    )
    def test_qwen3_moe_partial_fusion_raises(self, target_modules):
        # https://github.com/huggingface/trl/issues/5428
        # Targeting up_proj but not gate_proj must raise -- they are fused into gate_up_proj. Covers the list and regex
        # paths and guards the error-message handling. See `test_qwen3_moe_works` for a valid config.
        model_id = "peft-internal-testing/tiny-Qwen3MoeForCausalLM"
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id)
            msg = re.escape(
                "Cannot convert PEFT target(s) up_proj without also targeting gate_proj because they are fused into "
                "gate_up_proj."
            )
            with pytest.raises(ValueError, match=msg):
                get_peft_model(model, LoraConfig(target_modules=target_modules))

    def test_qwen3_moe_works(self):
        # https://github.com/huggingface/trl/issues/5428
        # When correctly targeting both up and gate projection, there should be no error (see previous test)
        model_id = "peft-internal-testing/tiny-Qwen3MoeForCausalLM"
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id)
            # target up_proj and gate_proj
            config = LoraConfig(target_modules=["gate_proj", "up_proj", "down_proj", "score"])
            get_peft_model(model, config)  # does not raise

    @pytest.mark.parametrize(
        "regex",
        [
            # the shape ms-swift's get_multimodal_target_regex emits: anchored, prefix lookahead
            r"^(model(?=\.).*\.(q_proj|k_proj|v_proj|gate_proj|up_proj|down_proj))$",
            # a plain "ends with one of these projections" pattern
            r".*\.(q_proj|k_proj|v_proj|gate_proj|up_proj|down_proj)",
        ],
    )
    def test_qwen3_moe_regex_target_modules_works(self, regex):
        # Regression test for https://github.com/huggingface/peft/issues/3229: the conversion used to `set()` the regex
        # string, splitting it into characters. It is now resolved to concrete names against the model.
        model_id = "peft-internal-testing/tiny-Qwen3MoeForCausalLM"
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id)
            peft_model = get_peft_model(model, LoraConfig(target_modules=regex))  # does not raise

        config = peft_model.peft_config["default"]
        # non-fused targets stay in target_modules; fused experts move to target_parameters (rank/alpha doubled for the
        # 2-way gate_up_proj). The regex does not name the router, so `gate.weight` is *not* pulled in (contrast
        # `test_qwen3_moe_all_linear_target_modules_works`, where "all-linear" does pull it in).
        assert config.target_modules == {"q_proj", "k_proj", "v_proj"}
        assert set(config.target_parameters) == {"gate_up_proj", "down_proj"}
        assert config.rank_pattern == {r".*\.gate_up_proj": config.r * 2}
        assert config.alpha_pattern == {r".*\.gate_up_proj": config.lora_alpha * 2}
        # the experts are actually adapted, not just recorded in the config
        assert any("experts" in name for name, _ in peft_model.named_modules() if name.endswith("lora_A.default"))

    def test_qwen3_moe_single_attention_regex_target_modules_works(self):
        # A regex resolving to a single attention projection (no experts) converts cleanly: nothing moves to parameters.
        model_id = "peft-internal-testing/tiny-Qwen3MoeForCausalLM"
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id)
            peft_model = get_peft_model(model, LoraConfig(target_modules=r".*\.q_proj"))  # does not raise

        config = peft_model.peft_config["default"]
        assert config.target_modules == {"q_proj"}
        assert not config.target_parameters
        assert not config.rank_pattern
        adapted = {
            name.rsplit(".lora_A", 1)[0].rsplit(".", 1)[-1]
            for name, _ in peft_model.named_modules()
            if name.endswith("lora_A.default")
        }
        assert adapted == {"q_proj"}

    def test_qwen3_moe_all_linear_target_modules_works(self):
        # "all-linear" is matched by module type, not as a regex. On v4 the experts *and* the router `gate` were
        # nn.Linear, so "all-linear" targeted them; after fusion the experts are stacked parameters and the router is a
        # custom module, so "all-linear" must still carry all of them into target_parameters (gate -> gate.weight).
        model_id = "peft-internal-testing/tiny-Qwen3MoeForCausalLM"
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id)
            peft_model = get_peft_model(model, LoraConfig(target_modules="all-linear"))  # does not raise

        config = peft_model.peft_config["default"]
        adapted = {
            name.rsplit(".lora_A", 1)[0].rsplit(".", 1)[-1]
            for name, _ in peft_model.named_modules()
            if name.endswith("lora_A.default")
        }
        # attention projections resolved as modules; experts and router (linear in v4) carried into target_parameters
        assert {"q_proj", "k_proj", "v_proj", "o_proj"} <= adapted
        # the router `gate` is adapted too -- it is a parameter (`gate.weight`) on v5, so unlike the regex case it has
        # to be added by name; this is exactly what distinguishes "all-linear" from a regex that omits the router
        assert set(config.target_parameters) == {"gate.weight", "gate_up_proj", "down_proj"}
        assert config.rank_pattern == {r".*\.gate_up_proj": config.r * 2}
        assert config.alpha_pattern == {r".*\.gate_up_proj": config.lora_alpha * 2}
        # the experts and the router gate are actually adapted, not just recorded in the config
        assert any("experts" in name for name, _ in peft_model.named_modules() if name.endswith("lora_A.default"))
        assert any(name.endswith(".mlp.gate.lora_A.default") for name, _ in peft_model.named_modules())

    def test_qwen3_moe_regex_target_modules_save_load_roundtrip(self, tmp_path):
        # Save/reload a regex-targeted adapter. Reload re-runs the conversion on the already-converted config, so this
        # also guards idempotency.
        inputs = torch.arange(10).view(1, -1).to(self.torch_device)
        model_id = "peft-internal-testing/tiny-Qwen3MoeForCausalLM"
        regex = r"^(model(?=\.).*\.(q_proj|k_proj|v_proj|gate_proj|up_proj|down_proj))$"

        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id).to(self.torch_device)
            # init_lora_weights=False gives the adapter non-zero (random) weights so it actually changes the output
            peft_model = get_peft_model(model, LoraConfig(target_modules=regex, init_lora_weights=False))
            with torch.inference_mode():
                logits_before = peft_model(inputs).logits
            peft_model.save_pretrained(tmp_path)
            del model, peft_model

            model = AutoModelForCausalLM.from_pretrained(model_id).to(self.torch_device)
            reloaded = PeftModel.from_pretrained(model, tmp_path)
            with torch.inference_mode():
                logits_after = reloaded(inputs).logits

        assert torch.allclose(logits_before, logits_after, atol=1e-5, rtol=1e-5)
        # reload re-runs the conversion on the already-resolved config -- idempotent
        reloaded_config = reloaded.peft_config["default"]
        assert reloaded_config.target_modules == {"q_proj", "k_proj", "v_proj"}
        assert {"gate_up_proj", "down_proj"} <= set(reloaded_config.target_parameters)
        assert reloaded_config.rank_pattern == {r".*\.gate_up_proj": reloaded_config.r * 2}

    # Tiny configs with 2 layers: layer 0 has a dense MLP, layer 1 is MoE (plus shared experts where the architecture has
    # them). The dense and shared-expert projections are plain nn.Linear on v5 but share their names with the fused
    # experts (gate_proj, up_proj, down_proj). See #3801.
    _moe_base_kwargs = {
        "vocab_size": 128,
        "hidden_size": 32,
        "intermediate_size": 64,
        "moe_intermediate_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
    }
    _dsv3_kwargs = {
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "first_k_dense_replace": 1,
        "n_group": 1,
        "topk_group": 1,
    }
    _moe_dense_shared_kwargs = {
        "qwen3_moe": {"num_experts": 4, "num_experts_per_tok": 2, "mlp_only_layers": [0]},
        "qwen2_moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "mlp_only_layers": [0],
            "shared_expert_intermediate_size": 16,
        },
        "qwen3_next": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "mlp_only_layers": [0],
            "shared_expert_intermediate_size": 16,
            "layer_types": ["full_attention"] * 2,
        },
        "glm4_moe": _dsv3_kwargs,
        "deepseek_v3": {
            **_dsv3_kwargs,
            "q_lora_rank": 16,
            "kv_lora_rank": 16,
            "qk_rope_head_dim": 8,
            "qk_nope_head_dim": 8,
            "v_head_dim": 8,
        },
        "cohere2_moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "num_shared_experts": 1,
            "mlp_layer_types": ["dense", "sparse"],
            "prefix_dense_intermediate_size": 64,
            "layer_types": ["sliding_attention", "full_attention"],
        },
        "afmoe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "num_shared_experts": 1,
            "num_dense_layers": 1,
            "layer_types": ["full_attention"] * 2,
        },
    }

    def _get_tiny_moe_model(self, model_type):
        if model_type not in transformers.CONFIG_MAPPING:
            pytest.skip(f"{model_type} is not available in this transformers version")
        config = transformers.AutoConfig.for_model(
            model_type, **self._moe_base_kwargs, **self._moe_dense_shared_kwargs[model_type]
        )
        torch.manual_seed(0)
        return AutoModelForCausalLM.from_config(config).eval()

    @pytest.mark.parametrize("model_type", list(_moe_dense_shared_kwargs))
    def test_all_linear_targets_dense_and_shared_expert_layers(self, model_type):
        # https://github.com/huggingface/peft/issues/3801
        # "all-linear" used to reduce the resolved nn.Linear names to their leaf names, so the dense MLP and shared-expert
        # projections were remapped to the fused expert parameters and not targeted at all.
        model = self._get_tiny_moe_model(model_type)
        mlp_linears = {
            name
            for name, module in model.named_modules()
            if isinstance(module, nn.Linear) and ".mlp." in name and not name.endswith(".router.gate")
        }
        assert mlp_linears  # sanity check: the tiny config has dense/shared-expert layers

        peft_model = get_peft_model(model, LoraConfig(r=2, target_modules="all-linear"))

        targeted_modules = {name.removeprefix("base_model.model.") for name in peft_model.targeted_module_names}
        assert mlp_linears <= targeted_modules
        # the fused experts are still targeted as parameters
        targeted_parameters = set(peft_model.targeted_parameter_names)
        assert "model.layers.1.mlp.experts.gate_up_proj" in targeted_parameters
        assert "model.layers.1.mlp.experts.down_proj" in targeted_parameters
        if model_type != "afmoe":
            # afmoe's router is itself an nn.Linear (see test_all_linear_afmoe_linear_router_targeted_once below),
            # every other architecture here has a non-Linear router module, so its weight is targeted as a
            # parameter instead.
            assert any(name.endswith(".gate.weight") for name in targeted_parameters)

    def test_all_linear_afmoe_linear_router_targeted_once(self):
        # https://github.com/huggingface/peft/issues/3801
        # afmoe's router `mlp.router.gate` is an nn.Linear on v5, unlike the other architectures covered above. It
        # must be targeted once, as the plain module it is, not also as a parameter through its own weight, which
        # would raise.
        model = self._get_tiny_moe_model("afmoe")
        peft_model = get_peft_model(model, LoraConfig(r=2, target_modules="all-linear"))  # does not raise

        assert "model.layers.1.mlp.router.gate" in peft_model.targeted_module_names
        assert not any(name.endswith(".router.gate.weight") for name in peft_model.targeted_parameter_names)

    def test_all_linear_dense_and_shared_expert_layers_save_load_roundtrip(self, tmp_path):
        # The dense and shared-expert projections are stored as qualified names in the converted config. Reloading
        # re-runs the conversion on that config, which should target the same layers and give the same output.
        inputs = torch.arange(10).view(1, -1)
        model = self._get_tiny_moe_model("glm4_moe")
        # init_lora_weights=False gives the adapter non-zero (random) weights so it actually changes the output
        peft_model = get_peft_model(model, LoraConfig(r=2, target_modules="all-linear", init_lora_weights=False))
        with torch.inference_mode():
            logits_before = peft_model(inputs).logits
        peft_model.save_pretrained(tmp_path)

        reloaded = PeftModel.from_pretrained(self._get_tiny_moe_model("glm4_moe"), tmp_path)
        with torch.inference_mode():
            logits_after = reloaded(inputs).logits

        assert torch.allclose(logits_before, logits_after, atol=1e-5, rtol=1e-5)
        assert set(reloaded.targeted_module_names) == set(peft_model.targeted_module_names)
        assert set(reloaded.targeted_parameter_names) == set(peft_model.targeted_parameter_names)
        # layer 0 is dense, layer 1 has a shared expert; both kept as module targets through the reload
        targeted_modules = {name.removeprefix("base_model.model.") for name in reloaded.targeted_module_names}
        for layer_prefix in ["model.layers.0.mlp", "model.layers.1.mlp.shared_experts"]:
            for proj in ["gate_proj", "up_proj", "down_proj"]:
                assert f"{layer_prefix}.{proj}" in targeted_modules

    def test_qwen2_moe_all_linear_save_load_roundtrip(self, tmp_path):
        # https://github.com/huggingface/peft/issues/3801
        # qwen2_moe was dropped from transformers' conversion mapping, so "all-linear" silently skipped its experts.
        inputs = torch.arange(10).view(1, -1)
        model = self._get_tiny_moe_model("qwen2_moe")
        peft_model = get_peft_model(model, LoraConfig(r=2, target_modules="all-linear", init_lora_weights=False))
        assert {"gate.weight", "gate_up_proj", "down_proj"} <= set(peft_model.peft_config["default"].target_parameters)
        with torch.inference_mode():
            logits_before = peft_model(inputs).logits
        peft_model.save_pretrained(tmp_path)

        reloaded = PeftModel.from_pretrained(self._get_tiny_moe_model("qwen2_moe"), tmp_path)
        with torch.inference_mode():
            logits_after = reloaded(inputs).logits

        assert torch.allclose(logits_before, logits_after, atol=1e-5, rtol=1e-5)
        assert set(reloaded.targeted_parameter_names) == set(peft_model.targeted_parameter_names)

    @staticmethod
    def _make_tiny_qwen_vl(model_type: str):
        torch.manual_seed(0)
        if model_type == "qwen2_vl":
            cfg = Qwen2VLConfig(
                vocab_size=256,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                bos_token_id=1,
                eos_token_id=2,
                vision_config={
                    "depth": 1,
                    "embed_dim": 32,
                    "mlp_ratio": 2,
                    "num_heads": 4,
                    "in_chans": 3,
                    "hidden_size": 32,
                    "patch_size": 14,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                },
                rope_scaling={"type": "default", "mrope_section": [2, 1, 1]},
            )
            return Qwen2VLForConditionalGeneration(cfg).eval()
        if model_type == "qwen2_5_vl":
            cfg = Qwen2_5_VLConfig(
                vocab_size=256,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                bos_token_id=1,
                eos_token_id=2,
                vision_config={
                    "depth": 1,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "out_hidden_size": 32,
                    "num_heads": 4,
                    "in_chans": 3,
                    "patch_size": 14,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                    "window_size": 28,
                    "fullatt_block_indexes": [0],
                    "tokens_per_second": 2,
                },
                rope_scaling={"type": "default", "mrope_section": [2, 1, 1]},
            )
            return Qwen2_5_VLForConditionalGeneration(cfg).eval()
        raise ValueError(f"Unsupported model_type: {model_type}")

    @staticmethod
    def _fill_deterministic_lora_weights(model: nn.Module) -> None:
        gen = torch.Generator().manual_seed(42)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "lora_" in name:
                    param.copy_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.25)

    @pytest.mark.parametrize("model_type", ["qwen2_vl", "qwen2_5_vl"])
    @pytest.mark.parametrize("adapter_name", ["default", "custom"])
    @pytest.mark.parametrize("low_cpu_mem_usage", [False, True])
    def test_qwen_vl_pre_452_lora_weight_conversion(self, model_type, adapter_name, low_cpu_mem_usage, tmp_path):
        # Regression test for https://github.com/huggingface/peft/issues/4290:
        # 1) Since transformers >= 5.9 (transformers#45661), Qwen2-VL / Qwen2.5-VL register conversion rules by class
        #    name rather than `model_type`, so short-circuiting on `get_checkpoint_conversion_mapping(model_type)`
        #    skipped conversion completely.
        # 2) The undo-renaming heuristic checked `adapter_state_dict` instead of target model keys, undoing valid
        #    renames whose target was a suffix of the original key (e.g. `base_model.model.visual.*` ->
        #    `model.visual.*`).
        base_model = self._make_tiny_qwen_vl(model_type)
        lora_config = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "qkv", "proj"])
        peft_model = get_peft_model(base_model, lora_config)
        self._fill_deterministic_lora_weights(peft_model)

        # Save in current layout, then rewrite safetensors keys to pre-transformers-4.52 layout.
        ckpt_dir = tmp_path / "pre_452_adapter"
        peft_model.save_pretrained(ckpt_dir)
        weights_path = ckpt_dir / "adapter_model.safetensors"
        expected_v5_sd = safe_load_file(weights_path)
        pre_452_sd = {}
        for k, v in expected_v5_sd.items():
            if k.startswith("base_model.model.model.language_model."):
                nk = k.replace("base_model.model.model.language_model.", "base_model.model.model.", 1)
            elif k.startswith("base_model.model.model.visual."):
                nk = k.replace("base_model.model.model.visual.", "base_model.model.visual.", 1)
            else:
                nk = k
            pre_452_sd[nk] = v
        safe_save_file(pre_452_sd, weights_path)

        inputs = torch.tensor([[1, 2, 3, 4]])
        with torch.inference_mode():
            logits_base = self._make_tiny_qwen_vl(model_type)(input_ids=inputs).logits

        # Reference: transformers' own load_adapter path.
        tf_model = self._make_tiny_qwen_vl(model_type)
        tf_model.load_adapter(str(ckpt_dir), adapter_name=adapter_name)
        with torch.inference_mode():
            logits_tf = tf_model(input_ids=inputs).logits

        # Path under test: PeftModel.from_pretrained.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = PeftModel.from_pretrained(
                self._make_tiny_qwen_vl(model_type),
                ckpt_dir,
                adapter_name=adapter_name,
                low_cpu_mem_usage=low_cpu_mem_usage,
            )

        load_warnings = [
            str(w.message)
            for w in caught
            if "Found missing adapter keys" in str(w.message) or "unexpected adapter keys" in str(w.message)
        ]
        assert not load_warnings, f"Unexpected adapter load warnings: {load_warnings}"

        # Every lora_B (both vision and language) must have been loaded (non-zero) and match the expected weights.
        lora_b_params = [(n, p) for n, p in loaded.named_parameters() if "lora_B" in n]
        assert len(lora_b_params) == 5
        assert all(p.abs().sum().item() > 0 for _, p in lora_b_params)
        assert any(".model.visual." in n for n, _ in lora_b_params)
        assert any(".model.language_model." in n for n, _ in lora_b_params)

        with torch.inference_mode():
            logits_peft = loaded(input_ids=inputs).logits

        assert not torch.allclose(logits_peft, logits_base, atol=1e-4)
        assert torch.allclose(logits_peft, logits_tf, atol=1e-5, rtol=1e-5)

        # Save/reload roundtrip must stay idempotent once converted to v5 layout.
        roundtrip_dir = tmp_path / "roundtrip_adapter"
        loaded.save_pretrained(roundtrip_dir)
        saved_adapter_dir = roundtrip_dir if adapter_name == "default" else roundtrip_dir / adapter_name
        roundtrip_sd = safe_load_file(saved_adapter_dir / "adapter_model.safetensors")
        assert set(roundtrip_sd.keys()) == set(expected_v5_sd.keys())
        for k in expected_v5_sd:
            assert torch.allclose(roundtrip_sd[k], expected_v5_sd[k], atol=1e-6)

        reloaded = PeftModel.from_pretrained(self._make_tiny_qwen_vl(model_type), saved_adapter_dir)
        with torch.inference_mode():
            logits_reloaded = reloaded(input_ids=inputs).logits
        assert torch.allclose(logits_reloaded, logits_tf, atol=1e-5, rtol=1e-5)

    def test_llava_old_layout_lora_suffix_rename_not_undone(self, tmp_path):
        # Regression test for https://github.com/huggingface/peft/issues/4290:
        # Old-layout LLaVA checkpoints map `base_model.model.language_model.lm_head.*` -> `lm_head.*` and
        # `base_model.model.vision_tower.*` -> `model.vision_tower.*`. Both renamed keys are suffixes of their
        # original keys, which used to trigger the buggy undo-renaming check.
        def _make_tiny_llava():
            torch.manual_seed(0)
            cfg = LlavaConfig(
                text_config={
                    "model_type": "llama",
                    "vocab_size": 256,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "bos_token_id": 1,
                    "eos_token_id": 2,
                },
                vision_config={
                    "model_type": "clip_vision_model",
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 4,
                    "image_size": 28,
                    "patch_size": 14,
                },
            )
            return LlavaForConditionalGeneration(cfg).eval()

        peft_model = get_peft_model(
            _make_tiny_llava(), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "lm_head"])
        )
        self._fill_deterministic_lora_weights(peft_model)

        ckpt_dir = tmp_path / "old_llava_adapter"
        peft_model.save_pretrained(ckpt_dir, save_embedding_layers=False)
        weights_path = ckpt_dir / "adapter_model.safetensors"
        sd = safe_load_file(weights_path)
        old_sd = {}
        for k, v in sd.items():
            if k.startswith("base_model.model.lm_head."):
                nk = k.replace("base_model.model.lm_head.", "base_model.model.language_model.lm_head.", 1)
            elif k.startswith("base_model.model.model.language_model."):
                nk = k.replace("base_model.model.model.language_model.", "base_model.model.language_model.model.", 1)
            elif k.startswith("base_model.model.model.vision_tower."):
                nk = k.replace("base_model.model.model.vision_tower.", "base_model.model.vision_tower.", 1)
            else:
                nk = k
            old_sd[nk] = v
        safe_save_file(old_sd, weights_path)

        inputs = torch.tensor([[1, 2, 3, 4]])
        tf_model = _make_tiny_llava()
        tf_model.load_adapter(str(ckpt_dir))
        with torch.inference_mode():
            logits_tf = tf_model(input_ids=inputs).logits

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = PeftModel.from_pretrained(_make_tiny_llava(), ckpt_dir)

        load_warnings = [
            str(w.message)
            for w in caught
            if "Found missing adapter keys" in str(w.message) or "unexpected adapter keys" in str(w.message)
        ]
        assert not load_warnings, f"Unexpected adapter load warnings: {load_warnings}"

        lora_b_params = [(n, p) for n, p in loaded.named_parameters() if "lora_B" in n]
        assert len(lora_b_params) == 3
        assert all(p.abs().sum().item() > 0 for _, p in lora_b_params)

        with torch.inference_mode():
            logits_peft = loaded(input_ids=inputs).logits
        assert torch.allclose(logits_peft, logits_tf, atol=1e-5, rtol=1e-5)

    def test_clip_prefix_removal_applied_and_undone_by_target_model_keys(self, tmp_path):
        # Verify both directions of the prefix-removal undo check:
        # 1) On CLIPTextModelWithProjection (`text_model.` exists on the target model), removing `text_model.` must be
        #    undone for both `inject_adapter_in_model` and `PeftModel.from_pretrained`.
        # 2) On CLIPTextModel (`text_model.` does NOT exist on the target model), removing `text_model.` from an old
        #    checkpoint must be kept rather than erroneously undone.
        cfg = CLIPTextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            bos_token_id=1,
            eos_token_id=2,
        )

        # Case 1: CLIPTextModelWithProjection preserves `text_model.`
        proj_model = CLIPTextModelWithProjection(cfg).eval()
        inject_adapter_in_model(LoraConfig(target_modules=["q_proj", "v_proj"]), proj_model)
        sd_proj = {k: torch.ones_like(v) * 5.0 for k, v in get_peft_model_state_dict(proj_model).items()}
        res_proj = set_peft_model_state_dict(proj_model, sd_proj)
        assert not res_proj.unexpected_keys
        assert not any("lora" in k for k in res_proj.missing_keys)
        assert (proj_model.text_model.encoder.layers[0].self_attn.v_proj.lora_B.default.weight == 5.0).all()

        # Case 2: CLIPTextModel strips `text_model.` from an old-prefix checkpoint
        text_model = CLIPTextModel(cfg).eval()
        inject_adapter_in_model(LoraConfig(target_modules=["q_proj", "v_proj"]), text_model)
        sd_old_prefix = {
            f"text_model.{k}": torch.ones_like(v) * 7.0 for k, v in get_peft_model_state_dict(text_model).items()
        }
        res_text = set_peft_model_state_dict(text_model, sd_old_prefix)
        assert not res_text.unexpected_keys
        assert not any("lora" in k for k in res_text.missing_keys)
        assert (text_model.encoder.layers[0].self_attn.v_proj.lora_B.default.weight == 7.0).all()
