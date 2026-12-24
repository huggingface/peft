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
import importlib.machinery
import importlib.metadata
import importlib.util
import itertools
import math
import platform
import re
import warnings
from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from huggingface_hub import snapshot_download
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file
from scipy import stats
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    DistilBertConfig,
    DistilBertForSequenceClassification,
    LlamaConfig,
    LlamaForSequenceClassification,
)
from transformers.pytorch_utils import Conv1D

from peft import (
    ActivationSteeringConfig,
    AdaLoraConfig,
    AdamssConfig,
    BayesianLoraConfig,
    BeftConfig,
    BOFTConfig,
    C3AConfig,
    DeloraConfig,
    EvaConfig,
    FrodConfig,
    GraloraConfig,
    HiraConfig,
    HRAConfig,
    IA3Config,
    KasaConfig,
    LilyConfig,
    LoftQConfig,
    LoKrConfig,
    LoraConfig,
    MissConfig,
    MultitaskPromptTuningConfig,
    OFTConfig,
    PacaConfig,
    PeanutConfig,
    PeftMixedModel,
    PeftModel,
    PeftModelForCausalLM,
    PeftModelForFeatureExtraction,
    PeftModelForQuestionAnswering,
    PeftModelForSeq2SeqLM,
    PeftModelForSequenceClassification,
    PeftModelForTokenClassification,
    PeftWarning,
    PrefixTuningConfig,
    PromptTuningConfig,
    PsoftConfig,
    RoadConfig,
    ShadowConfig,
    ShiraConfig,
    SupertuningConfig,
    TinyLoraConfig,
    VBLoRAConfig,
    VeloraConfig,
    VeraConfig,
    WaveFTConfig,
    get_peft_model,
    get_peft_model_state_dict,
    inject_adapter_in_model,
    set_peft_model_state_dict,
)
from peft.import_utils import is_torchao_available
from peft.mapping import PEFT_TYPE_TO_PREFIX_MAPPING
from peft.tuners.lokr.layer import LoKrLayer
from peft.tuners.lora.astra import preprocess_astra
from peft.tuners.lora.config import AstraConfig, CordaConfig, LoraGAConfig
from peft.tuners.lora.corda import preprocess_corda
from peft.tuners.lora.layer import LoraLayer
from peft.tuners.lora.loraga import preprocess_loraga
from peft.tuners.paca.layer import PacaLayer
from peft.utils import infer_device
from peft.utils.hotswap import hotswap_adapter, prepare_model_for_compiled_hotswap
from peft.utils.other import ModulesToSaveWrapper

from .testing_utils import hub_online_once, require_bitsandbytes, require_deterministic_for_xpu


try:
    from huggingface_hub.utils import reset_sessions
except ImportError:
    # this function was removed in hfh v1.0.0
    reset_sessions = None


# On macOS, float32 matmuls go through Accelerate (CPU) or MPS, whose rounding can slightly exceed 1e-6 when comparing a
# model with mutated base weights (PiSSA, OLoRA, CorDA) to the original or converted model
MUTATED_BASE_TOL = 1e-5 if platform.system() == "Darwin" else 1e-6


class TestLoraInitialization:
    """Test class to check the initialization of LoRA adapters."""

    torch_device = infer_device()

    def get_uniform(self, amin, amax, size=(10000,)):
        unif = torch.distributions.uniform.Uniform(amin, amax)
        samples = unif.sample(size)
        return samples

    def get_normal(self, mean, std, size=(10000,)):
        normal = torch.distributions.normal.Normal(mean, std)
        samples = normal.sample(size)
        return samples

    def get_model(self, bias=True):
        class MyModule(nn.Module):
            def __init__(self):
                super().__init__()
                # choose a large weight so that averages are close to expected values
                self.linear = nn.Linear(1000, 1000, bias=bias)
                self.embed = nn.Embedding(1000, 1000)
                self.conv2d = nn.Conv2d(100, 100, 3, bias=bias)

            def forward(self, x):
                x_int = (100 * x).int()
                x_4d = x.flatten().reshape(1, 100, 10, 10)
                return self.linear(x), self.embed(x_int), self.conv2d(x_4d)

        return MyModule().eval().to(self.torch_device)

    @pytest.fixture
    def data(self):
        return torch.rand(10, 1000).to(self.torch_device)

    def test_lora_linear_init_default(self):
        # default is True
        torch.manual_seed(0)

        model = self.get_model()
        config = LoraConfig(target_modules=["linear"])
        model = get_peft_model(model, config)
        weight_A = model.linear.lora_A["default"].weight
        weight_B = model.linear.lora_B["default"].weight

        # use statistical test to check if weight A is from a uniform distribution
        unif = self.get_uniform(weight_A.min().item(), weight_A.max().item())
        _, p_value = stats.kstest(weight_A.detach().flatten().cpu().numpy(), unif.flatten().cpu().numpy())
        assert p_value > 0.5

        # check that weight A is *not* from a normal distribution
        normal = self.get_normal(weight_A.mean().item(), weight_A.std().item())
        _, p_value = stats.kstest(weight_A.detach().flatten().cpu().numpy(), normal.flatten().cpu().numpy())
        assert p_value < 0.05

        # check that weight B is zero
        assert (weight_B == 0.0).all()

    def test_lora_linear_init_gaussian(self):
        # use gaussian init
        torch.manual_seed(0)

        model = self.get_model()
        config = LoraConfig(target_modules=["linear"], init_lora_weights="gaussian")
        model = get_peft_model(model, config)
        weight_A = model.linear.lora_A["default"].weight
        weight_B = model.linear.lora_B["default"].weight

        # use statistical test to check if weight A is from a normal distribution
        normal = self.get_normal(0.0, 1 / config.r)
        _, p_value = stats.kstest(weight_A.detach().flatten().cpu().numpy(), normal.flatten().cpu().numpy())

        assert p_value > 0.5

        # check that weight A is *not* from a uniform distribution
        unif = self.get_uniform(weight_A.min().item(), weight_A.max().item())
        _, p_value = stats.kstest(weight_A.detach().flatten().cpu().numpy(), unif.flatten().cpu().numpy())
        assert p_value < 0.05

        # check that weight B is zero
        assert (weight_B == 0.0).all()

    def test_lora_linear_false(self):
        torch.manual_seed(0)

        model = self.get_model()
        config = LoraConfig(target_modules=["linear"], init_lora_weights=False)
        model = get_peft_model(model, config)
        weight_B = model.linear.lora_B["default"].weight

        # with init_lora_weights=False, weight B should *not* be zero. We don't care so much about the actual values
        # as long as they are not zero, in order to avoid identity transformation.
        assert not torch.allclose(weight_B, torch.zeros_like(weight_B))

    def test_lora_embedding_default(self):
        # embedding is initialized as a normal distribution, not kaiming uniform
        torch.manual_seed(0)

        model = self.get_model()
        config = LoraConfig(target_modules=["embed"])
        model = get_peft_model(model, config)
        weight_A = model.embed.lora_embedding_A["default"]
        weight_B = model.embed.lora_embedding_B["default"]

        # use statistical test to check if weight B is from a normal distribution
        normal = self.get_normal(0.0, 1.0)
        _, p_value = stats.kstest(weight_B.detach().flatten().cpu().numpy(), normal.flatten().cpu().numpy())
        assert p_value > 0.5

        # check that weight B is *not* from a uniform distribution
        unif = self.get_uniform(weight_B.min().item(), weight_B.max().item())
        _, p_value = stats.kstest(weight_B.detach().flatten().cpu().numpy(), unif.flatten().cpu().numpy())
        assert p_value < 0.05

        # check that weight A is zero
        assert (weight_A == 0.0).all()

    def test_lora_embedding_gaussian(self):
        # embedding does not change with init_lora_weights="gaussian" vs True
        torch.manual_seed(0)

        model = self.get_model()
        config = LoraConfig(target_modules=["embed"], init_lora_weights="gaussian")
        model = get_peft_model(model, config)
        weight_A = model.embed.lora_embedding_A["default"]
        weight_B = model.embed.lora_embedding_B["default"]

        # use statistical test to check if weight B is from a normal distribution
        normal = self.get_normal(0.0, 1.0)
        _, p_value = stats.kstest(weight_B.detach().flatten().cpu().numpy(), normal.flatten().cpu().numpy())
        assert p_value > 0.5

        # check that weight B is *not* from a uniform distribution
        unif = self.get_uniform(weight_B.min().item(), weight_B.max().item())
        _, p_value = stats.kstest(weight_B.detach().flatten().cpu().numpy(), unif.flatten().cpu().numpy())
        assert p_value < 0.05

        # check that weight A is zero
        assert (weight_A == 0.0).all()

    def test_lora_embedding_false(self):
        torch.manual_seed(0)

        model = self.get_model()
        config = LoraConfig(target_modules=["embed"], init_lora_weights=False)
        model = get_peft_model(model, config)
        weight_A = model.embed.lora_embedding_B["default"]

        # with init_lora_weights=False, weight A should *not* be zero. We don't care so much about the actual values
        # as long as they are not zero, in order to avoid identity transformation.
        assert not torch.allclose(weight_A, torch.zeros_like(weight_A))

    def test_lora_conv2d_default(self):
        # default is True
        torch.manual_seed(0)

        model = self.get_model()
        config = LoraConfig(target_modules=["conv2d"])
        model = get_peft_model(model, config)
        weight_A = model.conv2d.lora_A["default"].weight
        weight_B = model.conv2d.lora_B["default"].weight

        # use statistical test to check if weight A is from a uniform distribution
        unif = self.get_uniform(weight_A.min().item(), weight_A.max().item())
        _, p_value = stats.kstest(weight_A.detach().flatten().cpu().numpy(), unif.flatten().cpu().numpy())
        assert p_value > 0.5

        # check that weight A is *not* from a normal distribution
        normal = self.get_normal(weight_A.mean().item(), weight_A.std().item())
        _, p_value = stats.kstest(weight_A.detach().flatten().cpu().numpy(), normal.flatten().cpu().numpy())
        assert p_value < 0.05

        # check that weight B is zero
        assert (weight_B == 0.0).all()

    def test_lora_conv2d_init_gaussian(self):
        # use gaussian init
        torch.manual_seed(0)

        model = self.get_model()
        config = LoraConfig(target_modules=["conv2d"], init_lora_weights="gaussian")
        model = get_peft_model(model, config)
        weight_A = model.conv2d.lora_A["default"].weight
        weight_B = model.conv2d.lora_B["default"].weight

        # use statistical test to check if weight A is from a normal distribution
        normal = self.get_normal(0.0, 1 / config.r)
        _, p_value = stats.kstest(weight_A.detach().flatten().cpu().numpy(), normal.flatten().cpu().numpy())
        assert p_value > 0.5

        # check that weight A is *not* from a uniform distribution
        unif = self.get_uniform(weight_A.min().item(), weight_A.max().item())
        _, p_value = stats.kstest(weight_A.detach().flatten().cpu().numpy(), unif.flatten().cpu().numpy())
        assert p_value < 0.05

        # check that weight B is zero
        assert (weight_B == 0.0).all()

    def test_lora_conv2d_false(self):
        torch.manual_seed(0)

        model = self.get_model()
        config = LoraConfig(target_modules=["conv2d"], init_lora_weights=False)
        model = get_peft_model(model, config)
        weight_B = model.conv2d.lora_B["default"].weight

        # with init_lora_weights=False, weight B should *not* be zero. We don't care so much about the actual values
        # as long as they are not zero, in order to avoid identity transformation.
        assert not torch.allclose(weight_B, torch.zeros_like(weight_B))

    def test_lora_init_orthogonal(self):
        torch.manual_seed(0)

        model = self.get_model()
        config = LoraConfig(target_modules=["linear"], init_lora_weights="orthogonal")
        model = get_peft_model(model, config)

        weight_A = model.linear.lora_A["default"].weight
        weight_B = model.linear.lora_B["default"].weight

        assert not torch.allclose(weight_A, torch.zeros_like(weight_A))
        assert not torch.allclose(weight_B, torch.zeros_like(weight_B))
        assert (weight_B @ weight_A).abs().max() < 1e-6

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_lora_init_orthogonal_half_precision_dtype(self, dtype):
        try:
            torch.zeros(1, dtype=dtype)
        except Exception:
            pytest.skip(f"dtype {dtype} not supported on this system, skipping test")

        torch.manual_seed(0)

        model = self.get_model()
        config = LoraConfig(target_modules=["linear"], init_lora_weights="orthogonal")
        model = get_peft_model(model, config).to(dtype)

        weight_A = model.linear.lora_A["default"].weight
        weight_B = model.linear.lora_B["default"].weight

        assert weight_A.dtype == dtype
        assert weight_B.dtype == dtype

    def test_lora_init_orthogonal_odd_rank_raises(self):
        torch.manual_seed(0)

        model = self.get_model()
        config = LoraConfig(target_modules=["linear"], init_lora_weights="orthogonal", r=7)
        msg = "Orthogonal initialization requires the LoRA rank to be even, got 7 instead."
        with pytest.raises(ValueError, match=msg):
            get_peft_model(model, config)

    def test_lora_scaling_default(self):
        # default is True
        torch.manual_seed(0)

        model = self.get_model()

        # check scaling factor use_rslora=False
        config = LoraConfig(target_modules=["linear", "embed", "conv2d"], lora_alpha=3, r=16, use_rslora=False)
        model = get_peft_model(model, config)

        expected_scaling = config.lora_alpha / config.r

        assert model.linear.scaling["default"] == expected_scaling
        assert model.embed.scaling["default"] == expected_scaling
        assert model.conv2d.scaling["default"] == expected_scaling

    # testcase for bugfix for issue 2194
    def test_rank_alpha_pattern_override(self):
        torch.manual_seed(0)

        layer = self.get_model()
        model = nn.Sequential(layer, layer)
        config = LoraConfig(
            target_modules=["linear"],
            lora_alpha=1,
            r=8,
            use_rslora=False,
            rank_pattern={"linear": 8},
            alpha_pattern={"0.linear": 2},
        )
        model = get_peft_model(model, config)
        scaling_with_rank_pattern = model.model[0].linear.scaling

        layer = self.get_model()
        model = nn.Sequential(layer, layer)
        config = LoraConfig(
            target_modules=["linear"], lora_alpha=1, r=8, use_rslora=False, alpha_pattern={"0.linear": 2}
        )
        model = get_peft_model(model, config)
        scaling_without_rank_pattern = model.model[0].linear.scaling

        assert scaling_with_rank_pattern == scaling_without_rank_pattern

    def test_lora_pissa_linear_init_default(self, data):
        model = self.get_model()
        output = model(data)[0]

        config = LoraConfig(init_lora_weights="pissa", target_modules=["linear"])
        peft_model = get_peft_model(deepcopy(model), config)
        assert torch.allclose(output, peft_model(data)[0], atol=1e-06)

        config = LoraConfig(init_lora_weights="pissa_niter_16", target_modules=["linear"])
        peft_model = get_peft_model(deepcopy(model), config)
        assert torch.allclose(output, peft_model(data)[0], atol=1e-06)

    def test_lora_mica_linear_init_default(self, data):
        # MiCA initializes A=0 and B = bottom-r left singular vectors of W. Because A=0, the adapter contribution
        # B @ A is zero at init, so the forward output must equal the base model's output exactly.
        model = self.get_model()
        output = model(data)[0]

        config = LoraConfig(init_lora_weights="mica", target_modules=["linear"], r=8)
        peft_model = get_peft_model(deepcopy(model), config)

        weight_A = peft_model.base_model.linear.lora_A["default"].weight
        weight_B = peft_model.base_model.linear.lora_B["default"].weight

        # A must be zero
        assert torch.all(weight_A == 0)
        # B columns must be orthonormal (since they are left singular vectors)
        eye = torch.eye(weight_B.shape[1], device=weight_B.device, dtype=weight_B.dtype)
        assert torch.allclose(weight_B.t() @ weight_B, eye, atol=1e-4)
        # Output at init equals the base output
        assert torch.allclose(output, peft_model(data)[0], atol=1e-06)

    def test_lora_mica_embedding_init_default(self):
        class EmbeddingModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(7, 5)

            def forward(self, x):
                return self.embed(x)

        model = EmbeddingModel()
        data = torch.arange(7).unsqueeze(0)
        output = model(data)

        config = LoraConfig(init_lora_weights="mica", target_modules=["embed"], r=3)
        peft_model = get_peft_model(deepcopy(model), config)

        weight_A = peft_model.base_model.embed.lora_embedding_A["default"]
        weight_B = peft_model.base_model.embed.lora_embedding_B["default"]

        assert torch.all(weight_A == 0)
        eye = torch.eye(weight_B.shape[1], device=weight_B.device, dtype=weight_B.dtype)
        assert torch.allclose(weight_B.t() @ weight_B, eye, atol=1e-4)
        assert weight_A.requires_grad
        assert not weight_B.requires_grad
        assert torch.allclose(output, peft_model(data), atol=1e-06)

    def test_lora_mica_uses_minor_components(self):
        # Verify B equals the *minor* (smallest singular value) left singular vectors, not the major ones.
        torch.manual_seed(0)
        model = self.get_model()
        r = 8

        config = LoraConfig(init_lora_weights="mica", target_modules=["linear"], r=r)
        peft_model = get_peft_model(deepcopy(model), config)
        weight_B = peft_model.base_model.linear.lora_B["default"].weight.detach().cpu()

        # Reference SVD of the original weight
        W = model.linear.weight.detach().cpu().to(torch.float32)
        U, _S, _ = torch.linalg.svd(W, full_matrices=False)
        minor_U = U[:, -r:]
        major_U = U[:, :r]

        # B should span the same subspace as `minor_U` (column spans match up to sign/orthogonal mixing within
        # equal-singular-value groups). Equality of projectors is the right invariant.
        proj_B = weight_B @ weight_B.t()
        proj_minor = minor_U @ minor_U.t()
        proj_major = major_U @ major_U.t()
        assert torch.allclose(proj_B, proj_minor, atol=1e-4)
        assert not torch.allclose(proj_B, proj_major, atol=1e-2)

    def test_lora_mica_freezes_B(self):
        model = self.get_model()
        config = LoraConfig(init_lora_weights="mica", target_modules=["linear"], r=8)
        peft_model = get_peft_model(deepcopy(model), config)

        assert peft_model.base_model.linear.lora_A["default"].weight.requires_grad
        assert not peft_model.base_model.linear.lora_B["default"].weight.requires_grad

    def test_lora_mica_freezes_B_when_switching_adapters(self):
        class SimpleMlp(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(10, 10)
                self.fc2 = nn.Linear(10, 10)

            def forward(self, x):
                x = torch.relu(self.fc1(x))
                return self.fc2(x)

        def trainable_parameters(model):
            return [name for name, param in model.named_parameters() if param.requires_grad]

        config0 = LoraConfig(target_modules=["fc1"], init_lora_weights="mica", r=4)
        model = get_peft_model(SimpleMlp(), config0)
        assert trainable_parameters(model) == ["base_model.model.fc1.lora_A.default.weight"]

        config1 = LoraConfig(target_modules=["fc1", "fc2"], init_lora_weights="mica", r=4)
        model.add_adapter("other", config1)
        model.set_adapter("other")
        assert trainable_parameters(model) == [
            "base_model.model.fc1.lora_A.other.weight",
            "base_model.model.fc2.lora_A.other.weight",
        ]

        model.set_adapter("default")
        assert trainable_parameters(model) == ["base_model.model.fc1.lora_A.default.weight"]

        model.delete_adapter("other")
        assert "other" not in model.base_model.model.fc1.frozen_peft_weight_names
        assert "other" not in model.base_model.model.fc2.frozen_peft_weight_names
        config2 = LoraConfig(target_modules=["fc1"], r=4)
        model.add_adapter("other", config2)
        model.set_adapter("other")
        assert trainable_parameters(model) == [
            "base_model.model.fc1.lora_A.other.weight",
            "base_model.model.fc1.lora_B.other.weight",
        ]

    def test_lora_mica_rank_too_large_raises(self):
        class SimpleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(2, 3)

            def forward(self, x):
                return self.linear(x)

        config = LoraConfig(init_lora_weights="mica", target_modules=["linear"], r=3)
        with pytest.raises(ValueError, match="MiCA requires `r` <= min"):
            get_peft_model(SimpleModel(), config)

    def test_lora_nora_linear_init_default(self, data):
        torch.manual_seed(0)

        model = self.get_model()
        output = model(data)[0]

        config = LoraConfig(
            init_lora_weights="nora",
            target_modules=["linear"],
            r=8,
            lora_alpha=8,
            use_rslora=False,
        )
        peft_model = get_peft_model(deepcopy(model), config)

        weight_A = peft_model.base_model.linear.lora_A["default"].weight
        weight_B = peft_model.base_model.linear.lora_B["default"].weight

        # A columns have unit L2 norm and B is zero, so the adapter output is zero at init
        assert torch.allclose(weight_A.norm(dim=0), weight_A.new_ones(weight_A.shape[1]), atol=1e-5)
        assert torch.all(weight_B == 0)
        assert torch.allclose(output, peft_model(data)[0], atol=1e-6)

    def test_lora_nora_target_parameters(self):
        class LayerUsingParameter(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(10, 10))

            def forward(self, x):
                return x @ self.weight.t()

        class ModelUsingParameter(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = LayerUsingParameter()

            def forward(self, x):
                return self.layer(x)

        torch.manual_seed(0)
        model = ModelUsingParameter()
        data = torch.rand(5, 10)
        output = model(data)

        config = LoraConfig(
            init_lora_weights="nora",
            target_parameters=["layer.weight"],
            r=8,
            lora_alpha=8,
        )
        peft_model = get_peft_model(model, config)

        wrapper = peft_model.base_model.model.layer
        weight_A = wrapper.lora_A["default"].weight
        weight_B = wrapper.lora_B["default"].weight

        # A columns have unit L2 norm and B is zero, so the adapter output is zero at init
        assert torch.allclose(weight_A.norm(dim=0), weight_A.new_ones(weight_A.shape[1]), atol=1e-5)
        assert torch.all(weight_B == 0)
        assert torch.allclose(output, peft_model(data), atol=1e-6)

    def test_lora_nora_target_parameters_3d(self):
        class MoeLayerUsingParameter(nn.Module):
            # parameter layout is (num_experts, in_features, out_features)
            is_transposed = True

            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(3, 8, 6))

            def forward(self, x):
                return torch.einsum("eio,bi->beo", self.weight, x)

        class ModelUsingParameter(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = MoeLayerUsingParameter()

            def forward(self, x):
                return self.layer(x)

        torch.manual_seed(0)
        model = ModelUsingParameter()
        data = torch.rand(5, 8)
        output = model(data)

        r = 4
        config = LoraConfig(
            init_lora_weights="nora",
            target_parameters=["layer.weight"],
            r=r,
            lora_alpha=r,
        )
        peft_model = get_peft_model(model, config)

        wrapper = peft_model.base_model.model.layer
        assert wrapper.num_experts == 3
        weight_A = wrapper.lora_A["default"].weight
        weight_B = wrapper.lora_B["default"].weight

        # A stacks one (r, in_features) block per expert; each expert's columns must have unit L2 norm
        weight_A = weight_A.view(wrapper.num_experts, r, -1)
        norms = weight_A.norm(dim=1)
        assert torch.allclose(norms, norms.new_ones(norms.shape), atol=1e-5)
        assert torch.all(weight_B == 0)
        assert torch.allclose(output, peft_model(data), atol=1e-6)

    def test_lora_olora_linear_init_default(self, data):
        model = self.get_model()
        output = model(data)[0]

        # Both OLoRA and olora should work
        config = LoraConfig(init_lora_weights="OLoRA", target_modules=["linear"])
        peft_model = get_peft_model(deepcopy(model), config)
        assert torch.allclose(output, peft_model(data)[0], atol=MUTATED_BASE_TOL)

    def test_lora_olora_init_conv1d(self):
        # GPT-2 uses transformers' Conv1D, which stores the weight as (in_features, out_features), see #3996
        model_id = "peft-internal-testing/tiny-random-gpt2"
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id).to(self.torch_device).eval()
        input_ids = torch.tensor([[1, 2, 3, 4]], device=self.torch_device)
        with torch.no_grad():
            output = model(input_ids).logits

        # c_attn and c_fc are rectangular, the c_proj of the attention is square
        config = LoraConfig(
            init_lora_weights="olora", target_modules=["c_attn", "c_fc", "c_proj"], fan_in_fan_out=True
        )
        peft_model = get_peft_model(model, config)
        with torch.no_grad():
            assert torch.allclose(output, peft_model(input_ids).logits, atol=1e-06)
            assert torch.allclose(output, peft_model.merge_and_unload()(input_ids).logits, atol=1e-06)

    def test_lora_ga_stable_init_conv1d(self):
        # The output at init is unchanged either way, so compare B with an equivalent nn.Linear: stable scaling
        # must use out_features, not the first dim of Conv1D's (in_features, out_features) weight, see #3996
        torch.manual_seed(0)
        conv = nn.Sequential(Conv1D(16, 8))
        linear = nn.Sequential(nn.Linear(8, 16))
        with torch.no_grad():
            linear[0].weight.copy_(conv[0].weight.T)
            linear[0].bias.copy_(conv[0].bias)
        data, labels = torch.randn(4, 8), torch.randn(4, 16)

        lora_B = []
        for model, fan_in_fan_out in [(conv, True), (linear, False)]:
            config = LoraConfig(
                init_lora_weights="lora_ga",
                lora_ga_config=LoraGAConfig(scale="stable"),
                target_modules=["0"],
                r=2,
                fan_in_fan_out=fan_in_fan_out,
            )
            preprocess_loraga(model, config, train_step=lambda m=model: (m(data) - labels).square().mean().backward())
            peft_model = get_peft_model(model, config)
            lora_B.append(peft_model.base_model.model[0].lora_B["default"].weight)
        torch.testing.assert_close(lora_B[0], lora_B[1])

    @pytest.mark.parametrize("bd_target", ["target_modules_bd_a", "target_modules_bd_b"])
    def test_lora_bdlora_init_conv1d(self, bd_target):
        # BD-LoRA must not rely on in_features/out_features of the base layer, which Conv1D lacks, see #3996
        model_id = "peft-internal-testing/tiny-random-gpt2"
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id).to(self.torch_device).eval()
        input_ids = torch.tensor([[1, 2, 3, 4]], device=self.torch_device)
        with torch.no_grad():
            output = model(input_ids).logits

        target_modules = ["c_attn", "c_fc", "c_proj"]
        config = LoraConfig(
            target_modules=target_modules, fan_in_fan_out=True, use_bdlora={bd_target: target_modules, "nblocks": 2}
        )
        peft_model = get_peft_model(model, config)
        with torch.no_grad():
            assert torch.allclose(output, peft_model(input_ids).logits, atol=1e-06)
            assert torch.allclose(output, peft_model.merge_and_unload()(input_ids).logits, atol=1e-06)

    @require_bitsandbytes
    def test_lora_loftq_init_conv1d(self):
        # LoftQ must quantize and decompose Conv1D's weight in the nn.Linear layout, see #3996
        model_id = "peft-internal-testing/tiny-random-gpt2"
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id).to(self.torch_device).eval()
        input_ids = torch.tensor([[1, 2, 3, 4]], device=self.torch_device)

        # c_attn and c_fc are rectangular, so swapped A/B shapes would fail in the forward pass
        config = LoraConfig(
            init_lora_weights="loftq",
            loftq_config=LoftQConfig(loftq_bits=4),
            target_modules=["c_attn", "c_fc"],
            fan_in_fan_out=True,
        )
        peft_model = get_peft_model(model, config)
        lora_layers = [module for module in peft_model.modules() if isinstance(module, LoraLayer)]
        assert lora_layers
        for layer in lora_layers:
            assert layer.lora_A["default"].weight.shape == (config.r, layer.in_features)
            assert layer.lora_B["default"].weight.shape == (layer.out_features, config.r)
        with torch.no_grad():
            peft_model(input_ids)

    @pytest.mark.parametrize(
        "layer_cls, args", [(nn.Embedding, (10, 4)), (nn.Conv1d, (3, 4, 2)), (nn.Conv2d, (3, 4, 3))]
    )
    def test_lora_loftq_init_unsupported_layer_falls_back(self, layer_cls, args):
        # LoftQ only supports linear layers, other layers use the default init, same as for LoRA-GA
        model = nn.Sequential(layer_cls(*args)).to(self.torch_device)
        weight = model[0].weight.detach().clone()
        config = LoraConfig(init_lora_weights="loftq", loftq_config=LoftQConfig(loftq_bits=4), target_modules=["0"])
        peft_model = get_peft_model(model, config)
        assert torch.equal(peft_model.base_model.model[0].get_base_layer().weight, weight)

    @require_bitsandbytes
    def test_lora_loftq_init_target_parameters(self):
        model = nn.Sequential(nn.Linear(16, 8)).to(self.torch_device)
        weight = model[0].weight.detach().clone()
        config = LoraConfig(
            init_lora_weights="loftq", loftq_config=LoftQConfig(loftq_bits=4), target_parameters=["0.weight"]
        )
        peft_model = get_peft_model(model, config)
        # LoftQ replaced the base weight and initialized lora_B with non-zero values
        assert not torch.equal(peft_model.base_model.model[0].get_base_layer().weight, weight)
        assert peft_model.base_model.model[0].lora_B["default"].weight.abs().sum() > 0

    def test_lora_pissa_conversion_same_output_after_loading(self, data, tmp_path):
        model = self.get_model()
        output_base = model(data)[0]

        config = LoraConfig(init_lora_weights="pissa", target_modules=["linear"], r=8)
        peft_model = get_peft_model(deepcopy(model), config)
        # save the initial model
        peft_model.peft_config["default"].init_lora_weights = True
        peft_model.save_pretrained(tmp_path / "init-model")
        peft_model.peft_config["default"].init_lora_weights = "pissa"

        # modify the weights, or else the adapter performs an identity transformation
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        output_pissa = peft_model(data)[0]

        # sanity check
        tol = MUTATED_BASE_TOL
        assert not torch.allclose(output_base, output_pissa, atol=tol, rtol=tol)

        # save the model normally
        peft_model.save_pretrained(tmp_path / "pissa-model")
        model_loaded = PeftModel.from_pretrained(deepcopy(model), tmp_path / "pissa-model")
        output_loaded = model_loaded(data)[0]

        assert torch.allclose(output_pissa, output_loaded, atol=tol, rtol=tol)
        # sanity check: ranks should still be 8 as initially
        assert model_loaded.peft_config["default"].r == 8
        assert model_loaded.base_model.model.linear.lora_A["default"].weight.shape[0] == 8
        # sanity check: the base model weights were indeed changed
        assert not torch.allclose(
            model.linear.weight, model_loaded.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

        # save the model with conversion
        peft_config_keys_before = list(peft_model.peft_config.keys())
        peft_config_dict_before = peft_model.peft_config["default"].to_dict()
        peft_model.save_pretrained(
            tmp_path / "pissa-model-converted", path_initial_model_for_weight_conversion=tmp_path / "init-model"
        )
        peft_config_keys_after = list(peft_model.peft_config.keys())
        peft_config_dict_after = peft_model.peft_config["default"].to_dict()
        assert peft_config_keys_before == peft_config_keys_after
        assert peft_config_dict_before == peft_config_dict_after

        model_converted = PeftModel.from_pretrained(deepcopy(model), tmp_path / "pissa-model-converted")
        output_converted = model_converted(data)[0]

        assert torch.allclose(output_pissa, output_converted, atol=tol, rtol=tol)
        # rank should be double of what it was initially
        assert model_converted.peft_config["default"].r == 16
        assert model_converted.base_model.model.linear.lora_A["default"].weight.shape[0] == 16
        # base model weights should be the same as the initial model
        assert torch.allclose(
            model.linear.weight, model_converted.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

    def test_lora_pissa_conversion_same_output_after_loading_with_rank_pattern(self, data, tmp_path):
        # same as above, but using rank_pattern
        model = self.get_model()
        output_base = model(data)[0]

        # use rank_pattern here; note that since there is only a single linear layer, r is completely overridden
        config = LoraConfig(init_lora_weights="pissa", target_modules=["linear"], r=8, rank_pattern={"linear": 32})
        peft_model = get_peft_model(deepcopy(model), config)
        # save the initial model
        peft_model.peft_config["default"].init_lora_weights = True
        peft_model.save_pretrained(tmp_path / "init-model")
        peft_model.peft_config["default"].init_lora_weights = "pissa"

        # modify the weights, or else the adapter performs an identity transformation
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        output_pissa = peft_model(data)[0]

        # sanity check
        tol = MUTATED_BASE_TOL
        assert not torch.allclose(output_base, output_pissa, atol=tol, rtol=tol)

        # save the model normally
        peft_model.save_pretrained(tmp_path / "pissa-model")
        model_loaded = PeftModel.from_pretrained(deepcopy(model), tmp_path / "pissa-model")
        output_loaded = model_loaded(data)[0]

        assert torch.allclose(output_pissa, output_loaded, atol=tol, rtol=tol)
        # sanity check: ranks should still be 8 as initially
        assert model_loaded.peft_config["default"].r == 8
        assert model_loaded.base_model.model.linear.lora_A["default"].weight.shape[0] == 32
        # sanity check: the base model weights were indeed changed
        assert not torch.allclose(
            model.linear.weight, model_loaded.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

        # save the model with conversion
        peft_model.save_pretrained(
            tmp_path / "pissa-model-converted", path_initial_model_for_weight_conversion=tmp_path / "init-model"
        )
        model_converted = PeftModel.from_pretrained(deepcopy(model), tmp_path / "pissa-model-converted")
        output_converted = model_converted(data)[0]

        assert torch.allclose(output_pissa, output_converted, atol=tol, rtol=tol)
        # rank should be double of what it was initially
        assert model_converted.peft_config["default"].r == 16
        assert model_converted.base_model.model.linear.lora_A["default"].weight.shape[0] == 64
        # base model weights should be the same as the initial model
        assert torch.allclose(
            model.linear.weight, model_converted.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

    @pytest.mark.parametrize("init_lora_weights", ["pissa", "olora"])
    @pytest.mark.parametrize(
        "extra_config", [{"modules_to_save": ["embed"]}, {"trainable_token_indices": {"embed": [1, 2]}}]
    )
    def test_lora_init_conversion_keeps_non_lora_weights(self, init_lora_weights, extra_config, data, tmp_path):
        # Converting PiSSA/OLoRA to LoRA used to drop all weights that are not lora_A/lora_B, e.g. a trained
        # modules_to_save classifier, so that the converted checkpoint could not be loaded. See #4184.
        model = self.get_model()

        config = LoraConfig(init_lora_weights=init_lora_weights, target_modules=["linear"], r=8, **extra_config)
        peft_model = get_peft_model(deepcopy(model), config)
        peft_model.save_pretrained(tmp_path / "init-model")

        # modify the weights, or else the adapter performs an identity transformation
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        if "modules_to_save" in extra_config:
            peft_model.base_model.model.embed.modules_to_save["default"].weight.data *= 2.0
        else:
            peft_model.base_model.model.embed.token_adapter.trainable_tokens_delta["default"].data *= 2.0
        output_trained = peft_model(data)

        peft_model.save_pretrained(
            tmp_path / "converted-model", path_initial_model_for_weight_conversion=tmp_path / "init-model"
        )
        model_converted = PeftModel.from_pretrained(deepcopy(model), tmp_path / "converted-model")
        output_converted = model_converted(data)

        tol = MUTATED_BASE_TOL
        for output_expected, output in zip(output_trained, output_converted):
            assert torch.allclose(output_expected, output, atol=tol, rtol=tol)

    def test_lora_pissa_conversion_same_output_after_loading_with_alpha_pattern(self, data, tmp_path):
        # same as above, but using alpha_pattern
        model = self.get_model()
        output_base = model(data)[0]

        # use alpha_pattern here; note that since there is only a single linear layer, lora_alpha is completely
        # overridden
        config = LoraConfig(init_lora_weights="pissa", target_modules=["linear"], alpha_pattern={"linear": 5})
        peft_model = get_peft_model(deepcopy(model), config)
        # save the initial model
        peft_model.peft_config["default"].init_lora_weights = True
        peft_model.save_pretrained(tmp_path / "init-model")
        peft_model.peft_config["default"].init_lora_weights = "pissa"

        # modify the weights, or else the adapter performs an identity transformation
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        output_pissa = peft_model(data)[0]

        # sanity check
        tol = MUTATED_BASE_TOL
        assert not torch.allclose(output_base, output_pissa, atol=tol, rtol=tol)

        # save the model normally
        peft_model.save_pretrained(tmp_path / "pissa-model")
        model_loaded = PeftModel.from_pretrained(deepcopy(model), tmp_path / "pissa-model")
        output_loaded = model_loaded(data)[0]

        assert torch.allclose(output_pissa, output_loaded, atol=tol, rtol=tol)
        # sanity check: ranks should still be 8 as initially
        assert model_loaded.peft_config["default"].r == 8
        assert model_loaded.base_model.model.linear.lora_A["default"].weight.shape[0] == 8
        assert model_loaded.base_model.model.linear.scaling["default"] == 5 / 8
        # sanity check: the base model weights were indeed changed
        assert not torch.allclose(
            model.linear.weight, model_loaded.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

        # save the model with conversion
        peft_model.save_pretrained(
            tmp_path / "pissa-model-converted", path_initial_model_for_weight_conversion=tmp_path / "init-model"
        )
        model_converted = PeftModel.from_pretrained(deepcopy(model), tmp_path / "pissa-model-converted")
        output_converted = model_converted(data)[0]

        assert torch.allclose(output_pissa, output_converted, atol=tol, rtol=tol)
        # rank should be double of what it was initially
        assert model_converted.peft_config["default"].r == 16
        assert model_converted.base_model.model.linear.lora_A["default"].weight.shape[0] == 16
        assert model_converted.base_model.model.linear.scaling["default"] == 10 / 16
        # base model weights should be the same as the initial model
        assert torch.allclose(
            model.linear.weight, model_converted.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

    def test_lora_pissa_conversion_same_output_after_loading_with_rslora(self, data, tmp_path):
        model = self.get_model()
        output_base = model(data)[0]

        config = LoraConfig(init_lora_weights="pissa", target_modules=["linear"], r=8, use_rslora=True)
        peft_model = get_peft_model(deepcopy(model), config)
        # save the initial model
        peft_model.peft_config["default"].init_lora_weights = True
        peft_model.save_pretrained(tmp_path / "init-model")
        peft_model.peft_config["default"].init_lora_weights = "pissa"

        # modify the weights, or else the adapter performs an identity transformation
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        output_pissa = peft_model(data)[0]

        # sanity check
        tol = MUTATED_BASE_TOL
        assert not torch.allclose(output_base, output_pissa, atol=tol, rtol=tol)

        # save the model normally
        peft_model.save_pretrained(tmp_path / "pissa-model")
        model_loaded = PeftModel.from_pretrained(deepcopy(model), tmp_path / "pissa-model")
        output_loaded = model_loaded(data)[0]

        assert torch.allclose(output_pissa, output_loaded, atol=tol, rtol=tol)
        # sanity check: ranks should still be 8 as initially
        assert model_loaded.peft_config["default"].r == 8
        assert model_loaded.base_model.model.linear.lora_A["default"].weight.shape[0] == 8
        assert model_loaded.base_model.model.linear.scaling["default"] == 8 / (8**0.5)
        # sanity check: the base model weights were indeed changed
        assert not torch.allclose(
            model.linear.weight, model_loaded.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

        # save the model with conversion
        peft_model.save_pretrained(
            tmp_path / "pissa-model-converted", path_initial_model_for_weight_conversion=tmp_path / "init-model"
        )
        model_converted = PeftModel.from_pretrained(deepcopy(model), tmp_path / "pissa-model-converted")
        output_converted = model_converted(data)[0]

        assert torch.allclose(output_pissa, output_converted, atol=tol, rtol=tol)
        # rank should be double of what it was initially
        assert model_converted.peft_config["default"].r == 16
        assert model_converted.base_model.model.linear.lora_A["default"].weight.shape[0] == 16
        # same scale as before with a little bit of floating point imprecision
        assert model_converted.base_model.model.linear.scaling["default"] == pytest.approx(8 / (8**0.5))
        # base model weights should be the same as the initial model
        assert torch.allclose(
            model.linear.weight, model_converted.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

    def test_pissa_rank_pattern_and_rslora_raises(self, tmp_path):
        # it's not possible to determine the correct scale when using rslora with rank or alpha pattern, because the
        # scale is not stored in the state_dict
        model = self.get_model()
        config = LoraConfig(
            init_lora_weights="pissa", target_modules=["linear"], r=8, rank_pattern={"linear": 2}, use_rslora=True
        )
        peft_model = get_peft_model(model, config)
        peft_model.save_pretrained(tmp_path / "init-model")

        msg = re.escape("Passing `path_initial_model_for_weight_conversion` to `save_pretrained`")
        with pytest.raises(ValueError, match=msg):
            peft_model.save_pretrained(
                tmp_path / "pissa-model", path_initial_model_for_weight_conversion=tmp_path / "init-model"
            )

    def test_pissa_alpha_pattern_and_rslora_raises(self, tmp_path):
        # it's not possible to determine the correct scale when using rslora with rank or alpha pattern, because the
        # scale is not stored in the state_dict
        model = self.get_model()
        config = LoraConfig(
            init_lora_weights="pissa", target_modules=["linear"], r=8, alpha_pattern={"linear": 2}, use_rslora=True
        )
        peft_model = get_peft_model(model, config)
        peft_model.save_pretrained(tmp_path / "init-model")

        msg = re.escape("Passing `path_initial_model_for_weight_conversion` to `save_pretrained`")
        with pytest.raises(ValueError, match=msg):
            peft_model.save_pretrained(
                tmp_path / "pissa-model", path_initial_model_for_weight_conversion=tmp_path / "init-model"
            )

    def test_olora_conversion_same_output_after_loading(self, data, tmp_path):
        model = self.get_model()
        output_base = model(data)[0]

        config = LoraConfig(init_lora_weights="olora", target_modules=["linear"], r=8)
        peft_model = get_peft_model(deepcopy(model), config)
        # save the initial model
        peft_model.save_pretrained(tmp_path / "init-model")

        # modify the weights, or else the adapter performs an identity transformation
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        output_olora = peft_model(data)[0]

        # sanity check
        tol = MUTATED_BASE_TOL
        assert not torch.allclose(output_base, output_olora, atol=tol, rtol=tol)

        # save the model normally
        peft_model.save_pretrained(tmp_path / "olora-model")
        model_loaded = PeftModel.from_pretrained(deepcopy(model), tmp_path / "olora-model")
        output_loaded = model_loaded(data)[0]

        assert torch.allclose(output_olora, output_loaded, atol=tol, rtol=tol)
        # sanity check: ranks should still be 8 as initially
        assert model_loaded.peft_config["default"].r == 8
        assert model_loaded.base_model.model.linear.lora_A["default"].weight.shape[0] == 8
        # sanity check: the base model weights were indeed changed
        assert not torch.allclose(
            model.linear.weight, model_loaded.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

        # save the model with conversion
        peft_config_keys_before = list(peft_model.peft_config.keys())
        peft_config_dict_before = peft_model.peft_config["default"].to_dict()
        peft_model.save_pretrained(
            tmp_path / "olora-model-converted", path_initial_model_for_weight_conversion=tmp_path / "init-model"
        )
        peft_config_keys_after = list(peft_model.peft_config.keys())
        peft_config_dict_after = peft_model.peft_config["default"].to_dict()
        assert peft_config_keys_before == peft_config_keys_after
        assert peft_config_dict_before == peft_config_dict_after

        model_converted = PeftModel.from_pretrained(deepcopy(model), tmp_path / "olora-model-converted")
        output_converted = model_converted(data)[0]

        assert torch.allclose(output_olora, output_converted, atol=tol, rtol=tol)
        # rank should be double of what it was initially
        assert model_converted.peft_config["default"].r == 16
        assert model_converted.base_model.model.linear.lora_A["default"].weight.shape[0] == 16
        # base model weights should be the same as the initial model
        assert torch.allclose(
            model.linear.weight, model_converted.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

    def test_olora_conversion_same_output_after_loading_with_rank_pattern(self, data, tmp_path):
        # same as above, but using rank_pattern
        model = self.get_model()
        output_base = model(data)[0]

        # use rank_pattern here; note that since there is only a single linear layer, r is completely overridden
        config = LoraConfig(init_lora_weights="olora", target_modules=["linear"], r=8, rank_pattern={"linear": 32})
        peft_model = get_peft_model(deepcopy(model), config)
        # save the initial model
        peft_model.save_pretrained(tmp_path / "init-model")

        # modify the weights, or else the adapter performs an identity transformation
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        output_olora = peft_model(data)[0]

        # sanity check
        tol = MUTATED_BASE_TOL
        assert not torch.allclose(output_base, output_olora, atol=tol, rtol=tol)

        # save the model normally
        peft_model.save_pretrained(tmp_path / "olora-model")
        model_loaded = PeftModel.from_pretrained(deepcopy(model), tmp_path / "olora-model")
        output_loaded = model_loaded(data)[0]

        assert torch.allclose(output_olora, output_loaded, atol=tol, rtol=tol)
        # sanity check: ranks should still be 8 as initially
        assert model_loaded.peft_config["default"].r == 8
        assert model_loaded.base_model.model.linear.lora_A["default"].weight.shape[0] == 32
        # sanity check: the base model weights were indeed changed
        assert not torch.allclose(
            model.linear.weight, model_loaded.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

        # save the model with conversion
        peft_model.save_pretrained(
            tmp_path / "olora-model-converted", path_initial_model_for_weight_conversion=tmp_path / "init-model"
        )
        model_converted = PeftModel.from_pretrained(deepcopy(model), tmp_path / "olora-model-converted")
        output_converted = model_converted(data)[0]

        assert torch.allclose(output_olora, output_converted, atol=tol, rtol=tol)
        # rank should be double of what it was initially
        assert model_converted.peft_config["default"].r == 16
        assert model_converted.base_model.model.linear.lora_A["default"].weight.shape[0] == 64
        # base model weights should be the same as the initial model
        assert torch.allclose(
            model.linear.weight, model_converted.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

    def test_olora_conversion_same_output_after_loading_with_alpha_pattern(self, data, tmp_path):
        # same as above, but using alpha_pattern
        model = self.get_model()
        output_base = model(data)[0]

        # use alpha_pattern here; note that since there is only a single linear layer, lora_alpha is completely
        # overridden
        config = LoraConfig(init_lora_weights="olora", target_modules=["linear"], alpha_pattern={"linear": 5})
        peft_model = get_peft_model(deepcopy(model), config)
        # save the initial model
        peft_model.save_pretrained(tmp_path / "init-model")

        # modify the weights, or else the adapter performs an identity transformation
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        output_olora = peft_model(data)[0]

        # sanity check
        tol = MUTATED_BASE_TOL
        assert not torch.allclose(output_base, output_olora, atol=tol, rtol=tol)

        # save the model normally
        peft_model.save_pretrained(tmp_path / "olora-model")
        model_loaded = PeftModel.from_pretrained(deepcopy(model), tmp_path / "olora-model")
        output_loaded = model_loaded(data)[0]

        assert torch.allclose(output_olora, output_loaded, atol=tol, rtol=tol)
        # sanity check: ranks should still be 8 as initially
        assert model_loaded.peft_config["default"].r == 8
        assert model_loaded.base_model.model.linear.lora_A["default"].weight.shape[0] == 8
        assert model_loaded.base_model.model.linear.scaling["default"] == 5 / 8
        # sanity check: the base model weights were indeed changed
        assert not torch.allclose(
            model.linear.weight, model_loaded.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

        # save the model with conversion
        peft_model.save_pretrained(
            tmp_path / "olora-model-converted", path_initial_model_for_weight_conversion=tmp_path / "init-model"
        )
        model_converted = PeftModel.from_pretrained(deepcopy(model), tmp_path / "olora-model-converted")
        output_converted = model_converted(data)[0]

        assert torch.allclose(output_olora, output_converted, atol=tol, rtol=tol)
        # rank should be double of what it was initially
        assert model_converted.peft_config["default"].r == 16
        assert model_converted.base_model.model.linear.lora_A["default"].weight.shape[0] == 16
        assert model_converted.base_model.model.linear.scaling["default"] == 10 / 16
        # base model weights should be the same as the initial model
        assert torch.allclose(
            model.linear.weight, model_converted.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

    def test_olora_conversion_same_output_after_loading_with_rslora(self, data, tmp_path):
        # same as above, but using alpha_pattern
        model = self.get_model()
        output_base = model(data)[0]

        config = LoraConfig(init_lora_weights="olora", target_modules=["linear"], r=8, use_rslora=True)
        peft_model = get_peft_model(deepcopy(model), config)
        # save the initial model
        peft_model.save_pretrained(tmp_path / "init-model")

        # modify the weights, or else the adapter performs an identity transformation
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        output_olora = peft_model(data)[0]

        # sanity check
        tol = MUTATED_BASE_TOL
        assert not torch.allclose(output_base, output_olora, atol=tol, rtol=tol)

        # save the model normally
        peft_model.save_pretrained(tmp_path / "olora-model")
        model_loaded = PeftModel.from_pretrained(deepcopy(model), tmp_path / "olora-model")
        output_loaded = model_loaded(data)[0]

        assert torch.allclose(output_olora, output_loaded, atol=tol, rtol=tol)
        # sanity check: ranks should still be 8 as initially
        assert model_loaded.peft_config["default"].r == 8
        assert model_loaded.base_model.model.linear.lora_A["default"].weight.shape[0] == 8
        assert model_loaded.base_model.model.linear.scaling["default"] == 8 / (8**0.5)
        # sanity check: the base model weights were indeed changed
        assert not torch.allclose(
            model.linear.weight, model_loaded.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

        # save the model with conversion
        peft_model.save_pretrained(
            tmp_path / "olora-model-converted", path_initial_model_for_weight_conversion=tmp_path / "init-model"
        )
        model_converted = PeftModel.from_pretrained(deepcopy(model), tmp_path / "olora-model-converted")
        output_converted = model_converted(data)[0]

        assert torch.allclose(output_olora, output_converted, atol=tol, rtol=tol)
        # rank should be double of what it was initially
        assert model_converted.peft_config["default"].r == 16
        assert model_converted.base_model.model.linear.lora_A["default"].weight.shape[0] == 16
        # same scale as before with a little bit of floating point imprecision
        assert model_converted.base_model.model.linear.scaling["default"] == pytest.approx(8 / (8**0.5))
        # base model weights should be the same as the initial model
        assert torch.allclose(
            model.linear.weight, model_converted.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

    def test_olora_rank_pattern_and_rslora_raises(self, tmp_path):
        # it's not possible to determine the correct scale when using rslora with rank or alpha pattern, because the
        # scale is not stored in the state_dict
        model = self.get_model()
        config = LoraConfig(
            init_lora_weights="olora", target_modules=["linear"], r=8, rank_pattern={"linear": 2}, use_rslora=True
        )
        peft_model = get_peft_model(model, config)
        peft_model.save_pretrained(tmp_path / "init-model")

        msg = re.escape("Passing `path_initial_model_for_weight_conversion` to `save_pretrained`")
        with pytest.raises(ValueError, match=msg):
            peft_model.save_pretrained(
                tmp_path / "olora-model", path_initial_model_for_weight_conversion=tmp_path / "init-model"
            )

    def test_olora_alpha_pattern_and_rslora_raises(self, tmp_path):
        # it's not possible to determine the correct scale when using rslora with rank or alpha pattern, because the
        # scale is not stored in the state_dict
        model = self.get_model()
        config = LoraConfig(
            init_lora_weights="olora", target_modules=["linear"], r=8, alpha_pattern={"linear": 2}, use_rslora=True
        )
        peft_model = get_peft_model(model, config)
        peft_model.save_pretrained(tmp_path / "init-model")

        msg = re.escape("Passing `path_initial_model_for_weight_conversion` to `save_pretrained`")
        with pytest.raises(ValueError, match=msg):
            peft_model.save_pretrained(
                tmp_path / "olora-model", path_initial_model_for_weight_conversion=tmp_path / "init-model"
            )

    @pytest.mark.parametrize(
        "config_kwargs, should_warn",
        [
            # no warning
            ({"init_lora_weights": "pissa", "target_modules": ["linear"]}, False),
            ({"init_lora_weights": "pissa_niter_3", "target_modules": ["linear"]}, False),
            ({"init_lora_weights": "olora", "target_modules": ["linear"]}, False),
            ({"init_lora_weights": "pissa", "target_modules": ["linear"], "use_rslora": True}, False),
            ({"init_lora_weights": "pissa_niter_3", "target_modules": ["linear"], "use_rslora": True}, False),
            ({"init_lora_weights": "olora", "target_modules": ["linear"], "use_rslora": True}, False),
            ({"init_lora_weights": "pissa", "target_modules": ["linear"], "rank_pattern": {"linear": 8}}, False),
            (
                {"init_lora_weights": "pissa_niter_3", "target_modules": ["linear"], "rank_pattern": {"linear": 8}},
                False,
            ),
            ({"init_lora_weights": "olora", "target_modules": ["linear"], "rank_pattern": {"linear": 8}}, False),
            ({"init_lora_weights": "pissa", "target_modules": ["linear"], "alpha_pattern": {"linear": 8}}, False),
            (
                {"init_lora_weights": "pissa_niter_3", "target_modules": ["linear"], "alpha_pattern": {"linear": 8}},
                False,
            ),
            ({"init_lora_weights": "olora", "target_modules": ["linear"], "alpha_pattern": {"linear": 8}}, False),
            # warning
            (
                {
                    "init_lora_weights": "pissa",
                    "target_modules": ["linear"],
                    "use_rslora": True,
                    "rank_pattern": {"linear": 8},
                },
                True,
            ),
            (
                {
                    "init_lora_weights": "pissa_niter_3",
                    "target_modules": ["linear"],
                    "use_rslora": True,
                    "rank_pattern": {"linear": 8},
                },
                True,
            ),
            (
                {
                    "init_lora_weights": "olora",
                    "target_modules": ["linear"],
                    "use_rslora": True,
                    "rank_pattern": {"linear": 8},
                },
                True,
            ),
            (
                {
                    "init_lora_weights": "pissa",
                    "target_modules": ["linear"],
                    "use_rslora": True,
                    "alpha_pattern": {"linear": 8},
                },
                True,
            ),
            (
                {
                    "init_lora_weights": "pissa_niter_3",
                    "target_modules": ["linear"],
                    "use_rslora": True,
                    "alpha_pattern": {"linear": 8},
                },
                True,
            ),
            (
                {
                    "init_lora_weights": "olora",
                    "target_modules": ["linear"],
                    "use_rslora": True,
                    "alpha_pattern": {"linear": 8},
                },
                True,
            ),
            (
                {
                    "init_lora_weights": "pissa",
                    "target_modules": ["linear"],
                    "use_rslora": True,
                    "rank_pattern": {"linear": 8},
                    "alpha_pattern": {"linear": 8},
                },
                True,
            ),
            (
                {
                    "init_lora_weights": "pissa_niter_3",
                    "target_modules": ["linear"],
                    "use_rslora": True,
                    "rank_pattern": {"linear": 8},
                    "alpha_pattern": {"linear": 8},
                },
                True,
            ),
            (
                {
                    "init_lora_weights": "olora",
                    "target_modules": ["linear"],
                    "use_rslora": True,
                    "rank_pattern": {"linear": 8},
                    "alpha_pattern": {"linear": 8},
                },
                True,
            ),
        ],
    )
    def test_lora_config_pissa_olora_warns(self, config_kwargs, should_warn, recwarn):
        # Using post training conversion of modified base weights to restore their initial values (PiSSA, OLoRA) cannot
        # be correctly done when using rslora + rank_pattern/alpha_pattern. We can't really know if the user intends
        # this when they'll eventually call save_pretrained (i.e. if they'll pass
        # path_initial_model_for_weight_conversionl). Therefore, we only warn but don't raise an error here.
        msg = re.escape("Using Rank-Stabilized LoRA with rank_pattern/alpha_pattern and post-training conversion")
        if should_warn:
            LoraConfig(**config_kwargs)
            assert len(recwarn.list) == 1
            with pytest.warns(UserWarning, match=msg):
                LoraConfig(**config_kwargs)
        else:
            LoraConfig(**config_kwargs)
            assert not recwarn.list

    @pytest.mark.parametrize("init_method", ["pissa", "olora"])
    @pytest.mark.parametrize("pissa_olora_loaded_first", [False, True])
    def test_load_pissa_olora_with_other_adapter_warns(self, init_method, pissa_olora_loaded_first, recwarn, tmp_path):
        # Since PiSSA/OLoRA modifies the base weights, it should not be combined with other adapters. Check for a
        # warning. See #2184.

        # create an adapter without PiSSA/OloRA
        model_id = "peft-internal-testing/tiny-random-OPTForCausalLM"
        model = AutoModelForCausalLM.from_pretrained(model_id)
        model = get_peft_model(model, LoraConfig(init_lora_weights=True))
        model.save_pretrained(tmp_path / "adapter0")
        del model

        # create a model with PiSSA/OLoRA
        model = AutoModelForCausalLM.from_pretrained(model_id)
        model = get_peft_model(model, LoraConfig(init_lora_weights=init_method))
        model.save_pretrained(tmp_path / "adapter1")
        del model

        # load the model
        if pissa_olora_loaded_first:
            path0, path1 = tmp_path / "adapter1", tmp_path / "adapter0"
        else:
            path0, path1 = tmp_path / "adapter0", tmp_path / "adapter1"

        model = AutoModelForCausalLM.from_pretrained(model_id)
        model = PeftModel.from_pretrained(model, path0)
        model = model.load_adapter(path1, adapter_name="other")

        if init_method == "pissa":
            msg = "PiSSA changes the base weights of the model and should thus not be used with other adapters"
        else:
            msg = "OLoRA changes the base weights of the model and should thus not be used with other adapters"
        assert any(str(w.message).startswith(msg) for w in recwarn.list)

    def test_lora_rslora_scaling(self):
        # default is True
        torch.manual_seed(0)

        model = self.get_model()

        # check scaling factor use_rslora=True
        config = LoraConfig(target_modules=["linear", "embed", "conv2d"], lora_alpha=3, r=16, use_rslora=True)
        model = get_peft_model(model, config)

        expected_scaling = config.lora_alpha / (config.r**0.5)

        assert model.linear.scaling["default"] == expected_scaling
        assert model.embed.scaling["default"] == expected_scaling
        assert model.conv2d.scaling["default"] == expected_scaling

    def test_lora_default_scaling_pattern(self):
        # default is True
        torch.manual_seed(0)

        model = self.get_model()

        # check scaling factor use_rslora=False with rank and alpha pattern
        config = LoraConfig(
            target_modules=["linear", "embed", "conv2d"],
            rank_pattern={"embed": 9, "conv2d": 16},
            alpha_pattern={"linear": 11, "conv2d": 13},
            lora_alpha=17,
            r=25,
            use_rslora=False,
        )
        model = get_peft_model(model, config)

        expected_scaling = {
            "linear": config.alpha_pattern["linear"] / config.r,
            "embed": config.lora_alpha / config.rank_pattern["embed"],
            "conv2d": config.alpha_pattern["conv2d"] / config.rank_pattern["conv2d"],
        }

        assert model.linear.scaling["default"] == expected_scaling["linear"]
        assert model.embed.scaling["default"] == expected_scaling["embed"]
        assert model.conv2d.scaling["default"] == expected_scaling["conv2d"]

    def test_lora_rslora_scaling_pattern(self):
        # default is True
        torch.manual_seed(0)

        model = self.get_model()

        # check scaling factor use_rslora=True with rank and alpha pattern
        config = LoraConfig(
            target_modules=["linear", "embed", "conv2d"],
            rank_pattern={"embed": 9, "conv2d": 16},
            alpha_pattern={"linear": 11, "conv2d": 13},
            lora_alpha=17,
            r=25,
            use_rslora=True,
        )
        model = get_peft_model(model, config)

        expected_scaling = {
            "linear": config.alpha_pattern["linear"] / (config.r**0.5),
            "embed": config.lora_alpha / (config.rank_pattern["embed"] ** 0.5),
            "conv2d": config.alpha_pattern["conv2d"] / (config.rank_pattern["conv2d"] ** 0.5),
        }

        assert model.linear.scaling["default"] == expected_scaling["linear"]
        assert model.embed.scaling["default"] == expected_scaling["embed"]
        assert model.conv2d.scaling["default"] == expected_scaling["conv2d"]

    def test_modules_to_save_targets_lora_layer_raises(self):
        # There is no good reason to have auxiliary modules to target a LoRA layer. As auxiliary modules are applied
        # *after* BaseTunerLayers, a possible way for this to happen accidentally is if the
        # modules_to_save/trainable_token_indices coincide with the adapter name, e.g. if the adapter name is "foobar",
        # we can have a module named model.base_model.model.self_attn.lora_A.foobar. If
        # modules_to_save/trainable_token_indices is also "foobar", there would be a match.
        # Note: Theoretically, a lot more PEFT methods support modules_to_save, so would have to be tested, but the code
        # path is the same for all of them, so only testing LoRA.
        model = self.get_model()

        config = LoraConfig(
            target_modules=["linear"],
            modules_to_save=["foobar"],
        )
        msg = (
            "You are trying to target a module with <class 'peft.utils.other.ModulesToSaveWrapper'> that is a child of "
            "<class 'peft.tuners.lora.layer.Linear'>. This is almost certainly not the intended behavior. Please "
            "ensure that the adapter name, 'foobar', does not conflict with any of the targeted modules."
        )
        with pytest.raises(ValueError, match=msg):
            get_peft_model(model, config, adapter_name="foobar")

    @pytest.mark.parametrize("modules_to_save", [["out"], ["A"], ["B"], ["out", "A"]])
    def test_modules_to_save_does_not_match_lora_submodule(self, modules_to_save):
        # modules_to_save is matched against module names. A name must not match a sub-module that the LoRA layer
        # created for itself, e.g. "out" must not match "linear.lora_dropout" and "A" must not match "linear.lora_A",
        # which used to raise a TypeError because those are nn.ModuleDicts. Only the real module is wrapped. See #3755.
        class MyModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(10, 10)
                self.out = nn.Linear(10, 2)
                self.A = nn.Linear(2, 2)
                self.B = nn.Linear(2, 2)

        config = LoraConfig(target_modules=["linear"], modules_to_save=modules_to_save)
        model = get_peft_model(MyModule(), config)

        wrapped = {name for name, module in model.named_modules() if isinstance(module, ModulesToSaveWrapper)}
        assert wrapped == {f"base_model.model.{name}" for name in modules_to_save}
        # the LoRA layer's own sub-modules are untouched
        lora_layer = model.base_model.model.linear
        assert isinstance(lora_layer.lora_A, nn.ModuleDict)
        assert isinstance(lora_layer.lora_B, nn.ModuleDict)
        assert isinstance(lora_layer.lora_dropout, nn.ModuleDict)

    def test_modules_to_save_requires_full_module_name(self):
        # modules_to_save matches whole module names, so "classifier" must not match "my_classifier".
        class MyModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(10, 10)
                self.classifier = nn.Linear(10, 2)
                self.my_classifier = nn.Linear(10, 2)

        config = LoraConfig(target_modules=["linear"], modules_to_save=["classifier"])
        model = get_peft_model(MyModule(), config)

        wrapped = {name for name, module in model.named_modules() if isinstance(module, ModulesToSaveWrapper)}
        assert wrapped == {"base_model.model.classifier"}

    def test_seq_cls_auto_modules_to_save_targets_expected_layers(self):
        # The classification head must still be auto-targeted for task_type="SEQ_CLS". DistilBERT is the relevant
        # case: its randomly initialized `pre_classifier` used to be wrapped only because "classifier" happened to be
        # a suffix of it, so it is now listed explicitly. See #3755.
        config = DistilBertConfig(vocab_size=100, dim=32, hidden_dim=64, n_layers=2, n_heads=2, num_labels=2)
        model = DistilBertForSequenceClassification(config)
        peft_config = LoraConfig(task_type="SEQ_CLS", target_modules=["q_lin", "v_lin"])
        model = get_peft_model(model, peft_config)

        wrapped = {name for name, module in model.named_modules() if isinstance(module, ModulesToSaveWrapper)}
        assert wrapped == {"base_model.model.classifier", "base_model.model.pre_classifier"}

    def test_trainable_token_indices_targets_lora_layer_raises(self):
        # Same test as test_modules_to_save_targets_lora_layer_raises, but using trainable_token_indices
        model = self.get_model()

        # check scaling factor use_rslora=True with rank and alpha pattern
        config = LoraConfig(target_modules=["embed"], trainable_token_indices={"foobar": [1, 2, 3]})
        msg = (
            "You are trying to target a module with <class 'peft.utils.other.TrainableTokensWrapper'> that is a child "
            "of <class 'peft.tuners.lora.layer.Embedding'>. This is almost certainly not the intended behavior. Please "
            "ensure that the adapter name, 'foobar', does not conflict with any of the targeted modules."
        )
        with pytest.raises(ValueError, match=msg):
            get_peft_model(model, config, adapter_name="foobar")

    def test_trainable_token_indices_targets_head_and_embedding(self):
        # targeting embedding and LM head explicitly, see #2863
        model_id = "peft-internal-testing/tiny-random-OPTForCausalLM"
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id)
            config = LoraConfig(trainable_token_indices={"lm_head": [0], "embed_tokens": [0]})
            get_peft_model(model, config)  # does not raise

    @require_deterministic_for_xpu
    def test_lora_use_dora_linear(self, data):
        # check that dora is a no-op when initialized
        torch.manual_seed(0)
        model = self.get_model()
        output_base, _, _ = model(data)

        # check scaling factor use_rslora=True
        config = LoraConfig(target_modules=["linear"], use_dora=True)
        model = get_peft_model(model, config)

        with model.disable_adapter():
            output_disabled, _, _ = model(data)
        output_dora, _, _ = model(data)

        assert torch.allclose(output_base, output_disabled)
        assert torch.allclose(output_base, output_dora)

    @require_deterministic_for_xpu
    def test_lora_use_dora_linear_init_false(self, data):
        # with init_lora_weights=False, dora should not be a no-op
        torch.manual_seed(0)
        model = self.get_model()
        output_base, _, _ = model(data)

        # check scaling factor use_rslora=True
        config = LoraConfig(target_modules=["linear"], use_dora=True, init_lora_weights=False)
        model = get_peft_model(model, config)

        with model.disable_adapter():
            output_disabled, _, _ = model(data)
        output_dora, _, _ = model(data)

        assert torch.allclose(output_base, output_disabled)
        assert not torch.allclose(output_base, output_dora)

    def test_lora_use_dora_with_megatron_core_raises(self):
        megatron_config = {"does-not": "matter-here"}
        with pytest.raises(ValueError, match="DoRA does not support megatron_core"):
            LoraConfig(target_modules=["linear"], use_dora=True, megatron_config=megatron_config)

    def test_bdlora_both_patterns_raises(self):
        bdlora_config = {"target_modules_bd_a": ["linear"], "target_modules_bd_b": ["linear"], "nblocks": 2}

        with pytest.raises(ValueError, match="Found overlapping modules in target_modules_bd lists"):
            LoraConfig(target_modules=["linear"], use_bdlora=bdlora_config)

    def test_bdlora_strict_matching_raises(self):
        model = self.get_model()

        bdlora_config = {
            "target_modules_bd_a": ["nonexistent"],
            "target_modules_bd_b": [],
            "nblocks": 2,
            "match_strict": True,
        }

        config = LoraConfig(target_modules=["linear"], use_bdlora=bdlora_config)

        with pytest.raises(ValueError, match="matches neither A nor B block-diagonal patterns"):
            get_peft_model(model, config)

    def test_bdlora_feature_size_non_divisible_by_blocksize_raises(self):
        model = self.get_model()
        bdlora_config = {
            "target_modules_bd_a": ["linear"],
            "target_modules_bd_b": [],
            "nblocks": 13,
            "match_strict": True,
        }
        config = LoraConfig(target_modules=["linear"], use_bdlora=bdlora_config)

        with pytest.raises(ValueError, match="not divisible by"):
            get_peft_model(model, config)

    @pytest.fixture
    def mha_cls(self):
        class ModelMha(nn.Module):
            def __init__(self, kdim=None, vdim=None):
                super().__init__()
                self.mha = nn.MultiheadAttention(10, 2, kdim=kdim, vdim=vdim)
                self.lin0 = nn.Linear(10, 2)
                self.sm = nn.LogSoftmax(dim=-1)

            def forward(self, X):
                X = X.float()
                X, _ = self.mha(X, X, X)
                X = self.lin0(X)
                X = self.sm(X)
                return X

        return ModelMha

    def test_mha_load_init_model_first(self, mha_cls):
        # This test used to fail and require a workaround, for more context, see:
        # https://github.com/huggingface/peft/pull/1324#issuecomment-2252473980
        # The workaround was that _restore_weights had to be called manually on lora.MHA layers in order to make loading
        # the state dict work. With recent changes, this workaround is no longer required, so that test has been
        # deleted.
        inputs = torch.rand(10, 10, 10)
        model = mha_cls()
        config = LoraConfig(target_modules=["mha"], init_lora_weights=False)
        model = get_peft_model(model, config).eval()
        restore_state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        del model

        model = mha_cls()
        model = get_peft_model(model, config)
        # the workaround used to be:
        # for module in model.modules():
        #     if isinstance(module, peft.tuners.lora.layer.MultiheadAttention):
        #         module._restore_weights()
        model(inputs)
        model.load_state_dict(restore_state_dict)

    def test_mha_with_separate_qkv_embed_raises(self, mha_cls):
        # passing different kdim and vdim results in separate parameters for q, k, v, which is not supported (yet)
        model = mha_cls(kdim=20, vdim=30)
        config = LoraConfig(target_modules=["mha"])
        msg = "Only same embed for query/key/value is supported as of now for MultiheadAttention"
        with pytest.raises(ValueError, match=msg):
            get_peft_model(model, config)

    def test_mha_with_dora_raises(self, mha_cls):
        model = mha_cls()
        config = LoraConfig(target_modules=["mha"], use_dora=True)
        msg = re.escape("MultiheadAttention does not support DoRA (yet), please set use_dora to False")
        with pytest.raises(ValueError, match=msg):
            get_peft_model(model, config)

    def test_mha_with_lora_bias_raises(self, mha_cls):
        # lora_bias is not supported for MHA, see #3935. Test both creating the layer and adding a second adapter.
        msg = re.escape("MultiheadAttention does not support lora_bias=True, please set lora_bias to False")
        with pytest.raises(ValueError, match=msg):
            get_peft_model(mha_cls(), LoraConfig(target_modules=["mha"], lora_bias=True))

        model = get_peft_model(mha_cls(), LoraConfig(target_modules=["mha"]))
        with pytest.raises(ValueError, match=msg):
            model.add_adapter("other", LoraConfig(target_modules=["mha"], lora_bias=True))

    def test_mha_with_loftq_raises(self, mha_cls):
        # LoftQ is not supported for MHA. Test both creating the layer and adding a second adapter.
        msg = re.escape("MultiheadAttention does not support init_lora_weights='loftq'")
        config = LoraConfig(target_modules=["mha"], init_lora_weights="loftq", loftq_config=LoftQConfig(loftq_bits=4))
        model = mha_cls()
        weight = model.mha.out_proj.weight.detach().clone()
        with pytest.raises(ValueError, match=msg):
            get_peft_model(model, config)
        # the error is raised before LoftQ can modify the base weights
        assert torch.equal(model.mha.out_proj.weight, weight)

        model = get_peft_model(mha_cls(), LoraConfig(target_modules=["mha"]))
        with pytest.raises(ValueError, match=msg):
            model.add_adapter("other", config)

    def test_mha_exposes_attributes(self, mha_cls):
        # MHA requires a bunch of attributes to be exposed, try to check them exhaustively here
        model = mha_cls()
        embed_dim = model.mha.embed_dim
        kdim = model.mha.kdim
        vdim = model.mha.vdim
        qkv_same_embed_dim = model.mha._qkv_same_embed_dim
        num_heads = model.mha.num_heads
        dropout = model.mha.dropout
        batch_first = model.mha.batch_first
        head_dim = model.mha.head_dim
        in_proj_weight = model.mha.in_proj_weight
        in_proj_bias = model.mha.in_proj_bias
        out_proj = model.mha.out_proj
        bias_k = model.mha.bias_k
        bias_v = model.mha.bias_v
        add_zero_attn = model.mha.add_zero_attn

        config = LoraConfig(target_modules=["mha"])
        peft_model = get_peft_model(model, config)
        assert peft_model.base_model.mha.embed_dim == embed_dim
        assert peft_model.base_model.mha.kdim == kdim
        assert peft_model.base_model.mha.vdim == vdim
        assert peft_model.base_model.mha._qkv_same_embed_dim == qkv_same_embed_dim
        assert peft_model.base_model.mha.num_heads == num_heads
        assert peft_model.base_model.mha.dropout == dropout
        assert peft_model.base_model.mha.batch_first == batch_first
        assert peft_model.base_model.mha.head_dim == head_dim
        if in_proj_weight is not None:
            assert torch.allclose(peft_model.base_model.mha.in_proj_weight, in_proj_weight)
        else:
            assert peft_model.base_model.mha.in_proj_weight is None
        if in_proj_bias is not None:
            assert torch.allclose(peft_model.base_model.mha.in_proj_bias, in_proj_bias)
        else:
            assert peft_model.base_model.mha.in_proj_bias is None
        assert peft_model.base_model.mha.out_proj is out_proj
        if bias_k is not None:
            assert torch.allclose(peft_model.base_model.mha.bias_k, bias_k)
        else:
            assert peft_model.base_model.mha.bias_k is None
        if bias_v is not None:
            assert torch.allclose(peft_model.base_model.mha.bias_v, bias_v)
        else:
            assert peft_model.base_model.mha.bias_v is None
        assert peft_model.base_model.mha.add_zero_attn == add_zero_attn

    def test_mha_merge_masks_method(self, mha_cls):
        # MHA requires a merge_masks method to be exposed, check that it works
        model = mha_cls()
        config = LoraConfig(target_modules=["mha"])
        peft_model = get_peft_model(model, config)

        attn_mask = torch.randint(0, 2, (10, 10))
        key_padding_mask = torch.randint(0, 2, (10, 10))
        query = torch.rand(10, 10, 10)
        merged_mask0, mask_type0 = model.mha.merge_masks(attn_mask, key_padding_mask, query)
        merged_mask1, mask_type1 = peft_model.base_model.mha.merge_masks(attn_mask, key_padding_mask, query)

        assert torch.allclose(merged_mask0, merged_mask1)
        assert mask_type0 == mask_type1

    @pytest.mark.parametrize("bias", ["none", "all", "lora_only", "invalid"])
    def test_lora_with_bias_argument(self, bias):
        model = self.get_model()
        config = LoraConfig(target_modules=["linear", "conv2d"], bias=bias)

        if bias == "invalid":
            with pytest.raises(NotImplementedError):
                get_peft_model(model, config)
            return

        model = get_peft_model(model, config)  # does not raise
        for name, param in model.named_parameters():
            if not name.endswith("bias"):
                continue
            if bias == "none":
                assert param.requires_grad is False
            elif bias == "all":
                assert param.requires_grad is True
            elif bias == "lora_only":
                # only layers targeted with target_modules
                assert param.requires_grad is ("linear" in name) or ("conv2d" in name)

    def test_lora_with_bias_extra_params(self):
        # lora with lora_bias=True
        model = self.get_model()
        config = LoraConfig(target_modules=["linear", "conv2d"], lora_bias=False)
        model_no_bias = get_peft_model(model, config)

        model = self.get_model()
        config = LoraConfig(target_modules=["linear", "conv2d"], lora_bias=True)
        model_bias = get_peft_model(model, config)

        # check that bias for LoRA B is set
        assert model_no_bias.base_model.model.linear.lora_B["default"].bias is None
        assert model_bias.base_model.model.linear.lora_B["default"].bias.shape == (1000,)
        assert model_no_bias.base_model.model.conv2d.lora_B["default"].bias is None
        assert model_bias.base_model.model.conv2d.lora_B["default"].bias.shape == (100,)

        # check that the same params are present except for the extra bias term
        params_no_bias = {name for name, _ in model_no_bias.named_parameters()}
        params_bias = {name for name, _ in model_bias.named_parameters()}
        extra_params = {
            "base_model.model.linear.lora_B.default.bias",
            "base_model.model.conv2d.lora_B.default.bias",
        }
        assert params_bias - params_no_bias == extra_params
        assert params_no_bias.issubset(params_bias)

    def test_lora_with_bias_embedding_raises(self):
        # lora with lora_bias=True is not supported for embedding layers
        model = self.get_model()
        config = LoraConfig(target_modules=["embed"], lora_bias=True)
        msg = "lora_bias=True is not supported for Embedding"
        with pytest.raises(ValueError, match=msg):
            get_peft_model(model, config)

    @pytest.mark.parametrize(
        "extra_kwargs",
        [
            {"use_dora": True},
            {"init_lora_weights": "eva"},
            {"init_lora_weights": "gaussian"},
            {"init_lora_weights": "loftq", "loftq_config": LoftQConfig()},
            {"init_lora_weights": "olora"},
            {"init_lora_weights": "pissa"},
            {"init_lora_weights": "pissa_niter_3"},
            {"init_lora_weights": "orthogonal"},
        ],
    )
    def test_lora_with_bias_incompatible_arguments(self, extra_kwargs):
        # some arguments don't work in conjunction with lora_bias and should raise
        # just check the common chunk of the error message
        msg = "The argument lora_bias=True is"
        with pytest.raises(ValueError, match=msg):
            LoraConfig(target_modules=["linear"], lora_bias=True, **extra_kwargs)

    def test_lora_linear_with_bias_when_base_layer_has_no_bias_warns(self):
        model = self.get_model(bias=False)
        config = LoraConfig(target_modules=["linear"], lora_bias=True)
        msg = re.escape("`lora_bias=True` was passed but the targeted layer of type Linear has no bias")
        with pytest.warns(PeftWarning, match=msg):
            get_peft_model(model, config)

    def test_lora_conv2d_with_bias_when_base_layer_has_no_bias_warns(self):
        model = self.get_model(bias=False)
        config = LoraConfig(target_modules=["conv2d"], lora_bias=True)
        msg = re.escape("`lora_bias=True` was passed but the targeted layer of type Conv2d has no bias")
        with pytest.warns(PeftWarning, match=msg):
            get_peft_model(model, config)

    def test_lora_incompatible_mamba_modules(self):
        # Ensure LoRA raises an error when applying to forbidden modules
        # ('out_proj', 'conv1d') in Mamba-based architectures like Falcon-Mamba tiny.
        model = AutoModelForCausalLM.from_pretrained("tiiuae/falcon-mamba-tiny-dev")

        config = LoraConfig(
            task_type="CAUSAL_LM",
            target_modules=["out_proj", "conv1d"],  # Forbidden modules for Mamba-based models
        )
        msg = "is incompatible with Mamba-based models"
        with pytest.raises(ValueError, match=msg):
            get_peft_model(model, config)

    def test_nemotron_h_has_defaults_and_blocks_mamba_modules(self):
        # Nemotron-H is a hybrid Mamba + Attention (+ MoE) architecture. It must
        # (a) have default target modules (the attention q/k/v/o_proj) so that
        # target_modules=None resolves without error, and (b) be treated as a
        # Mamba-based model so that targeting a Mamba mixer module such as
        # `out_proj` raises (see test_lora_incompatible_mamba_modules above).
        model_id = "peft-internal-testing/tiny-NemotronHForCausalLM-nano"
        with hub_online_once(model_id):
            # (a) target_modules=None falls back to the nemotron_h defaults
            # (q/k/v/o_proj attention projections), which exist -> does not raise
            model = AutoModelForCausalLM.from_pretrained(model_id)
            get_peft_model(model, LoraConfig(task_type="CAUSAL_LM"))  # does not raise

            # (b) nemotron_h is registered as a Mamba-based model, so targeting
            # the Mamba mixer's `out_proj` is forbidden and must raise
            model = AutoModelForCausalLM.from_pretrained(model_id)
            config = LoraConfig(task_type="CAUSAL_LM", target_modules=["out_proj"])
            msg = "is incompatible with Mamba-based models"
            with pytest.raises(ValueError, match=msg):
                get_peft_model(model, config)

    def get_model_conv2d_groups(self):
        class ModelConv2DGroups(nn.Module):
            """For testing when groups argument is used in conv layer"""

            def __init__(self):
                super().__init__()
                self.conv2d = nn.Conv2d(16, 32, 3, padding=1, groups=2)
                self.relu = nn.ReLU()
                self.flat = nn.Flatten()
                self.lin0 = nn.Linear(12800, 2)
                self.sm = nn.LogSoftmax(dim=-1)
                self.dtype = torch.float

            def forward(self, X):
                # This is ignoring input since main usage is for checking raising of error when peft is applied
                X = torch.arange(9 * 16 * 20 * 20).view([9, 16, 20, 20]).to(self.conv2d.weight.device)
                X = X.to(self.dtype)
                X = self.conv2d(X)
                X = self.relu(X)
                X = self.flat(X)
                X = self.lin0(X)
                X = self.sm(X)
                return X

        return ModelConv2DGroups().eval().to(self.torch_device)

    @pytest.mark.parametrize(
        "config_cls, config_kwargs",
        [
            pytest.param(LoraConfig, {"r": 8, "target_modules": ["conv2d"]}, id="lora with rank divisible by groups"),
            pytest.param(LoraConfig, {"r": 2, "target_modules": ["conv2d"]}, id="lora with rank equal to groups"),
            pytest.param(
                LoraConfig, {"r": 1, "target_modules": ["conv2d"]}, id="lora with rank not divisible by groups"
            ),
            pytest.param(
                LoraConfig,
                {"r": 8, "target_modules": ["conv2d"], "use_dora": True},
                id="dora with rank divisible by groups",
            ),
            pytest.param(
                LoraConfig,
                {"r": 2, "target_modules": ["conv2d"], "use_dora": True},
                id="dora with rank equal to groups",
            ),
            pytest.param(
                LoraConfig,
                {"r": 1, "target_modules": ["conv2d"], "use_dora": True},
                id="dora with rank not divisible by groups",
            ),
        ],
    )
    def test_error_raised_if_rank_not_divisible_by_groups(self, config_cls, config_kwargs):
        # This test checks if error is raised when rank is not divisible by groups for conv layer since
        # currently, support is limited to conv layers where the rank is divisible by groups in lora and dora
        base_model = self.get_model_conv2d_groups()
        peft_config = config_cls(**config_kwargs)
        r = config_kwargs["r"]
        base_layer = base_model.conv2d
        groups = base_layer.groups
        if r % groups != 0:
            with pytest.raises(
                ValueError,
                match=(
                    f"Targeting a {base_layer.__class__.__name__} with groups={base_layer.groups} and rank {r}. "
                    "Currently, support is limited to conv layers where the rank is divisible by groups. "
                    "Either choose a different rank or do not target this specific layer."
                ),
            ):
                peft_model = get_peft_model(base_model, peft_config)
        else:
            # No error should be raised
            peft_model = get_peft_model(base_model, peft_config)

    def test_target_module_and_target_parameter_on_same_layer(self):
        # When targeting an nn.Parameter with LoRA using target_parameters, ensure that this is not already another LoRA
        # layer (i.e. avoid double wrapping).
        class MyModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(10, 10)

        base_model = MyModule()
        config = LoraConfig(target_modules=["linear"], target_parameters=["linear.weight"])
        msg = "Trying to wrap an `nn.Parameter` of layer 'linear' of type Linear, which is not a valid target."
        with pytest.raises(ValueError, match=msg):
            get_peft_model(base_model, config)

    @pytest.mark.parametrize("target_parameters", [["linear"], ["foobar"], ["foobar.weight"], ["foo", "bar"]])
    @pytest.mark.parametrize("target_modules", [None, [], ""])
    def test_valid_no_target_module_nor_target_parameter_match_raises(self, target_parameters, target_modules):
        model = self.get_model()
        config = LoraConfig(target_modules=target_modules, target_parameters=target_parameters)
        msg = re.escape(
            "No `target_modules` passed but also no `target_parameters` found. Please check the values for "
            "these arguments."
        )
        with pytest.raises(ValueError, match=msg):
            get_peft_model(model, config)

    def test_target_parameters_wrong_type_raises(self):
        # Check that target_parameters being a string raises a useful error message -- this is an easy mistake to make
        # because strings are allowed for target_modules
        model = self.get_model()
        msg = "`target_parameters` must be a list of strings or None."
        with pytest.raises(TypeError, match=msg):
            LoraConfig(target_parameters="linear.weight")

    def test_valid_target_parameters_invalid_target_modules_warns(self):
        model = self.get_model()
        config = LoraConfig(target_modules=["foobar"], target_parameters=["linear.weight"])
        msg = re.escape("target_modules={'foobar'} were set but no module was matched.")
        with pytest.warns(RuntimeWarning, match=msg):
            get_peft_model(model, config)

    def test_valid_target_modules_invalid_target_parameters_warns(self):
        model = self.get_model()
        config = LoraConfig(target_modules=["linear"], target_parameters=["foobar.weight"])
        msg = re.escape("target_parameters=['foobar.weight'] were set but no parameter was matched.")
        with pytest.warns(RuntimeWarning, match=msg):
            get_peft_model(model, config)

    def test_adding_multiple_adapters_with_same_target_parameters_works(self):
        # Multiple adapters that target the same set of parameters are supported.
        model = self.get_model()
        config = LoraConfig(target_modules=[], target_parameters=["linear.weight"])
        model = get_peft_model(model, config)
        # a second adapter targeting the same parameter(s) can be added
        config_other = LoraConfig(target_modules=[], target_parameters=["linear.weight"])
        model.add_adapter(adapter_name="other", peft_config=config_other)
        assert "other" in model.peft_config

    def test_adding_multiple_adapters_with_different_target_parameters_raises(self):
        # Multiple adapters that target a different set of parameters are not supported -- all adapters that use
        # target_parameters on the same model must target the same set of parameters. This is because the information
        # which parameter is targeted is not stored in the state_dict itself (remember: if we target multiple parameters
        # on the same module, we solve that by nesting, which means that the nesting level encodes which parameter is
        # targeted). Therefore, if we had different adapters targeting different parameters, we would not be able to
        # tell which parameter is meant to be targeted.
        model = self.get_model()
        config = LoraConfig(target_modules=[], target_parameters=["linear.weight"])
        model = get_peft_model(model, config)
        config_other = LoraConfig(target_modules=[], target_parameters=["embed.weight"])
        msg = re.escape("all adapters must target the same set of parameters")
        with pytest.raises(ValueError, match=msg):
            model.add_adapter(adapter_name="other", peft_config=config_other)
        # the invalid config was not added
        assert "other" not in model.peft_config

    def test_loading_multiple_adapters_with_target_parameters_works(self, tmp_path):
        # A second adapter targeting the same parameter(s) can be loaded onto the model.
        model = self.get_model()
        config = LoraConfig(target_modules=[], target_parameters=["linear.weight"])
        model = get_peft_model(model, config)
        model.save_pretrained(tmp_path)

        model = self.get_model()
        model = PeftModel.from_pretrained(model, tmp_path)
        model.load_adapter(tmp_path, adapter_name="other")
        assert "other" in model.peft_config

    def test_multiple_configs_with_bias_raises(self, tmp_path):
        # There cannot be more than one config with bias != "none".
        # Note: This would need to be tested for all PEFT methods that support the bias parameter, but as this method
        # comes from BaseTuner, it's fine to only check LoRA.
        model = self.get_model()
        config0 = LoraConfig(target_modules=["linear"], bias="all")
        model = get_peft_model(model, config0)

        config1 = LoraConfig(target_modules=["linear"], bias="lora_only")
        msg = "supports only 1 adapter with bias. When using multiple adapters"
        with pytest.raises(ValueError, match=msg):
            model.add_adapter("other", config1)

        # the invalid peft config was not added
        assert len(model.peft_config) == 1

        # it's okay to add a config with bias="none" (the default)
        config2 = LoraConfig(target_modules=["linear"], bias="none")
        model.add_adapter("other", config2)  # does not raise

    def test_unmatched_alpha_pattern_key_warns(self):
        # Only LoRA is tested here, but the check lives in BaseTuner and therefore applies to every
        # pattern-consuming tuner. A key that matches no targeted module used to be silently ignored.
        with pytest.warns(RuntimeWarning, match="alpha_pattern.*did not match any targeted module"):
            get_peft_model(
                self.get_model(),
                LoraConfig(target_modules=["linear"], alpha_pattern={"typo_key": 100}),
            )

    def test_unmatched_rank_pattern_key_warns(self):
        with pytest.warns(RuntimeWarning, match="rank_pattern.*did not match any targeted module"):
            get_peft_model(
                self.get_model(),
                LoraConfig(target_modules=["linear"], rank_pattern={"some.other.path": 2}),
            )

    def test_matched_pattern_keys_do_not_warn(self):
        # Keys that genuinely suffix-match a targeted module must not trigger the warning.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            get_peft_model(
                self.get_model(),
                LoraConfig(
                    target_modules=["linear"],
                    alpha_pattern={"linear": 100},
                    rank_pattern={"linear": 2},
                ),
            )

        assert not [w for w in caught if "did not match any targeted module" in str(w.message)], (
            "matching pattern key should not warn"
        )

    def test_pattern_keys_matching_target_parameters_do_not_warn(self):
        # Pattern keys can refer to parameters targeted with target_parameters, e.g. MoE experts, see #3874
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = get_peft_model(
                self.get_model(),
                LoraConfig(
                    target_modules=[],
                    target_parameters=["linear.weight"],
                    rank_pattern={"linear.weight": 2},
                    alpha_pattern={"linear.weight": 100},
                ),
            )

        assert not [w for w in caught if "did not match any targeted module" in str(w.message)]
        assert model.base_model.model.linear.r["default"] == 2

    def test_partially_matched_pattern_warns_for_unmatched_keys_only(self):
        # When some keys match and others don't, the warning names exactly the unmatched ones.
        with pytest.warns(RuntimeWarning, match=r"\['typo_key'\]") as record:
            get_peft_model(
                self.get_model(),
                LoraConfig(
                    target_modules=["linear"],
                    alpha_pattern={"linear": 100, "typo_key": 100},
                    rank_pattern={"linear": 2, "other.typo": 2},
                ),
            )
        messages = [str(w.message) for w in record]
        assert any("alpha_pattern" in m and "typo_key" in m for m in messages)
        assert any("rank_pattern" in m and "other.typo" in m for m in messages)
        assert not any("linear" in m.split("ignored:")[1] for m in messages if "ignored:" in m)

    def test_misconfigured_second_adapter_warns_on_add_adapter(self):
        # A valid first adapter stays silent; adding a misconfigured second adapter warns.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = get_peft_model(
                self.get_model(),
                LoraConfig(
                    target_modules=["linear"],
                    alpha_pattern={"linear": 100},
                    rank_pattern={"linear": 2},
                ),
            )
        assert not [w for w in caught if "did not match any targeted module" in str(w.message)]

        with pytest.warns(RuntimeWarning, match="alpha_pattern.*did not match any targeted module"):
            model.add_adapter(
                "other",
                LoraConfig(target_modules=["linear"], alpha_pattern={"typo_key": 100}),
            )


class TestShadowInitialization:
    @pytest.mark.parametrize("other_task_type", ["SEQ_CLS", "CAUSAL_LM"])
    def test_adding_an_adapter_when_sequence_classification_is_present_raises(self, other_task_type):
        base_config = LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
        model = get_peft_model(
            LlamaForSequenceClassification(base_config),
            ShadowConfig(task_type="SEQ_CLS"),
        )

        msg = "does not support multiple adapters when any adapter uses sequence classification"
        with pytest.raises(ValueError, match=msg):
            model.add_adapter("other", ShadowConfig(task_type=other_task_type))

        assert "other" not in model.peft_config


class TestLokrInitialization:
    torch_device = infer_device()

    def get_model(self):
        class MyModule(nn.Module):
            def __init__(self):
                super().__init__()
                # Choose a large weight so that averages are close to expected values.
                self.linear = nn.Linear(1000, 1000)
                self.conv2d = nn.Conv2d(100, 100, 3)

            def forward(self, x):
                x_4d = x.flatten().reshape(1, 100, 10, 10)
                return self.linear(x), self.conv2d(x_4d)

        return MyModule().eval().to(self.torch_device)

    @pytest.fixture
    def data(self):
        return torch.rand(10, 1000).to(self.torch_device)

    @require_deterministic_for_xpu
    def test_lokr_linear_init_default(self, data):
        torch.manual_seed(0)

        model = self.get_model()
        output_before = model(data)[0]
        config = LoKrConfig(target_modules=["linear"])
        model = get_peft_model(model, config)
        output_after = model(data)[0]

        assert torch.allclose(output_before, output_after)

    def test_lokr_linear_init_false(self, data):
        torch.manual_seed(0)

        model = self.get_model()
        output_before = model(data)[0]
        config = LoKrConfig(target_modules=["linear"], init_weights=False)
        model = get_peft_model(model, config)
        output_after = model(data)[0]

        assert not torch.allclose(output_before, output_after)

    @require_deterministic_for_xpu
    def test_lokr_linear_init_lycoris(self, data):
        torch.manual_seed(0)

        model = self.get_model()
        output_before = model(data)[0]
        config = LoKrConfig(target_modules=["linear"], init_weights="lycoris")
        model = get_peft_model(model, config)
        output_after = model(data)[0]

        assert torch.allclose(output_before, output_after)

    def test_lokr_conv2d_init_default(self, data):
        torch.manual_seed(0)

        model = self.get_model()
        output_before = model(data)[1]
        config = LoKrConfig(target_modules=["conv2d"])
        model = get_peft_model(model, config)
        output_after = model(data)[1]

        assert torch.allclose(output_before, output_after)

    def test_lokr_conv2d_init_false(self, data):
        torch.manual_seed(0)

        model = self.get_model()
        output_before = model(data)[1]
        config = LoKrConfig(target_modules=["conv2d"], init_weights=False)
        model = get_peft_model(model, config)
        output_after = model(data)[1]

        assert not torch.allclose(output_before, output_after)

    def test_lokr_conv2d_init_lycoris(self, data):
        torch.manual_seed(0)

        model = self.get_model()
        output_before = model(data)[1]
        config = LoKrConfig(target_modules=["conv2d"], init_weights="lycoris")
        model = get_peft_model(model, config)
        output_after = model(data)[1]

        assert torch.allclose(output_before, output_after)


class TestAdaLoraInitialization:
    torch_device = infer_device()

    def test_adalora_target_modules_set(self):
        config = AdaLoraConfig(target_modules=["linear", "embed", "conv2d"], total_step=1)
        assert config.target_modules == {"linear", "embed", "conv2d"}

    def test_adalora_use_dora_raises(self):
        with pytest.raises(ValueError, match="ADALORA does not support DoRA"):
            AdaLoraConfig(use_dora=True, total_step=1)

    def test_adalora_loftq_config_raises(self):
        with pytest.raises(ValueError, match="ADALORA does not support LOFTQ"):
            AdaLoraConfig(init_lora_weights="loftq", loftq_config={"loftq": "config"}, total_step=1)

    def test_adalora_negative_orth_reg_weight_raises(self):
        msg = "`orth_reg_weight` should be greater than or equal to 0, but the value passed is -0.5"
        with pytest.raises(ValueError, match=re.escape(msg)):
            AdaLoraConfig(target_modules=["linear"], total_step=1, orth_reg_weight=-0.5)

    def test_adalora_conv2d_groups_raises(self):
        model = nn.Sequential(nn.Conv2d(4, 8, 3, groups=2))
        config = AdaLoraConfig(target_modules=["0"], total_step=1)
        with pytest.raises(ValueError, match="AdaLoRA does not support Conv2d layers with groups > 1"):
            get_peft_model(model, config)

    def get_model(self):
        class MyModule(nn.Module):
            def __init__(self):
                super().__init__()
                # choose a large weight so that averages are close to expected values
                self.linear = nn.Linear(1000, 1000)

            def forward(self, x):
                return self.linear(x)

        return MyModule().eval().to(self.torch_device)

    @pytest.fixture
    def data(self):
        return torch.rand(10, 1000).to(self.torch_device)

    @require_deterministic_for_xpu
    def test_adalora_default_init_identity(self, data):
        # default is True
        torch.manual_seed(0)

        model = self.get_model()
        output_before = model(data)
        config = AdaLoraConfig(target_modules=["linear"], total_step=1)
        model = get_peft_model(model, config)
        output_after = model(data)
        assert torch.allclose(output_before, output_after)


class TestAdamssInitialization:
    @pytest.mark.parametrize(
        "adamss_kwargs,message",
        [
            (
                {"mask_interval": 0},
                "`mask_interval` must be a positive integer when `use_asa=True`, got 0.",
            ),
            (
                {"init_warmup": 10, "final_warmup": 10},
                (
                    "`init_warmup` must be smaller than `final_warmup` when `use_asa=True` so that ASA has a "
                    "non-empty pruning ramp, got init_warmup=10 and final_warmup=10."
                ),
            ),
            (
                {"asa_target_subspaces": 0},
                "`asa_target_subspaces` must be a positive integer when `use_asa=True`, got 0.",
            ),
            (
                {"asa_schedule_exponent": 0.0},
                "`asa_schedule_exponent` must be a positive number when `use_asa=True`, got 0.0.",
            ),
        ],
    )
    def test_invalid_asa_schedule_raises(self, adamss_kwargs, message):
        kwargs = {"use_asa": True, "init_warmup": 0, "final_warmup": 100, "mask_interval": 10}
        kwargs.update(adamss_kwargs)
        with pytest.raises(ValueError, match=re.escape(message)):
            AdamssConfig(**kwargs)


class TestPromptTuningInitialization:
    torch_device = infer_device()

    def get_model(self):
        class MyModule(nn.Module):
            def __init__(self):
                super().__init__()
                # choose a large weight so that averages are close to expected values
                self.linear = nn.Linear(1000, 1000)
                self.embed = nn.Embedding(1000, 1000)
                self.conv2d = nn.Conv2d(100, 100, 3)

            def forward(self, x):
                x_int = (100 * x).int()
                x_4d = x.flatten().reshape(1, 100, 10, 10)
                return self.linear(x), self.embed(x_int), self.conv2d(x_4d)

        return MyModule().eval().to(self.torch_device)

    def test_use_prompt_tuning_init_text_raises(self):
        with pytest.raises(ValueError, match="When prompt_tuning_init='TEXT', tokenizer_name_or_path can't be None"):
            PromptTuningConfig(prompt_tuning_init="TEXT", prompt_tuning_init_text="prompt tuning init text")
        with pytest.raises(ValueError, match="When prompt_tuning_init='TEXT', prompt_tuning_init_text can't be None"):
            PromptTuningConfig(prompt_tuning_init="TEXT", tokenizer_name_or_path="t5-base")


class TestVeraInitialization:
    torch_device = infer_device()

    def get_model(self):
        class MLP(nn.Module):
            def __init__(self, bias=True):
                super().__init__()
                self.lin0 = nn.Linear(10, 20, bias=bias)
                self.lin1 = nn.Linear(20, 2, bias=bias)

            def forward(self, X):
                X = self.lin0(X)
                X = self.lin1(X)
                return X

        return MLP().to(self.torch_device)

    def test_vera_mixing_save_projection_raises(self):
        # it is unclear what the right thing to do would be if some adapters save the projection weights and some don't
        # so we better raise an error

        config0 = VeraConfig(target_modules=["lin0"], init_weights=False, save_projection=True)
        model = self.get_model()
        model = get_peft_model(model, config0)
        config1 = VeraConfig(target_modules=["lin0"], init_weights=False, save_projection=False)
        msg = re.escape(
            "VeRA projection weights must be saved for all adapters or none, but got multiple different values: "
            "[False, True]"
        )
        with pytest.raises(ValueError, match=msg):
            model.add_adapter("other", config1)

    def test_vera_add_second_adapter_with_incompatible_input_shape(self):
        config0 = VeraConfig(target_modules=["lin0"], r=8)
        config1 = VeraConfig(target_modules=["lin1"])

        base_model = self.get_model()
        lin0_in_feat = base_model.lin0.in_features
        lin1_in_feat = base_model.lin1.in_features
        model = get_peft_model(base_model, config0)
        # not full message but enough to identify the error
        msg = f"vera_A has a size of {lin0_in_feat} but {lin1_in_feat} or greater is required"
        with pytest.raises(ValueError, match=msg):
            model.add_adapter("other", config1)

    def test_vera_add_second_adapter_with_higher_rank(self):
        rank0 = 123
        rank1 = 456
        config0 = VeraConfig(target_modules=["lin0"], r=rank0)
        # second adapter has higher rank
        config1 = VeraConfig(target_modules=["lin0"], r=rank1)

        model = get_peft_model(self.get_model(), config0)
        # not full message but enough to identify the error
        msg = f"vera_A has a size of {rank0} but {rank1} or greater is required"
        with pytest.raises(ValueError, match=msg):
            model.add_adapter("other", config1)


class TestFrodInitialization:
    torch_device = infer_device()

    def get_model(self):
        class MLP(nn.Module):
            def __init__(self, bias=True):
                super().__init__()
                self.lin0 = nn.Linear(10, 20, bias=bias)
                self.lin1 = nn.Linear(20, 20, bias=bias)
                self.lin2 = nn.Linear(20, 2, bias=bias)

            def forward(self, X):
                X = self.lin0(X)
                X = self.lin1(X)
                X = self.lin2(X)
                return X

        return MLP().to(self.torch_device)

    def test_frod_multiple_adapters_same_prng_share_projection_buffers(self):
        torch.manual_seed(0)
        config0 = FrodConfig(target_modules=["lin1", "lin2"], init_weights=False)
        model = get_peft_model(self.get_model().cpu(), config0)

        config1 = FrodConfig(target_modules=["lin1", "lin2"], init_weights=False)
        model.add_adapter("other", config1)

        assert model.base_model.model.lin1.frod_V["default"].data_ptr() == (
            model.base_model.model.lin1.frod_V["other"].data_ptr()
        )
        assert model.base_model.model.lin1.frod_s_indices["default"].data_ptr() == (
            model.base_model.model.lin1.frod_s_indices["other"].data_ptr()
        )
        assert model.base_model.model.lin2.frod_V["default"].data_ptr() == (
            model.base_model.model.lin2.frod_V["other"].data_ptr()
        )
        assert model.base_model.model.lin2.frod_s_indices["default"].data_ptr() == (
            model.base_model.model.lin2.frod_s_indices["other"].data_ptr()
        )

    def test_frod_mixing_save_projection_raises(self):
        config0 = FrodConfig(target_modules=["lin0"], init_weights=False, save_projection=True)
        model = get_peft_model(self.get_model(), config0)

        config1 = FrodConfig(target_modules=["lin0"], init_weights=False, save_projection=False)
        msg = re.escape(
            "FRoD projection weights must be saved for all adapters or none, but got multiple different values: "
            "[False, True]"
        )
        with pytest.raises(ValueError, match=msg):
            model.add_adapter("other", config1)

    def test_frod_mixing_runtime_offload_base_weight_raises(self):
        config0 = FrodConfig(target_modules=["lin0"], init_weights=False)
        model = get_peft_model(self.get_model(), config0)

        config1 = FrodConfig(target_modules=["lin0"], init_weights=False, runtime_offload_base_weight=True)
        msg = re.escape(
            "FRoD runtime base-weight offloading must be enabled for all adapters or none, but got multiple "
            "different values: [False, True]"
        )
        with pytest.raises(ValueError, match=msg):
            model.add_adapter("other", config1)

    def test_frod_add_second_adapter_with_different_prng_key_raises(self):
        config0 = FrodConfig(target_modules=["lin0"], init_weights=False)
        model = get_peft_model(self.get_model(), config0)

        config1 = FrodConfig(target_modules=["lin0"], init_weights=False, projection_prng_key=123)
        msg = re.escape(
            "FRoD projection initialization key must be the same for all adapters. Got "
            "config.projection_prng_key=123 but previous config had 0."
        )
        with pytest.raises(ValueError, match=msg):
            model.add_adapter("other", config1)


class TestVeloraInitialization:
    @pytest.mark.parametrize(
        "config_kwargs, msg",
        [
            pytest.param({"num_groups": 0}, "`num_groups` should be positive, got 0.", id="num-groups"),
            pytest.param({"scale": 0.0}, "`scale` should be positive, got 0.0.", id="scale"),
            pytest.param(
                {"init_type": "unsupported"},
                "Unsupported `init_type` 'unsupported'. Supported values are 'batch_average_once', "
                "'batch_average', and 'random'.",
                id="init-type",
            ),
        ],
    )
    def test_velora_config_invalid_values_raise(self, config_kwargs, msg):
        with pytest.raises(ValueError, match=re.escape(msg)):
            VeloraConfig(**config_kwargs)


class TestBayesianLoraInitialization:
    @pytest.mark.parametrize(
        "config_kwargs, msg",
        [
            pytest.param(
                {"inducing_rows": 0},
                "`inducing_rows` and `inducing_cols` must be positive integers; got 0 and 9.",
                id="inducing-rows",
            ),
            pytest.param(
                {"inducing_cols": -1},
                "`inducing_rows` and `inducing_cols` must be positive integers; got 9 and -1.",
                id="inducing-cols",
            ),
            pytest.param({"prior_sd": 0.0}, "`prior_sd` must be positive; got 0.0.", id="prior-sd"),
            pytest.param({"max_lambda": 0.0}, "`max_lambda` must be positive or `None`; got 0.0.", id="max-lambda"),
            pytest.param(
                {"max_inducing_sd": -0.1},
                "`max_inducing_sd` must be positive or `None`; got -0.1.",
                id="max-inducing-sd",
            ),
            pytest.param(
                {"num_flow_layers": 0},
                "`num_flow_layers` must be a positive integer; got 0.",
                id="num-flow-layers",
            ),
            pytest.param(
                {"use_flow": False, "num_flow_layers": 2},
                "`num_flow_layers` is only used by the flow, but `use_flow=False`; got `num_flow_layers=2`.",
                id="num-flow-layers-without-flow",
            ),
            pytest.param(
                {"flow_hidden_features": 0},
                "`flow_hidden_features` must be a positive integer; got 0.",
                id="flow-hidden-features",
            ),
            pytest.param(
                {"use_flow": False, "flow_hidden_features": 16},
                "`flow_hidden_features` is only used by the flow, but `use_flow=False`; got "
                "`flow_hidden_features=16`.",
                id="flow-hidden-features-without-flow",
            ),
        ],
    )
    def test_bayesian_lora_config_invalid_values_raise(self, config_kwargs, msg):
        with pytest.raises(ValueError, match=re.escape(msg)):
            BayesianLoraConfig(**config_kwargs)

    def test_bayesian_lora_config_flow_defaults(self):
        # the defaults of the flow arguments depend on whether the flow is used
        config = BayesianLoraConfig()
        assert config.num_flow_layers == 1
        assert config.flow_hidden_features == 16

        config = BayesianLoraConfig(num_flow_layers=2, flow_hidden_features=8)
        assert config.num_flow_layers == 2
        assert config.flow_hidden_features == 8

        config = BayesianLoraConfig(use_flow=False)
        assert config.num_flow_layers is None
        assert config.flow_hidden_features is None

    def test_bayesian_lora_config_no_bounds(self):
        config = BayesianLoraConfig(max_lambda=None, max_inducing_sd=None)
        assert config.max_lambda is None
        assert config.max_inducing_sd is None

    @staticmethod
    def get_model(num_flow_layers):
        torch.manual_seed(0)
        config = LoraConfig(
            target_modules=["lin0"], bayesian_lora_config=BayesianLoraConfig(num_flow_layers=num_flow_layers)
        )
        base_model = nn.Sequential()
        base_model.add_module("lin0", nn.Linear(10, 20))
        return get_peft_model(base_model, config)

    @staticmethod
    def get_num_flow_params(model):
        return sum(p.numel() for n, p in model.named_parameters() if ".flow_" in n)

    def test_bayesian_lora_num_flow_layers_adds_parameters(self):
        # each flow layer has its own autoregressive network
        num_params = self.get_num_flow_params(self.get_model(num_flow_layers=1))
        assert num_params > 0
        assert self.get_num_flow_params(self.get_model(num_flow_layers=3)) == 3 * num_params

    def test_bayesian_lora_multiple_flow_layers_init_is_identity(self):
        # with the default init, the adapter must not change the output, irrespective of the number of flow layers
        model = self.get_model(num_flow_layers=3).eval()
        x = torch.randn(4, 10)
        with torch.no_grad():
            output = model(x)
            with model.disable_adapter():
                output_base = model(x)
        assert torch.allclose(output, output_base)

    def test_bayesian_lora_multiple_flow_layers_training_step(self):
        # all flow layers take part in the forward pass and in the KL divergence
        model = self.get_model(num_flow_layers=2).train()
        loss = model(torch.randn(4, 10)).sum() + model.base_model._get_bayesian_lora_loss()
        assert torch.isfinite(loss)
        loss.backward()
        flow_weights = [(n, p) for n, p in model.named_parameters() if ".flow_weight_" in n]
        assert len(flow_weights) == 2 * 2 * 6  # factors A and B, 2 flow layers with 6 linear layers each
        for name, param in flow_weights:
            assert param.grad is not None, name
            assert torch.isfinite(param.grad).all(), name


class TestKasaInitialization:
    class MLP(nn.Module):
        def __init__(self, in_features=16, hidden=12, out_features=10, bias=False):
            super().__init__()
            # in_features >= hidden >= out so min(in, out) - r stays positive at small r for both layers.
            self.lin0 = nn.Linear(in_features, hidden, bias=bias)
            self.lin1 = nn.Linear(hidden, out_features, bias=bias)

        def forward(self, x):
            return self.lin1(torch.relu(self.lin0(x)))

    def get_config(self, r=4, init_lora_weights=True, **kasa_kwargs):
        # Tests that need a non-trivial adapter contribution pass init_lora_weights=False, which makes lora_B non-zero
        # (lora_diag is already randomly initialized).
        return LoraConfig(
            target_modules=["lin0", "lin1"],
            r=r,
            lora_alpha=8,
            init_lora_weights=init_lora_weights,
            kasa_config=KasaConfig(**kasa_kwargs),
        )

    def test_kasa_config_invalid_type_raises(self):
        with pytest.raises(TypeError, match="`KasaConfig` must be a `KasaConfig`, a dict, or None."):
            LoraConfig(target_modules=["lin0"], kasa_config=123)

    def test_kasa_config_negative_coeffs_raise(self):
        with pytest.raises(ValueError, match="`beta` must be non-negative"):
            KasaConfig(beta=-1.0)
        with pytest.raises(ValueError, match="`gamma` must be non-negative"):
            KasaConfig(gamma=-1.0)

    def test_kasa_rejects_too_large_rank(self):
        # r must be < min(in, out) for at least one base singular component to survive truncation.
        # lin1 is (out=10, in=12) so min=10; r=10 must raise.
        with pytest.raises(ValueError, match="KaSA requires `r`"):
            get_peft_model(self.MLP(), self.get_config(r=10))

    def test_kasa_truncation_changes_base_forward(self):
        # Adding a KaSA adapter destructively edits the base weight, so the clean (adapter-disabled) forward differs
        # from the original model. This documents the (intentional) departure from the usual "disable == base"
        # contract.
        torch.manual_seed(0)
        base = self.MLP()
        x = torch.randn(5, 16)
        with torch.no_grad():
            orig_out = base(x)

        model = get_peft_model(deepcopy(base), self.get_config())
        model.eval()
        with torch.no_grad():
            with model.disable_adapter():
                disabled_out = model(x)

        # Because B == 0 at init, the *active* adapter output equals the truncated base output...
        with torch.no_grad():
            active_out = model(x)
        assert torch.allclose(active_out, disabled_out, atol=1e-6)
        # ...but the truncated base is NOT the original weight, so the output differs from the original model.
        assert not torch.allclose(disabled_out, orig_out, atol=1e-4)

    @pytest.mark.parametrize("low_cpu_mem_usage", [False, True])
    def test_kasa_reload_onto_original_base_retruncates(self, tmp_path, low_cpu_mem_usage):
        # Reloading the adapter onto the *original* (un-truncated) base must reproduce the trained output, because the
        # deterministic SVD truncation is re-applied at load time. With low_cpu_mem_usage=True the truncation is
        # deferred to the first forward; this guards against it being silently skipped on that path.
        torch.manual_seed(0)
        base = self.MLP()
        original_state = deepcopy(base.state_dict())
        model = get_peft_model(deepcopy(base), self.get_config(init_lora_weights=False))
        model.eval()
        x = torch.randn(3, 16)
        with torch.no_grad():
            out_before = model(x)

        model.save_pretrained(tmp_path / "kasa_adapter")

        # Fresh base carrying the ORIGINAL (un-truncated) weights - the realistic reload scenario.
        fresh_base = self.MLP()
        fresh_base.load_state_dict(original_state)
        reloaded = PeftModel.from_pretrained(
            fresh_base, tmp_path / "kasa_adapter", low_cpu_mem_usage=low_cpu_mem_usage
        )
        reloaded.eval()
        with torch.no_grad():
            out_after = reloaded(x)
            # A second forward must be stable (truncation applied exactly once, no double-truncation).
            out_after2 = reloaded(x)
        assert torch.allclose(out_before, out_after, atol=1e-5)
        assert torch.allclose(out_after, out_after2, atol=1e-6)

    @pytest.mark.parametrize("safe_merge", [False, True])
    def test_kasa_merge_before_forward_applies_deferred_truncation(self, tmp_path, safe_merge):
        # Merging right after a low_cpu_mem_usage=True load (a standard deployment flow, e.g. merge_and_unload) must
        # apply the deferred base-weight truncation first. Otherwise the delta is merged into the un-truncated weight
        # and, because merged layers never call the variant forward, the truncation would never run at all.
        torch.manual_seed(0)
        base = self.MLP()
        original_state = deepcopy(base.state_dict())
        model = get_peft_model(deepcopy(base), self.get_config(init_lora_weights=False))
        model.eval()
        x = torch.randn(3, 16)
        with torch.no_grad():
            out_trained = model(x)

        model.save_pretrained(tmp_path / "kasa_adapter")

        fresh_base = self.MLP()
        fresh_base.load_state_dict(original_state)
        reloaded = PeftModel.from_pretrained(fresh_base, tmp_path / "kasa_adapter", low_cpu_mem_usage=True)
        reloaded.eval()
        # Merge BEFORE any forward pass has had a chance to apply the deferred truncation.
        reloaded.base_model.merge_adapter(safe_merge=safe_merge)
        with torch.no_grad():
            out_merged = reloaded(x)
        assert torch.allclose(out_trained, out_merged, atol=1e-5)

        # merge_and_unload goes through the same merge path and must also apply the deferred truncation first.
        fresh_base = self.MLP()
        fresh_base.load_state_dict(original_state)
        reloaded = PeftModel.from_pretrained(fresh_base, tmp_path / "kasa_adapter", low_cpu_mem_usage=True)
        reloaded.eval()
        unloaded = reloaded.merge_and_unload(safe_merge=safe_merge)
        with torch.no_grad():
            out_unloaded = unloaded(x)
        assert torch.allclose(out_trained, out_unloaded, atol=1e-5)

    def test_kasa_deferred_truncation_with_bf16_base_and_fp32_adapter(self, tmp_path):
        # With a bf16 base model, the adapter weights are upcast to fp32 by default (autocast_adapter_dtype=True). The
        # first forward after a low_cpu_mem_usage=True load must handle the dtype mismatch between the cast input and
        # the base weight, and must match the output of a non-deferred load.
        torch.manual_seed(0)
        base = self.MLP().to(torch.bfloat16)
        original_state = deepcopy(base.state_dict())
        model = get_peft_model(deepcopy(base), self.get_config(init_lora_weights=False))
        model.eval()
        x = torch.randn(3, 16, dtype=torch.bfloat16)

        model.save_pretrained(tmp_path / "kasa_adapter")

        outputs = {}
        for low_cpu_mem_usage in (False, True):
            fresh_base = self.MLP().to(torch.bfloat16)
            fresh_base.load_state_dict(original_state)
            reloaded = PeftModel.from_pretrained(
                fresh_base, tmp_path / "kasa_adapter", low_cpu_mem_usage=low_cpu_mem_usage
            )
            reloaded.eval()
            with torch.no_grad():
                out = reloaded(x)
                out2 = reloaded(x)
            assert out.dtype == torch.bfloat16
            # The first forward on the deferred path computes the un-truncated bf16 base output plus an fp32
            # correction, while subsequent forwards use the truncated bf16 base directly, so they only agree up to
            # bf16 rounding.
            assert torch.allclose(out, out2, atol=1e-2)
            outputs[low_cpu_mem_usage] = out2
        # The steady state of both loading paths must match (same truncated weight, up to bf16 rounding of the SVD).
        assert torch.allclose(outputs[False], outputs[True], atol=1e-2)

    def test_kasa_deferred_truncation_preserves_other_adapter_contributions(self, tmp_path):
        # On the first forward after a low_cpu_mem_usage=True load, applying the deferred truncation must not discard
        # the contributions that other active adapters already added to the layer output.
        torch.manual_seed(0)
        base = self.MLP()
        original_state = deepcopy(base.state_dict())
        model = get_peft_model(deepcopy(base), self.get_config(init_lora_weights=False))
        model.eval()

        model.save_pretrained(tmp_path / "kasa_adapter")

        fresh_base = self.MLP()
        fresh_base.load_state_dict(original_state)
        reloaded = PeftModel.from_pretrained(fresh_base, tmp_path / "kasa_adapter", low_cpu_mem_usage=True)

        # Add a second KaSA adapter with a non-trivial contribution and activate it FIRST, so it is processed before
        # the deferred adapter in the same forward pass.
        reloaded.add_adapter("other", self.get_config(init_lora_weights=False))
        reloaded.base_model.set_adapter(["other", "default"])
        reloaded.eval()

        x = torch.randn(5, 16)
        with torch.no_grad():
            out1 = reloaded(x)  # first forward: the deferred truncation fires mid-loop
            out2 = reloaded(x)  # subsequent forwards: steady state
        assert torch.allclose(out1, out2, atol=1e-6)

    @pytest.mark.parametrize("kasa_first", [True, False])
    def test_kasa_mixing_with_non_kasa_adapter_raises(self, kasa_first):
        msg = "KaSA cannot be combined with adapters that don't use KaSA"
        vanilla_config = LoraConfig(target_modules=["lin0"], r=4)
        if kasa_first:
            first_config, second_config = self.get_config(), vanilla_config
        else:
            first_config, second_config = vanilla_config, self.get_config()
        model = get_peft_model(self.MLP(), first_config)
        with pytest.raises(ValueError, match=msg):
            model.add_adapter("second", second_config)

    def test_kasa_multiple_kasa_adapters_allowed(self):
        model = get_peft_model(self.MLP(), self.get_config())
        model.add_adapter("second", self.get_config())
        assert "second" in model.peft_config


class TestVBLoraInitialization:
    torch_device = infer_device()

    def get_model(self):
        class MLP(nn.Module):
            def __init__(self, bias=True):
                super().__init__()
                self.lin0 = nn.Linear(10, 30, bias=bias)
                self.lin1 = nn.Linear(30, 2, bias=bias)

            def forward(self, X):
                X = self.lin0(X)
                X = self.lin1(X)
                return X

        return MLP().to(self.torch_device)

    def test_vblora_with_incompatible_vector_length_with_in_features(self):
        vector_length = 3
        model = self.get_model()
        config = VBLoRAConfig(target_modules=["lin0"], vector_length=vector_length)
        msg = f"`in_features` {model.lin0.in_features} must be divisible by `vector_length` {vector_length}"
        with pytest.raises(ValueError, match=msg):
            get_peft_model(model, config)

    def test_vblora_with_incompatible_vector_length_with_out_features(self):
        vector_length = 3
        model = self.get_model()
        config = VBLoRAConfig(target_modules=["lin1"], vector_length=vector_length)
        msg = f"`out_features` {model.lin1.out_features} must be divisible by `vector_length` {vector_length}"
        with pytest.raises(ValueError, match=msg):
            get_peft_model(model, config)


class TestC3AInitialization:
    torch_device = infer_device()

    def get_model(self):
        class MLP(nn.Module):
            def __init__(self, bias=True):
                super().__init__()
                self.lin0 = nn.Linear(10, 30, bias=bias)
                self.lin1 = nn.Linear(30, 2, bias=bias)

            def forward(self, X):
                X = self.lin0(X)
                X = self.lin1(X)
                return X

        return MLP().to(self.torch_device)

    def test_c3a_with_incompatible_block_size_with_in_features(self):
        block_size = 3
        model = self.get_model()
        config = C3AConfig(target_modules=["lin0"], block_size=block_size)
        msg = f"The block size should be a factor of the input size. However, the input size is {model.lin0.in_features} and the block size is {block_size}"
        with pytest.raises(ValueError, match=msg):
            get_peft_model(model, config)

    def test_c3a_with_incompatible_block_size_with_out_features(self):
        block_size = 3
        model = self.get_model()
        config = C3AConfig(target_modules=["lin1"], block_size=block_size)
        msg = f"The block size should be a factor of the output size. However, the output size is {model.lin1.out_features} and the block size is {block_size}"
        with pytest.raises(ValueError, match=msg):
            get_peft_model(model, config)


class TestWaveFTInitialization:
    """Test class to check the initialization of WaveFT adapters."""

    torch_device = infer_device()

    def get_model(self):
        class MyModule(nn.Module):
            def __init__(self):
                super().__init__()
                # Choose a large weight so that averages are close to expected values.
                self.linear = nn.Linear(1000, 1000)
                self.conv2d = nn.Conv2d(100, 100, 3)

            def forward(self, x):
                x_4d = x.flatten().reshape(1, 100, 10, 10)
                return self.linear(x), self.conv2d(x_4d)

        return MyModule().eval().to(self.torch_device)

    @pytest.fixture
    def data(self):
        return torch.rand(10, 1000).to(self.torch_device)

    @require_deterministic_for_xpu
    def test_waveft_linear_init_default(self, data):
        # Default initialization should result in no change to output (zeros initialization)
        torch.manual_seed(0)

        model = self.get_model()
        output_before = model(data)[0]
        config = WaveFTConfig(target_modules=["linear"], n_frequency=100, init_weights=True)
        model = get_peft_model(model, config)
        output_after = model(data)[0]

        assert torch.allclose(output_before, output_after, atol=1e-6)

    def test_waveft_linear_init_false(self, data):
        # With init_weights=False, output should change (random initialization)
        torch.manual_seed(0)

        model = self.get_model()
        output_before = model(data)[0]
        config = WaveFTConfig(target_modules=["linear"], n_frequency=100, init_weights=False)
        model = get_peft_model(model, config)
        output_after = model(data)[0]

        assert not torch.allclose(output_before, output_after, atol=1e-6)

    @require_deterministic_for_xpu
    def test_waveft_linear_with_scaling(self, data):
        # Test that scaling parameter affects output correctly
        torch.manual_seed(0)

        model = self.get_model()
        output_before = model(data)[0]
        config = WaveFTConfig(target_modules=["linear"], n_frequency=100, init_weights=False, scaling=10.0)
        model = get_peft_model(model, config)
        output_after = model(data)[0]

        assert not torch.allclose(output_before, output_after, atol=1e-6)

    @require_deterministic_for_xpu
    def test_waveft_different_wavelet_families(self, data):
        # Test different wavelet families
        torch.manual_seed(0)

        model1 = self.get_model()
        config1 = WaveFTConfig(target_modules=["linear"], n_frequency=100, wavelet_family="db1", init_weights=False)
        model1 = get_peft_model(model1, config1)
        output1 = model1(data)[0]

        torch.manual_seed(0)
        model2 = self.get_model()
        config2 = WaveFTConfig(target_modules=["linear"], n_frequency=100, wavelet_family="sym2", init_weights=False)
        model2 = get_peft_model(model2, config2)
        output2 = model2(data)[0]

        # Different wavelet families should produce different results
        assert not torch.allclose(output1, output2, atol=1e-6)

    @require_deterministic_for_xpu
    def test_waveft_use_idwt_flag(self, data):
        # Test use_idwt flag
        torch.manual_seed(0)

        model1 = self.get_model()
        config1 = WaveFTConfig(target_modules=["linear"], n_frequency=100, use_idwt=True, init_weights=False)
        model1 = get_peft_model(model1, config1)
        output1 = model1(data)[0]

        torch.manual_seed(0)
        model2 = self.get_model()
        config2 = WaveFTConfig(target_modules=["linear"], n_frequency=100, use_idwt=False, init_weights=False)
        model2 = get_peft_model(model2, config2)
        output2 = model2(data)[0]

        # Different use_idwt settings should produce different results
        assert not torch.allclose(output1, output2, atol=1e-6)

    def test_waveft_non_positive_n_frequency_raises(self):
        # Test that n_frequency <= 0 raises appropriate error
        model = self.get_model()

        # Test with n_frequency = 0
        n_frequency = 0
        msg = f"`n_frequency` should be a positive integer value but the value passed is {n_frequency}"
        with pytest.raises(ValueError, match=re.escape(msg)):
            config = WaveFTConfig(target_modules=["linear"], n_frequency=n_frequency)
            get_peft_model(model, config)

        # Test with negative n_frequency
        n_frequency = -1
        msg = f"`n_frequency` should be a positive integer value but the value passed is {n_frequency}"
        with pytest.raises(ValueError, match=re.escape(msg)):
            config = WaveFTConfig(target_modules=["linear"], n_frequency=n_frequency)
            get_peft_model(model, config)

    def test_waveft_excessive_n_frequency_raises(self):
        # Test that n_frequency > in_features * out_features raises appropriate error
        model = self.get_model()

        # The model has a linear layer with 1000 in_features and 1000 out_features
        # So the maximum n_frequency should be 1000 * 1000 = 1,000,000
        max_allowed = 1000 * 1000
        n_frequency = max_allowed + 1
        msg = (
            f"`n_frequency` should be less than or equal to the product of the input and output dimensions "
            f"but the value passed is {n_frequency} and the product is {max_allowed}"
        )
        with pytest.raises(ValueError, match=re.escape(msg)):
            config = WaveFTConfig(target_modules=["linear"], n_frequency=n_frequency)
            get_peft_model(model, config)

    def test_waveft_n_frequency_pattern(self, data):
        # Test n_frequency_pattern functionality
        torch.manual_seed(0)

        model = self.get_model()
        config = WaveFTConfig(
            target_modules=["linear"], n_frequency=50, n_frequency_pattern={"linear": 100}, init_weights=True
        )
        model = get_peft_model(model, config)

        # Check that the pattern was applied
        waveft_layer = model.base_model.model.linear
        assert hasattr(waveft_layer, "waveft_n_frequency")
        assert waveft_layer.waveft_n_frequency["default"] == 100

    def test_waveft_layers_pattern_without_layers_to_transform_raises(self):
        # Test that when layers_pattern is specified, layers_to_transform must also be specified
        msg = "When `layers_pattern` is specified, `layers_to_transform` must also be specified."
        with pytest.raises(ValueError, match=re.escape(msg)):
            WaveFTConfig(target_modules=["linear"], layers_pattern=["layers"], layers_to_transform=None)

    def test_waveft_invalid_wavelet_family_raises(self):
        # Test that invalid wavelet families raise appropriate errors
        invalid_family = "invalid_wavelet"
        msg = f"Wavelet family {invalid_family} not supported. Supported wavelet families are:"
        with pytest.raises(ValueError, match=re.escape(msg)):
            WaveFTConfig(target_modules=["linear"], wavelet_family=invalid_family)

    def test_waveft_proportional_parameters_does_not_zero_out_small_layer(self):
        class Imbalanced(nn.Module):
            def __init__(self):
                super().__init__()
                self.big = nn.Linear(4096, 4096)
                self.tiny = nn.Linear(4, 4)

            def forward(self, x):
                return self.tiny(x[:, :4])

        model = Imbalanced().eval().to(self.torch_device)
        config = WaveFTConfig(target_modules=["big", "tiny"], n_frequency=1, proportional_parameters=True)
        model = get_peft_model(model, config)

        tiny_layer = model.base_model.model.tiny
        big_layer = model.base_model.model.big
        assert tiny_layer.waveft_n_frequency["default"] >= 1
        assert big_layer.waveft_n_frequency["default"] >= 1


class TestRoadInitialization:
    torch_device = infer_device()

    def get_model(self):
        class MLP(nn.Module):
            def __init__(self, bias=True):
                super().__init__()
                self.lin0 = nn.Linear(10, 30, bias=bias)
                self.lin1 = nn.Linear(30, 2, bias=bias)

            def forward(self, X):
                X = self.lin0(X)
                X = self.lin1(X)
                return X

        return MLP().to(self.torch_device)

    def get_conv2d_model(self):
        class MyModule(nn.Module):
            def __init__(self):
                super().__init__()
                # choose a large weight so that averages are close to expected values
                self.linear = nn.Linear(1000, 1000)
                self.embed = nn.Embedding(1000, 1000)
                self.conv2d = nn.Conv2d(100, 100, 3)

            def forward(self, x):
                x_int = (100 * x).int()
                x_4d = x.flatten().reshape(1, 100, 10, 10)
                return self.linear(x), self.embed(x_int), self.conv2d(x_4d)

        return MyModule().eval().to(self.torch_device)

    def test_road_default_initialization(self):
        torch.manual_seed(0)
        model = self.get_model()
        config = RoadConfig(target_modules=["lin0"], group_size=2)
        model = get_peft_model(model, config)
        weight_alpha = model.lin0.road_alpha["default"].data
        weight_theta = model.lin0.road_theta["default"].data
        torch.allclose(weight_alpha, torch.ones_like(weight_alpha))
        torch.allclose(weight_theta, torch.zeros_like(weight_theta))

    def test_road_with_odd_group_size(self):
        group_size = 3  # odd values are not allowed
        msg = f"The group_size must be divisible by 2 when using RoadLayer, but got {group_size}."
        with pytest.raises(ValueError, match=re.escape(msg)):
            RoadConfig(group_size=group_size)

    def test_road_with_too_large_group_size(self):
        group_size = 64  # larger than out_features
        msg = (
            f"The out_features of the base layer must be divisible by group_size ({group_size}) when using RoadLayer."
        )
        model = self.get_model()
        config = RoadConfig(target_modules=["lin0"], group_size=group_size)
        with pytest.raises(ValueError, match=re.escape(msg)):
            get_peft_model(model, config)

    def test_road_with_incompatible_group_size_with_out_features(self):
        group_size = 4  # even, but 30 does not divide by 4
        model = self.get_model()
        config = RoadConfig(target_modules=["lin0"], group_size=group_size)
        msg = (
            f"The out_features of the base layer must be divisible by group_size ({group_size}) when using RoadLayer."
        )
        with pytest.raises(ValueError, match=re.escape(msg)):
            get_peft_model(model, config)

    def test_road_with_conv2d_layer(self):
        model = self.get_conv2d_model()
        config = RoadConfig(target_modules=["conv2d"], group_size=2)
        msg = "Target module Conv2d(100, 100, kernel_size=(3, 3), stride=(1, 1)) is not supported. Currently, only the following modules are supported: `torch.nn.Linear`."
        with pytest.raises(ValueError, match=re.escape(msg)):
            get_peft_model(model, config)


class TestDeLoRAInitialization:
    """Basic sanity tests for the DeLoRA tuner."""

    torch_device = infer_device()

    def get_model(self, bias=True):
        class MLP(nn.Module):
            def __init__(self, bias=True):
                super().__init__()
                self.lin0 = nn.Linear(10, 30, bias=bias)
                self.lin1 = nn.Linear(30, 2, bias=bias)

            def forward(self, X):
                X = self.lin0(X)
                X = self.lin1(X)
                return X

        return MLP(bias=bias).to(self.torch_device).eval()

    @pytest.fixture
    def data(self):
        torch.manual_seed(0)
        return torch.randn(4, 10, device=self.torch_device)

    def test_delora_injection_keeps_output_default(self, data):
        # With init_weights=True (default), initial forward should match base model
        torch.manual_seed(0)
        base = self.get_model()
        y_base = base(data)

        cfg = DeloraConfig(target_modules=["lin0"], r=8, delora_lambda=15, init_weights=True)
        model = get_peft_model(base, cfg)
        y_peft = model(data)

        assert torch.allclose(y_base, y_peft, atol=1e-6, rtol=1e-6)

    def test_delora_param_shapes(self):
        base = self.get_model()
        in_f, out_f = base.lin0.in_features, base.lin0.out_features
        r = 4
        cfg = DeloraConfig(target_modules=["lin0"], r=r, delora_lambda=15, init_weights=True)
        model = get_peft_model(base, cfg)

        layer = model.lin0  # DeloraLinear wrapper
        assert hasattr(layer, "delora_A") and hasattr(layer, "delora_B") and hasattr(layer, "delora_lambda")
        A = layer.delora_A["default"]
        B = layer.delora_B["default"]
        delora_lambda = layer.delora_lambda["default"]
        assert tuple(A.shape) == (r, in_f)
        assert tuple(B.shape) == (out_f, r)
        assert tuple(delora_lambda.shape) == (1,)

    def test_init_weights_false_shifts_output(self, data):
        # With init_weights=False, there should be an initial delta to the base model output
        base = self.get_model()
        y_base = base(data)
        cfg = DeloraConfig(target_modules=["lin0"], r=8, delora_lambda=15, init_weights=False)
        model = get_peft_model(base, cfg)
        y_peft = model(data)
        assert not torch.allclose(y_base, y_peft, atol=1e-6, rtol=1e-6)


class TestGraLoRAInitialization:
    """Basic sanity tests for the GraLoRA tuner."""

    torch_device = infer_device()

    def get_model(self, bias=True):
        class MLP(nn.Module):
            def __init__(self, bias=True):
                super().__init__()
                self.lin0 = nn.Linear(10, 30, bias=bias)
                self.lin1 = nn.Linear(30, 2, bias=bias)

            def forward(self, X):
                X = self.lin0(X)
                X = self.lin1(X)
                return X

        return MLP(bias=bias).to(self.torch_device).eval()

    @pytest.fixture
    def data(self):
        torch.manual_seed(0)
        return torch.randn(4, 10, device=self.torch_device)

    def test_gralora_with_incompatible_gralora_k_and_r_raises(self):
        model = self.get_model()
        r = 6
        gralora_k = 4
        # msg = f"r should be divisible by gralora_k, but got {config.r} and {config.gralora_k}"
        msg = f"r should be divisible by gralora_k, but got {r} and {gralora_k}"
        with pytest.raises(ValueError, match=re.escape(msg)):
            GraloraConfig(target_modules=["lin0"], r=r, gralora_k=gralora_k)

    @pytest.mark.parametrize("gralora_k", [0, -1])
    def test_gralora_with_non_positive_gralora_k_raises(self, gralora_k):
        r = 32
        msg = f"`gralora_k` should be a positive integer value but the value passed is {gralora_k}"
        with pytest.raises(ValueError, match=re.escape(msg)):
            GraloraConfig(target_modules=["lin0"], r=r, gralora_k=gralora_k)

    def test_gralora_with_incompatible_gralora_k_and_in_features_raises(self):
        model = self.get_model()
        config = GraloraConfig(target_modules=["lin0"], r=6, gralora_k=3)
        msg = f"in_features should be divisible by gralora_k, but got {model.lin0.in_features} and {config.gralora_k}"
        with pytest.raises(ValueError, match=re.escape(msg)):
            get_peft_model(model, config)

    def test_gralora_with_incompatible_gralora_k_and_out_features_raises(self):
        model = self.get_model()
        config = GraloraConfig(target_modules=["lin1"], r=6, gralora_k=3)
        msg = (
            f"out_features should be divisible by gralora_k, but got {model.lin1.out_features} and {config.gralora_k}"
        )
        with pytest.raises(ValueError, match=re.escape(msg)):
            get_peft_model(model, config)


class TestPsoftInitialization:
    """Basic sanity tests for the PSOFT tuner."""

    torch_device = infer_device()

    def get_model(self, bias=True):
        class MLP(nn.Module):
            def __init__(self, bias=True):
                super().__init__()
                self.lin0 = nn.Linear(10, 30, bias=bias)
                self.lin1 = nn.Linear(30, 2, bias=bias)

            def forward(self, X):
                X = self.lin0(X)
                X = self.lin1(X)
                return X

        return MLP(bias=bias).to(self.torch_device).eval()

    def test_psoft_svd_lowrank_niter_warns_when_backend_not_lowrank_and_user_changes_value(self):
        default_niter = PsoftConfig.__dataclass_fields__["psoft_svd_lowrank_niter"].default

        msg = re.escape("`psoft_svd_lowrank_niter` is only used when `psoft_svd='lowrank'`.")
        with pytest.warns(UserWarning, match=msg):
            _ = PsoftConfig(
                target_modules=["lin0"],
                psoft_svd="full",
                psoft_svd_lowrank_niter=default_niter + 1,
            )

    def test_psoft_svd_lowrank_niter_no_warning_when_backend_not_lowrank_and_value_is_default(self, recwarn):
        default_niter = PsoftConfig.__dataclass_fields__["psoft_svd_lowrank_niter"].default
        _ = PsoftConfig(
            target_modules=["lin0"],
            psoft_svd="full",
            psoft_svd_lowrank_niter=default_niter,
        )
        assert len(recwarn) == 0

    def test_cayley_neumann_terms_warns_when_use_cayley_neumann_false_and_user_changes_terms(self):
        default_terms = PsoftConfig.__dataclass_fields__["num_cayley_neumann_terms"].default

        msg = re.escape("`num_cayley_neumann_terms` is only used when `use_cayley_neumann=True`.")
        with pytest.warns(UserWarning, match=msg):
            _ = PsoftConfig(
                target_modules=["lin0"],
                use_cayley_neumann=False,
                num_cayley_neumann_terms=default_terms + 1,
            )

    def test_cayley_neumann_eps_warns_when_use_cayley_neumann_false_and_eps_is_set(self):
        msg = re.escape("`cayley_neumann_eps` is only used when `use_cayley_neumann=True`.")
        with pytest.warns(UserWarning, match=msg):
            _ = PsoftConfig(
                target_modules=["lin0"],
                use_cayley_neumann=False,
                cayley_neumann_eps=0.9,
            )

    def test_cayley_neumann_terms_raises_when_use_cayley_neumann_true_and_terms_non_positive(self):
        with pytest.raises(ValueError, match=re.escape("`num_cayley_neumann_terms` must be a positive integer")):
            _ = PsoftConfig(
                target_modules=["lin0"],
                use_cayley_neumann=True,
                num_cayley_neumann_terms=0,
            )

    @pytest.mark.parametrize("bad_eps", [-0.1, 0.0, 1.0, 1.1])
    def test_cayley_neumann_eps_raises_when_use_cayley_neumann_true_and_eps_out_of_range(self, bad_eps):
        with pytest.raises(ValueError, match=re.escape("`cayley_neumann_eps` must be in (0, 1)")):
            _ = PsoftConfig(
                target_modules=["lin0"],
                use_cayley_neumann=True,
                cayley_neumann_eps=bad_eps,
            )

    @pytest.mark.parametrize("r", [11, 32])
    def test_psoft_rank_exceeds_bound_raises(self, r):
        # lin0 is Linear(10, 30), so the rank cannot exceed 10
        model = self.get_model()
        config = PsoftConfig(target_modules=["lin0"], r=r)
        msg = f"`r` ({r}) must be less than or equal to min(in_features, out_features) (10, 30)"
        with pytest.raises(ValueError, match=re.escape(msg)):
            get_peft_model(model, config)

        # a rank equal to the bound is allowed
        get_peft_model(self.get_model(), PsoftConfig(target_modules=["lin0"], r=10))


class TestMissInitialization:
    """Basic sanity tests for the MiSS tuner."""

    torch_device = infer_device()

    def get_model(self):
        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin0 = nn.Linear(10, 30)
                self.lin1 = nn.Linear(30, 2)

            def forward(self, X):
                X = self.lin0(X)
                X = self.lin1(X)
                return X

        torch.manual_seed(0)
        return MLP().to(self.torch_device)

    @pytest.fixture
    def data(self):
        torch.manual_seed(0)
        return torch.randn(4, 10, device=self.torch_device)

    @pytest.mark.parametrize("init_weights", [True, False, "bat", "mini"])
    @pytest.mark.parametrize("r", [11, 64])
    def test_miss_rank_exceeds_bound_raises(self, init_weights, r):
        # lin0 is Linear(10, 30), so the rank cannot exceed 10
        model = self.get_model()
        config = MissConfig(target_modules=["lin0"], r=r, init_weights=init_weights)
        msg = f"`r` ({r}) must be less than or equal to in_features (10)"
        with pytest.raises(ValueError, match=re.escape(msg)):
            get_peft_model(model, config)

        # a rank equal to the bound is allowed
        get_peft_model(self.get_model(), MissConfig(target_modules=["lin0"], r=10, init_weights=init_weights))

    def test_miss_fn_per_adapter(self):
        # Reproduces the bug where `miss_fn` (from `init_weights`) is not set on a
        # per-adapter level: adding a second adapter with a different `init_weights`
        # value overrides the first adapter's setting. Miss issue #6.
        model = self.get_model()
        config0 = MissConfig(target_modules=["lin0"], r=2, init_weights=True)
        model = get_peft_model(model, config0)

        config1 = MissConfig(target_modules=["lin0"], r=2, init_weights="bat")
        model.add_adapter("adapter1", config1)

        layer = model.base_model.model.lin0
        # miss_fn should be stored per-adapter, not as a single value
        assert layer.miss_fn["default"] is True
        assert layer.miss_fn["adapter1"] == "bat"

    def test_miss_fn_per_adapter_three_variants(self):
        # Add three adapters with all three init_weights variants: True, "bat", "mini"
        model = self.get_model()
        config0 = MissConfig(target_modules=["lin0"], r=2, init_weights=True)
        model = get_peft_model(model, config0)

        config1 = MissConfig(target_modules=["lin0"], r=2, init_weights="bat")
        model.add_adapter("adapter1", config1)

        config2 = MissConfig(target_modules=["lin0"], r=2, init_weights="mini", mini_r=1)
        model.add_adapter("adapter2", config2)

        layer = model.base_model.model.lin0
        assert layer.miss_fn["default"] is True
        assert layer.miss_fn["adapter1"] == "bat"
        assert layer.miss_fn["adapter2"] == "mini"

    def test_miss_fn_output_respects_init_weights(self, data):
        init_options = [True, False, "bat", "mini"]

        model = self.get_model()
        with torch.inference_mode():
            output_before = {"base": model(data)}

        for init_weights in init_options:
            model = self.get_model()
            torch.manual_seed(0)
            config = MissConfig(r=2, mini_r=2, target_modules=["lin0", "lin1"], init_weights=init_weights)
            model = get_peft_model(model, config)
            # perturb randomly (but with seed) to ensure that the init options differ
            for layer in (model.lin0, model.lin1):
                block = layer.miss_block["default"]
                block.data.add_(torch.randn_like(block))
            with torch.inference_mode():
                output_before[init_weights] = model(data)

        # sanity check: each option differs
        atol, rtol = 1e-4, 1e-4
        for init0, init1 in itertools.combinations(["base"] + init_options, r=2):
            assert not torch.allclose(output_before[init0], output_before[init1], atol=atol, rtol=rtol), (
                f"Expected outputs for {init0} and {init1} to differ, but they were equal."
            )

        # now check a single model with multiple adapters
        model = self.get_model()
        # initialize with first adapter
        torch.manual_seed(0)
        config = MissConfig(r=2, mini_r=2, target_modules=["lin0", "lin1"], init_weights=init_options[0])
        model = get_peft_model(model, config, adapter_name=str(init_options[0]))
        for layer in (model.lin0, model.lin1):
            block = layer.miss_block[str(init_options[0])]
            block.data.add_(torch.randn_like(block))
        # add the other adapters
        for init_weights in init_options[1:]:
            torch.manual_seed(0)
            config = MissConfig(r=2, mini_r=2, target_modules=["lin0", "lin1"], init_weights=init_weights)
            model.add_adapter(str(init_weights), config)
            # perturb randomly (but with seed) to ensure that the init options differ
            for layer in (model.lin0, model.lin1):
                block = layer.miss_block[str(init_weights)]
                block.data.add_(torch.randn_like(block))

        # collect the outputs
        with model.disable_adapter(), torch.inference_mode():
            output_after = {"base": model(data)}
        for init_weights in init_options:
            model.set_adapter(str(init_weights))
            with torch.inference_mode():
                output_after[init_weights] = model(data)

        # compare the output: should be the same for multiple adapters or for a single adapter
        for key in ["base"] + init_options:
            assert torch.allclose(output_before[key], output_after[key], atol=atol, rtol=rtol)


class TestPeanutInitialization:
    """Basic sanity tests for the PEANuT tuner."""

    torch_device = infer_device()

    def get_model(self, bias=True):
        class MLP(nn.Module):
            def __init__(self, bias=True):
                super().__init__()
                self.lin0 = nn.Linear(10, 30, bias=bias)
                self.lin1 = nn.Linear(30, 2, bias=bias)

            def forward(self, X):
                X = self.lin0(X)
                X = self.lin1(X)
                return X

        return MLP(bias=bias).to(self.torch_device).eval()

    def test_peanut_depth0_parameter_shapes(self):
        model = self.get_model()
        out_f = model.lin0.out_features
        r = 6

        cfg = PeanutConfig(target_modules=["lin0"], r=r, depth=0, act_fn="relu", init_weights=True)
        model = get_peft_model(model, cfg)

        layer = model.lin0
        A = layer.peanut_A["default"]
        B = layer.peanut_B["default"]

        assert tuple(A.weight.shape) == (r, out_f)
        assert tuple(B.weight.shape) == (out_f, r)
        assert layer.res_num["default"] == 0

    def test_peanut_depth1_residual_layers_are_created(self):
        model = self.get_model()
        r = 4

        cfg = PeanutConfig(target_modules=["lin0"], r=r, depth=1, act_fn="relu", init_weights=True)
        model = get_peft_model(model, cfg)

        layer = model.lin0
        assert layer.res_num["default"] == 1
        assert "default" in layer.peanut_encoders
        assert "default" in layer.peanut_decoders
        assert len(layer.peanut_encoders["default"]) == 1
        assert len(layer.peanut_decoders["default"]) == 1
        assert tuple(layer.peanut_encoders["default"][0].weight.shape) == (r, r)
        assert tuple(layer.peanut_decoders["default"][0].weight.shape) == (r, r)


class TestBeftInitialization:
    torch_device = infer_device()

    def get_model(self, bias=True):
        class MLP(nn.Module):
            def __init__(self, bias=bias):
                super().__init__()
                self.lin0 = nn.Linear(10, 20, bias=bias)

            def forward(self, X):
                return self.lin0(X)

        return MLP(bias=bias).to(self.torch_device).eval()

    def test_beft_initialization_no_bias_warning(self):
        model = self.get_model(bias=False)
        cfg = BeftConfig(target_modules=["lin0"])

        with pytest.warns(UserWarning, match="Note you cannot merge the BEFT adapter into the base layer."):
            model = get_peft_model(model, cfg)

        assert model.lin0.base_layer.bias is None
        assert "default" in model.lin0.beft_bias
        assert model.lin0.get_base_layer().bias is None

    def test_beft_merge_no_bias_raises_error(self):
        model = self.get_model(bias=False)
        cfg = BeftConfig(target_modules=["lin0"])
        model = get_peft_model(model, cfg)

        assert hasattr(model.lin0, "beft_bias")

        with pytest.raises(ValueError, match="Base layer has no bias, cannot merge bias adapter"):
            model.merge_and_unload()


class TestSupertuningInitialization:
    """Test class to check the initialization of Super-Tuning / Supra adapters."""

    @pytest.mark.parametrize("save_precomputed_indices", [False, True])
    def test_supertuning_multiple_adapters_same_save_precomputed_indices(self, save_precomputed_indices):
        model = nn.Sequential(nn.Linear(10, 10))
        config = SupertuningConfig(
            target_modules=["0"], sparsity=0.5, save_precomputed_indices=save_precomputed_indices
        )
        model = get_peft_model(model, config)
        model.add_adapter("other", config)

        index_keys = [key for key in model.state_dict() if "supertuning_indices" in key]
        assert bool(index_keys) is save_precomputed_indices

    @pytest.mark.parametrize("first_value,second_value", [(False, True), (True, False)])
    def test_supertuning_mixing_save_precomputed_indices_raises(self, first_value, second_value):
        model = nn.Sequential(nn.Linear(10, 10))
        config = SupertuningConfig(target_modules=["0"], sparsity=0.5, save_precomputed_indices=first_value)
        model = get_peft_model(model, config)
        config = SupertuningConfig(target_modules=["0"], sparsity=0.5, save_precomputed_indices=second_value)

        msg = re.escape(
            "Super-Tuning indices must be saved for all adapters or none, but got multiple different values: "
            "[False, True]"
        )
        with pytest.raises(ValueError, match=msg):
            model.add_adapter("other", config)

    def test_supertuning_config_validation(self):
        # Invalid sparsity
        with pytest.raises(ValueError, match="sparsity must be"):
            SupertuningConfig(sparsity=1.5)

        # Invalid Supra rank
        with pytest.raises(ValueError, match="r must be a positive integer"):
            SupertuningConfig(r=0)

        # lora_alpha set without r
        with pytest.raises(ValueError, match="lora_alpha is set but r is None"):
            SupertuningConfig(lora_alpha=16.0)


class TestHiraInitialization:
    """Test class to check the initialization of HiRA adapters."""

    torch_device = infer_device()

    def get_model_conv_groups(self, conv_cls, groups):
        class ModelConvGroups(nn.Module):
            """For testing when the groups argument is used in a conv layer"""

            def __init__(self):
                super().__init__()
                self.conv = conv_cls(4, 8, kernel_size=3, groups=groups)

            def forward(self, X):
                return self.conv(X)

        return ModelConvGroups().eval().to(self.torch_device)

    @pytest.mark.parametrize(
        "conv_cls, input_shape",
        [
            pytest.param(nn.Conv1d, (10,), id="Conv1d"),
            pytest.param(nn.Conv2d, (10, 10), id="Conv2d"),
            pytest.param(nn.Conv3d, (10, 10, 10), id="Conv3d"),
        ],
    )
    def test_error_raised_for_groups_greater_than_one(self, conv_cls, input_shape):
        # HiRA does not support grouped convolutions, so constructing an adapter for a ConvNd layer with
        # `groups > 1` must fail immediately and clearly.
        base_model = self.get_model_conv_groups(conv_cls, groups=2)
        config = HiraConfig(target_modules=["conv"], r=4)
        with pytest.raises(NotImplementedError, match="HiRA does not support .* layers with groups > 1"):
            get_peft_model(base_model, config)


class TestHraInitialization:
    """Test class to check the initialization of HRA adapters."""

    torch_device = infer_device()

    def get_model_conv2d(self, **conv_kwargs):
        class ModelConv2D(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(4, 8, **conv_kwargs)

            def forward(self, X):
                return self.conv(X)

        return ModelConv2D().eval().to(self.torch_device)

    def test_error_raised_for_conv2d_groups_greater_than_one(self):
        # HRA does not support grouped convolutions, so constructing an adapter for a Conv2d layer with
        # `groups > 1` must fail immediately and clearly.
        base_model = self.get_model_conv2d(kernel_size=3, groups=2).eval().to(self.torch_device)
        config = HRAConfig(target_modules=["conv"], r=4)
        with pytest.raises(NotImplementedError, match="HRA does not support .* layers with groups > 1"):
            get_peft_model(base_model, config)

    def test_conv2d_non_square_kernel(self):
        # HRA supports non-square conv kernels; check that the unmerged forward matches the merged result.
        torch.manual_seed(0)
        base_model = self.get_model_conv2d(kernel_size=(3, 5), padding=(1, 2))
        # init_weights=False, otherwise the adapter is a no-op and the comparison trivial
        config = HRAConfig(target_modules=["conv"], r=4, init_weights=False)
        model = get_peft_model(base_model, config).eval()

        x = torch.randn(2, 4, 10, 10, device=self.torch_device)
        with torch.inference_mode():
            output = model(x)
        model.merge_adapter()
        with torch.inference_mode():
            output_merged = model(x)

        assert torch.allclose(output, output_merged, atol=1e-5, rtol=1e-5)


class TestOftInitialization:
    """Test class to check the initialization of OFT adapters."""

    def test_error_raised_for_conv2d_groups_greater_than_one(self):
        # OFT's rotation acts on in_channels * kernel_height * kernel_width inputs, which does not match the weight of a
        # grouped conv (in_channels // groups), so constructing the adapter must fail immediately and clearly.
        base_model = nn.Sequential(nn.Conv2d(4, 8, kernel_size=3, groups=2))
        config = OFTConfig(target_modules=["0"], r=0, oft_block_size=2)
        with pytest.raises(NotImplementedError, match="OFT does not support Conv2d layers with groups > 1"):
            get_peft_model(base_model, config)


class TestPacaInitialization:
    """Test class to check the initialization of PaCA adapters."""

    torch_device = infer_device()

    def test_random_seed_is_reproducible_and_differs_per_layer(self):
        indices = []
        for global_seed in (0, 1):
            # different global RNG states: the selections can only match because of random_seed
            torch.manual_seed(global_seed)
            model = nn.Sequential(nn.Linear(64, 64), nn.Linear(64, 64)).to(self.torch_device)
            model = get_peft_model(model, PacaConfig(r=8, target_modules=["0", "1"], random_seed=42))
            indices.append(
                [module.paca_indices["default"].clone() for module in model.modules() if isinstance(module, PacaLayer)]
            )

        assert all(torch.equal(i0, i1) for i0, i1 in zip(*indices))
        # layers of the same shape get different selections
        assert not torch.equal(indices[0][0], indices[0][1])

    def test_indices_are_unique(self):
        model = nn.Sequential(nn.Linear(64, 64), nn.Linear(64, 64)).to(self.torch_device)
        model = get_peft_model(model, PacaConfig(r=8, target_modules=["0", "1"]))
        for module in model.modules():
            if isinstance(module, PacaLayer):
                idx = module.paca_indices["default"]
                assert len(idx) == 8
                assert len(torch.unique(idx)) == 8

    def test_r_larger_than_in_features_raises(self):
        model = nn.Sequential(nn.Linear(16, 32)).to(self.torch_device)
        with pytest.raises(ValueError, match="cannot be larger than in_features"):
            get_peft_model(model, PacaConfig(r=17, target_modules=["0"]))

    def test_indices_pattern_selects_given_columns(self):
        model = nn.Sequential(nn.Linear(64, 64), nn.Linear(64, 64)).to(self.torch_device)
        config = PacaConfig(
            r=8, paca_alpha=16, target_modules=["0", "1"], paca_indices_pattern={"0": [5, 1, 3]}, init_weights=False
        )
        model = get_peft_model(model, config)
        layer0, layer1 = model.base_model.model[0], model.base_model.model[1]

        assert layer0.paca_indices["default"].tolist() == [1, 3, 5]
        assert layer0.paca_delta["default"].shape == (64, 3)
        # the scaling uses the r of the config, not the number of given indices
        assert layer0.scaling["default"] == 16 / 8
        # only the given columns are updated
        delta_weight = layer0.get_delta_weight("default")
        assert torch.nonzero(delta_weight.abs().sum(0)).flatten().tolist() == [1, 3, 5]
        # targeted layers that match no key select r random columns
        assert len(layer1.paca_indices["default"]) == 8

    def test_indices_pattern_allows_r_larger_than_in_features(self):
        # r of the config only sets the scaling of a layer with given indices
        model = nn.Sequential(nn.Linear(16, 32)).to(self.torch_device)
        model = get_peft_model(model, PacaConfig(r=32, target_modules=["0"], paca_indices_pattern={"0": [0, 15]}))
        assert model.base_model.model[0].paca_indices["default"].tolist() == [0, 15]

    @pytest.mark.parametrize(
        "indices, msg",
        [([], "empty"), ([1, 1], "unique"), ([-1, 2], "negative"), (torch.tensor([1, 2]), "list of int")],
    )
    def test_indices_pattern_invalid_raises(self, indices, msg):
        with pytest.raises(ValueError, match=msg):
            PacaConfig(r=8, target_modules=["0"], paca_indices_pattern={"0": indices})

    def test_indices_pattern_out_of_range_raises(self):
        model = nn.Sequential(nn.Linear(16, 32)).to(self.torch_device)
        with pytest.raises(ValueError, match="must be smaller than in_features"):
            get_peft_model(model, PacaConfig(r=4, target_modules=["0"], paca_indices_pattern={"0": [3, 16]}))


class TestNoInfiniteRecursionDeepspeed:
    # see #1892 for details
    classes = [
        PeftModel,
        PeftMixedModel,
        PeftModelForSequenceClassification,
        PeftModelForQuestionAnswering,
        PeftModelForTokenClassification,
        PeftModelForCausalLM,
        PeftModelForSeq2SeqLM,
        PeftModelForFeatureExtraction,
    ]

    @pytest.fixture
    def wrap_init(self):
        # emulates the wrapper from DeepSpeed
        import functools

        def decorator(f):
            @functools.wraps(f)
            def wrapper(self, *args, **kwargs):
                hasattr(self, "abc")  # any hasattr will do
                f(self, *args, **kwargs)

            return wrapper

        return decorator

    @pytest.fixture
    def model(self):
        class MyModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(10, 10)
                # to emulate LMs:
                self.prepare_inputs_for_generation = None
                self._prepare_encoder_decoder_kwargs_for_generation = None

        return MyModule()

    @pytest.mark.parametrize("cls", classes)
    def test_no_infinite_recursion(self, cls, model, wrap_init):
        original_init = cls.__init__
        try:
            cls.__init__ = wrap_init(cls.__init__)
            # this would trigger an infinite loop before the fix in 1892
            cls(model, LoraConfig(target_modules=["linear"]))
        finally:
            # ensure there are no side effects of this test
            cls.__init__ = original_init


class TestLoadAdapterOfflineMode:
    base_model = "peft-internal-testing/tiny-random-OPTForCausalLM"
    peft_model_id = "peft-internal-testing/tiny-OPTForCausalLM-lora"

    # make sure that PEFT honors offline mode
    @contextmanager
    def hub_offline_ctx(self):
        # this is required to simulate offline mode, setting the env var dynamically inside the test does not work
        # because the value is checked only once at the start of the session

        if reset_sessions is None:
            # this means we're using huggingface_hub >= 1.0.0, there is no need to call reset_sessions() anymore
            with patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
                yield
        else:
            # in huggingface_hub < 1.0.0, it's necessary to reset the session
            # TODO: remove once huggingface_hub < 1.0.0 is no longer supported
            with patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
                reset_sessions()
                yield
            reset_sessions()

    def test_load_from_hub_then_offline_model(self):
        # this uses LoRA but it's the same mechanism for other methods
        base_model = AutoModelForCausalLM.from_pretrained(self.base_model)

        # first ensure that the adapter model has been downloaded
        PeftModel.from_pretrained(base_model, self.peft_model_id)

        del base_model

        base_model = AutoModelForCausalLM.from_pretrained(self.base_model)
        with self.hub_offline_ctx():
            # does not raise
            PeftModel.from_pretrained(base_model, self.peft_model_id)

    @pytest.fixture
    def changed_default_cache_dir(self, tmp_path, monkeypatch):
        # ensure that this test does not interact with other tests that may use the HF cache
        monkeypatch.setattr("huggingface_hub.constants.HF_HOME", tmp_path)
        monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", tmp_path / "hub")
        monkeypatch.setattr("huggingface_hub.constants.HF_TOKEN_PATH", tmp_path / "token")

    def load_checkpoints(self, cache_dir):
        # download model and lora checkpoint to a specific cache dir
        snapshot_download(self.base_model, cache_dir=cache_dir)
        snapshot_download(self.peft_model_id, cache_dir=cache_dir)

    def test_load_checkpoint_offline_non_default_cache_dir(self, changed_default_cache_dir, tmp_path):
        # See #2373 for context
        self.load_checkpoints(tmp_path)
        with self.hub_offline_ctx():
            base_model = AutoModelForCausalLM.from_pretrained(self.base_model, cache_dir=tmp_path)
            PeftModel.from_pretrained(base_model, self.peft_model_id, cache_dir=tmp_path)


class TestCustomModelConfigWarning:
    # Check potential warnings when the user provided base_model_name_or_path is overridden by PEFT. See #2001 for
    # context. We use LoRA for this test but the same applies to other methods
    @pytest.fixture
    def custom_module(self):
        class MyModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(10, 10)

        return MyModule()

    def test_no_warning_by_default_transformers_model(self, recwarn):
        # first a sanity test that there is no warning by default when using a model from transformers
        model = AutoModelForCausalLM.from_pretrained("peft-internal-testing/tiny-random-OPTForCausalLM")
        get_peft_model(model, LoraConfig())
        for warning in recwarn.list:
            assert "renamed" not in str(warning.message)

    def test_no_warning_by_default_custom_model(self, custom_module, recwarn):
        # same as above but with a custom model
        get_peft_model(custom_module, LoraConfig(target_modules=["lin"]))
        for warning in recwarn.list:
            assert "renamed" not in str(warning.message)

    def test_warning_name_transformers_model(self, recwarn):
        # The base_model_name_or_path provided by the user is overridden.
        model = AutoModelForCausalLM.from_pretrained("peft-internal-testing/tiny-random-OPTForCausalLM")
        custom_name = "custom_name"
        get_peft_model(model, LoraConfig(base_model_name_or_path=custom_name))
        msg = f"was renamed from '{custom_name}' to 'peft-internal-testing/tiny-random-OPTForCausalLM'"
        assert any(msg in str(warning.message) for warning in recwarn.list)

    def test_warning_name_custom_model(self, custom_module, recwarn):
        custom_name = "custom_name"
        get_peft_model(custom_module, LoraConfig(target_modules=["lin"], base_model_name_or_path=custom_name))
        msg = f"was renamed from '{custom_name}' to 'None'"
        assert any(msg in str(warning.message) for warning in recwarn.list)

    def test_warning_name_custom_model_with_custom_name(self, custom_module, recwarn):
        custom_name = "custom_name"
        custom_module.name_or_path = "foobar"
        get_peft_model(custom_module, LoraConfig(target_modules=["lin"], base_model_name_or_path=custom_name))
        msg = f"was renamed from '{custom_name}' to 'foobar'"
        assert any(msg in str(warning.message) for warning in recwarn.list)


class TestIncompatibleTorchaoInstalled:
    # An installed torchao version that PEFT doesn't support should not break PEFT for models that don't use torchao.
    # See #3964 for context. LoRA checks for torchao in dispatch_torchao, the other methods in
    # resolve_quantization_backend.
    config_cases = [
        (LoraConfig, {}),
        (BOFTConfig, {"boft_block_size": 2}),
        (MissConfig, {"r": 2}),
        (OFTConfig, {"r": 0, "oft_block_size": 2}),
        (ShiraConfig, {"r": 1}),
        (VeraConfig, {}),
    ]
    config_ids = ["lora", "boft", "miss", "oft", "shira", "vera"]

    @pytest.fixture
    def custom_module(self):
        class MyModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(10, 10)

        return MyModule()

    @pytest.fixture
    def old_torchao_installed(self, monkeypatch):
        # Simulate an installed torchao 0.10.0 (the version preinstalled on Google Colab), so that the test doesn't
        # require a real torchao installation.
        find_spec = importlib.util.find_spec
        version = importlib.metadata.version

        def fake_find_spec(name, *args, **kwargs):
            if name == "torchao":
                return importlib.machinery.ModuleSpec("torchao", None)
            return find_spec(name, *args, **kwargs)

        def fake_version(name):
            if name == "torchao":
                return "0.10.0"
            return version(name)

        monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
        monkeypatch.setattr(importlib.metadata, "version", fake_version)
        is_torchao_available.cache_clear()
        yield
        is_torchao_available.cache_clear()

    def test_old_torchao_is_not_available(self, old_torchao_installed):
        with pytest.warns(UserWarning, match="incompatible version of torchao"):
            assert not is_torchao_available()

    @pytest.mark.parametrize("config_cls, config_kwargs", config_cases, ids=config_ids)
    def test_old_torchao_does_not_break_injection(
        self, old_torchao_installed, custom_module, config_cls, config_kwargs
    ):
        with pytest.warns(UserWarning, match="incompatible version of torchao"):
            get_peft_model(custom_module, config_cls(target_modules=["lin"], **config_kwargs))

    @pytest.mark.parametrize("config_cls, config_kwargs", config_cases, ids=config_ids)
    def test_no_warning_without_old_torchao(self, custom_module, config_cls, config_kwargs, recwarn):
        # without an incompatible torchao installed, there should be no warning
        is_torchao_available.cache_clear()
        get_peft_model(custom_module, config_cls(target_modules=["lin"], **config_kwargs))
        assert not any("incompatible version of torchao" in str(warning.message) for warning in recwarn.list)


class TestLowCpuMemUsage:
    """Test for the low CPU memory usage option for loading PEFT models.

    Note that we have `test_load_model_low_cpu_mem_usage` in the custom model and stable diffusion tests. Those are
    broad tests (i.e. testing all the supported PEFT methods) but not very deep (only testing if loading works and the
    device is correctly set). The test class here goes deeper but only tests LoRA, as checking all PEFT methods would
    be too much.

    """

    # test on CPU and optionally on accelerator device
    devices = ["cpu"]
    _device = infer_device()
    if _device != "cpu":
        devices.append(_device)

    model_id = "peft-internal-testing/tiny-random-OPTForCausalLM"

    def get_model(self):
        return AutoModelForCausalLM.from_pretrained(self.model_id)

    @pytest.fixture(scope="class")
    def lora_config(self):
        return LoraConfig(init_lora_weights=False, target_modules="all-linear")

    @pytest.fixture(scope="class")
    def lora_path(self, tmp_path_factory, lora_config):
        torch.manual_seed(0)
        tmp_path = tmp_path_factory.mktemp("lora")
        model = self.get_model()
        model = get_peft_model(model, lora_config)
        model.save_pretrained(tmp_path)
        return tmp_path

    @pytest.fixture(scope="class")
    def inputs(self):
        return {"input_ids": torch.randint(0, 100, (1, 10)), "attention_mask": torch.ones(1, 10)}

    @pytest.mark.parametrize("device", devices)
    def test_from_pretrained_low_cpu_mem_usage_works(self, device, inputs, lora_path):
        model = self.get_model().to(device)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        model = PeftModel.from_pretrained(model, lora_path, torch_device=device).eval()
        device_set_not_low_cpu_mem = {p.device.type for p in model.parameters()}
        logits_not_low_cpu_mem = model(**inputs).logits

        del model

        model = self.get_model().to(device)
        model = PeftModel.from_pretrained(model, lora_path, low_cpu_mem_usage=True, torch_device=device).eval()
        device_set_low_cpu_mem = {p.device.type for p in model.parameters()}
        logits_low_cpu_mem = model(**inputs).logits

        assert device_set_low_cpu_mem == device_set_not_low_cpu_mem
        assert torch.allclose(logits_low_cpu_mem, logits_not_low_cpu_mem, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize("device", devices)
    def test_load_adapter_low_cpu_mem_usage_works(self, device, inputs, lora_path, lora_config):
        model = self.get_model().to(device)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        torch.manual_seed(0)
        model = get_peft_model(model, lora_config)
        model.load_adapter(lora_path, adapter_name="other", torch_device=device)
        model.set_adapter("other")
        model.eval()
        device_set_not_low_cpu_mem = {p.device.type for p in model.parameters()}
        logits_not_low_cpu_mem = model(**inputs).logits

        del model

        model = self.get_model().to(device)
        torch.manual_seed(0)
        model = get_peft_model(model, lora_config)
        model.load_adapter(lora_path, adapter_name="other", low_cpu_mem_usage=True, torch_device=device)
        model.set_adapter("other")
        model.eval()
        device_set_low_cpu_mem = {p.device.type for p in model.parameters()}
        logits_low_cpu_mem = model(**inputs).logits

        assert device_set_low_cpu_mem == device_set_not_low_cpu_mem
        assert torch.allclose(logits_low_cpu_mem, logits_not_low_cpu_mem, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize("device", devices)
    def test_get_peft_model_low_cpu_mem_usage_works(self, device, inputs):
        # when calling get_peft_model, the PEFT weights will not be initialized on device but remain on meta
        model = self.get_model().to(device)
        model = get_peft_model(model, LoraConfig(target_modules="all-linear"), low_cpu_mem_usage=True)

        devices_lora_weights = {p.device for n, p in model.named_parameters() if "lora_" in n}
        expected = {torch.device("meta")}
        assert devices_lora_weights == expected

    @pytest.mark.parametrize("device", devices)
    def test_get_peft_model_with_task_type_low_cpu_mem_usage_works(self, device, inputs):
        # same as the previous test, but pass the task_type argument
        model = self.get_model().to(device)
        model = get_peft_model(
            model, LoraConfig(target_modules="all-linear", task_type="CAUSAL_LM"), low_cpu_mem_usage=True
        )

        devices_lora_weights = {p.device for n, p in model.named_parameters() if "lora_" in n}
        expected = {torch.device("meta")}
        assert devices_lora_weights == expected

    @pytest.mark.parametrize("device", devices)
    def test_inject_adapter_low_cpu_mem_usage_works(self, device, inputs, lora_path, lora_config):
        # external libs like transformers and diffusers use inject_adapter_in_model, let's check that this also works
        model = self.get_model().to(device)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        torch.manual_seed(0)
        model = get_peft_model(model, lora_config)
        model.load_adapter(lora_path, adapter_name="other", torch_device=device)
        model.set_adapter("other")
        model.eval()
        device_set_not_low_cpu_mem = {p.device.type for p in model.parameters()}
        logits_not_low_cpu_mem = model(**inputs).logits

        del model

        torch.manual_seed(0)
        model = self.get_model().to(device)
        inject_adapter_in_model(lora_config, model, low_cpu_mem_usage=True)
        device_set_before_loading = {p.device.type for p in model.parameters()}
        # at this stage, lora weights are still on meta device
        assert device_set_before_loading == {"meta", device}

        state_dict = load_file(lora_path / "adapter_model.safetensors")
        remapped_dict = {}
        prefix = "base_model.model."
        for key, val in state_dict.items():
            new_key = key[len(prefix) :]
            remapped_dict[new_key] = val.to(device)
        errors = set_peft_model_state_dict(model, remapped_dict, low_cpu_mem_usage=True)
        # sanity check: no unexpected keys
        assert not errors.unexpected_keys

        model.eval()
        device_set_low_cpu_mem = {p.device.type for p in model.parameters()}
        logits_low_cpu_mem = model(**inputs).logits

        assert device_set_low_cpu_mem == device_set_not_low_cpu_mem
        assert torch.allclose(logits_low_cpu_mem, logits_not_low_cpu_mem, atol=1e-6, rtol=1e-6)

    ############################
    # tests for PeftMixedModel #
    ############################

    @pytest.mark.parametrize("device", devices)
    def test_mixed_model_from_pretrained_low_cpu_mem_usage_works(self, device, inputs, lora_path):
        model = self.get_model().to(device)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        model = PeftMixedModel.from_pretrained(model, lora_path, torch_device=device).eval()
        device_set_not_low_cpu_mem = {p.device.type for p in model.parameters()}
        logits_not_low_cpu_mem = model(**inputs).logits

        del model

        model = self.get_model().to(device)
        model = PeftMixedModel.from_pretrained(model, lora_path, low_cpu_mem_usage=True, torch_device=device).eval()
        device_set_low_cpu_mem = {p.device.type for p in model.parameters()}
        logits_low_cpu_mem = model(**inputs).logits

        assert device_set_low_cpu_mem == device_set_not_low_cpu_mem
        assert torch.allclose(logits_low_cpu_mem, logits_not_low_cpu_mem, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize("device", devices)
    def test_mixed_model_load_adapter_low_cpu_mem_usage_works(self, device, inputs, lora_path, lora_config):
        model = self.get_model().to(device)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        torch.manual_seed(0)
        model = PeftModel.from_pretrained(model, lora_path)
        model.load_adapter(lora_path, adapter_name="other", torch_device=device)
        model.set_adapter("other")
        model.eval()
        device_set_not_low_cpu_mem = {p.device.type for p in model.parameters()}
        logits_not_low_cpu_mem = model(**inputs).logits

        del model

        model = self.get_model().to(device)
        torch.manual_seed(0)
        model = PeftModel.from_pretrained(model, lora_path)
        model.load_adapter(lora_path, adapter_name="other", low_cpu_mem_usage=True, torch_device=device)
        model.set_adapter("other")
        model.eval()
        device_set_low_cpu_mem = {p.device.type for p in model.parameters()}
        logits_low_cpu_mem = model(**inputs).logits

        assert device_set_low_cpu_mem == device_set_not_low_cpu_mem
        assert torch.allclose(logits_low_cpu_mem, logits_not_low_cpu_mem, atol=1e-6, rtol=1e-6)


class TestFromPretrainedKeyWarnings:
    model_id = "peft-internal-testing/tiny-random-OPTForCausalLM"

    def _load_base_model(self):
        with hub_online_once(self.model_id):
            return AutoModelForCausalLM.from_pretrained(self.model_id)

    def test_missing_keys_warning(self, recwarn, tmp_path):
        # For more context, see issue 2115
        # When loading a PEFT adapter and we're missing a PEFT-specific weight, there should be a warning.
        model = self._load_base_model()
        config = LoraConfig()
        model = get_peft_model(model, config)
        state_dict = model.state_dict()

        # first, sanity check that there are no warnings if no key is missing
        model.save_pretrained(tmp_path)
        del model
        model = self._load_base_model()
        model = PeftModel.from_pretrained(model, tmp_path)
        msg = "Found missing adapter keys"
        assert not any(msg in str(w.message) for w in recwarn.list)

        # remove a key from the state_dict
        missing_key = "base_model.model.model.decoder.layers.0.self_attn.v_proj.lora_A.default.weight"

        def new_state_dict():
            return {k: v for k, v in state_dict.items() if k != missing_key}

        model.state_dict = new_state_dict
        model.save_pretrained(tmp_path)
        del model

        model = self._load_base_model()
        model = PeftModel.from_pretrained(model, tmp_path)
        assert any(msg in str(w.message) for w in recwarn.list)
        assert any(missing_key in str(w.message) for w in recwarn.list)

    def test_unexpected_keys_warning(self, recwarn, tmp_path):
        # See issue 3804. Unexpected adapter keys are reported the same way as missing ones.
        model = self._load_base_model()
        config = LoraConfig()
        model = get_peft_model(model, config)
        state_dict = model.state_dict()
        extra_key = "base_model.model.model.decoder.layers.0.self_attn.v_proj.lora_A.default.extra_weight"

        def new_state_dict():
            out = dict(state_dict)
            out[extra_key] = state_dict[
                "base_model.model.model.decoder.layers.0.self_attn.v_proj.lora_A.default.weight"
            ]
            return out

        model.state_dict = new_state_dict
        model.save_pretrained(tmp_path)
        del model

        model = self._load_base_model()
        model = PeftModel.from_pretrained(model, tmp_path)
        assert any("unexpected adapter keys" in str(w.message) for w in recwarn.list)
        # the adapter name segment is stripped from the reported key (it's re-inserted on load, not part of the file)
        assert any("extra_weight" in str(w.message) for w in recwarn.list)


class TestStrictAdapterCheck:
    """Tests for the `strict_adapter_check` argument to `load_adapter` and `from_pretrained`. See issue 3804."""

    model_id = "peft-internal-testing/tiny-random-OPTForCausalLM"
    some_key = "base_model.model.model.decoder.layers.0.self_attn.v_proj.lora_A.default.weight"
    extra_key = "base_model.model.model.decoder.layers.0.self_attn.v_proj.lora_A.default.extra_weight"

    def _load_base_model(self, model_id=None):
        model_id = model_id or self.model_id
        with hub_online_once(model_id):
            return AutoModelForCausalLM.from_pretrained(model_id)

    @pytest.fixture
    def model(self):
        return get_peft_model(self._load_base_model(), LoraConfig())

    @pytest.fixture
    def state_dict(self, model):
        return model.state_dict()

    @pytest.fixture
    def state_dict_missing_key(self, state_dict):
        return {k: v for k, v in state_dict.items() if k != self.some_key}

    @pytest.fixture
    def state_dict_unexpected_key(self, state_dict):
        return {**state_dict, self.extra_key: state_dict[self.some_key]}

    @pytest.fixture
    def state_dict_missing_and_unexpected_key(self, state_dict):
        out = {k: v for k, v in state_dict.items() if k != self.some_key}
        out[self.extra_key] = state_dict[self.some_key]
        return out

    @staticmethod
    def _save_with_state_dict(model, state_dict, path):
        # save_pretrained reads model.state_dict(), so overriding it writes a checkpoint with the desired defect
        model.state_dict = lambda: state_dict
        model.save_pretrained(path)

    def test_load_adapter_strict_adapter_check_passes_on_clean_load(self, model, tmp_path):
        model.save_pretrained(tmp_path)
        model = get_peft_model(self._load_base_model(), LoraConfig())
        # should not raise
        model.load_adapter(tmp_path, adapter_name="other", strict_adapter_check="error")

    def test_load_adapter_strict_adapter_check_raises_on_missing_key(self, model, state_dict_missing_key, tmp_path):
        self._save_with_state_dict(model, state_dict_missing_key, tmp_path)

        model = get_peft_model(self._load_base_model(), LoraConfig())
        with pytest.raises(RuntimeError, match="missing adapter keys"):
            model.load_adapter(tmp_path, adapter_name="other", strict_adapter_check="error")
        assert "other" not in model.peft_config
        # without strict_adapter_check, the same checkpoint loads and does not raise
        model.load_adapter(tmp_path, adapter_name="other")

    def test_load_adapter_strict_adapter_check_raises_on_unexpected_key(
        self, model, state_dict_unexpected_key, tmp_path
    ):
        self._save_with_state_dict(model, state_dict_unexpected_key, tmp_path)

        model = get_peft_model(self._load_base_model(), LoraConfig())
        with pytest.raises(RuntimeError, match="unexpected adapter keys"):
            model.load_adapter(tmp_path, adapter_name="other", strict_adapter_check="error")
        assert "other" not in model.peft_config
        # without strict_adapter_check, the same checkpoint loads and does not raise
        model.load_adapter(tmp_path, adapter_name="other")

    def test_load_adapter_strict_adapter_check_raises_on_missing_and_unexpected_key(
        self, model, state_dict_missing_and_unexpected_key, tmp_path
    ):
        self._save_with_state_dict(model, state_dict_missing_and_unexpected_key, tmp_path)

        model = get_peft_model(self._load_base_model(), LoraConfig())
        # both problems are reported in the same error
        with pytest.raises(RuntimeError, match="missing adapter keys.*unexpected adapter keys"):
            model.load_adapter(tmp_path, adapter_name="other", strict_adapter_check="error")
        model.load_adapter(tmp_path, adapter_name="other")

    def test_load_adapter_default_warns_and_does_not_raise(self, model, state_dict_missing_key, tmp_path):
        self._save_with_state_dict(model, state_dict_missing_key, tmp_path)

        model = get_peft_model(self._load_base_model(), LoraConfig())
        # the default is strict_adapter_check="warn": load_adapter itself warns, and does not raise
        with pytest.warns(UserWarning, match="Found missing adapter keys"):
            result = model.load_adapter(tmp_path, adapter_name="other")
        # loading under a new adapter name re-inserts that name into the reported key
        assert self.some_key.replace(".default.", ".other.") in result.missing_keys

    def test_load_adapter_strict_adapter_check_ignore_is_silent(
        self, recwarn, model, state_dict_missing_and_unexpected_key, tmp_path
    ):
        self._save_with_state_dict(model, state_dict_missing_and_unexpected_key, tmp_path)

        model = get_peft_model(self._load_base_model(), LoraConfig())
        result = model.load_adapter(tmp_path, adapter_name="other", strict_adapter_check="ignore")
        assert not any("adapter keys" in str(w.message) for w in recwarn.list)
        # the load result is still returned, so callers can inspect it themselves
        assert result.missing_keys and result.unexpected_keys

    def test_load_adapter_strict_adapter_check_no_warning_on_clean_load(self, recwarn, model, tmp_path):
        model.save_pretrained(tmp_path)
        model = get_peft_model(self._load_base_model(), LoraConfig())
        model.load_adapter(tmp_path, adapter_name="other")
        assert not any("adapter keys" in str(w.message) for w in recwarn.list)

    @pytest.mark.parametrize("bad_value", [True, False, "strict", None])
    def test_strict_adapter_check_invalid_value_raises(self, model, bad_value, tmp_path):
        model.save_pretrained(tmp_path)
        model = get_peft_model(self._load_base_model(), LoraConfig())
        with pytest.raises(ValueError, match="strict_adapter_check must be one of"):
            model.load_adapter(tmp_path, adapter_name="other", strict_adapter_check=bad_value)

    def test_from_pretrained_strict_adapter_check_ignore_is_silent(
        self, recwarn, model, state_dict_missing_key, tmp_path
    ):
        self._save_with_state_dict(model, state_dict_missing_key, tmp_path)

        PeftModel.from_pretrained(self._load_base_model(), tmp_path, strict_adapter_check="ignore")
        assert not any("adapter keys" in str(w.message) for w in recwarn.list)

    def test_from_pretrained_strict_adapter_check_raises(self, model, state_dict_missing_key, tmp_path):
        self._save_with_state_dict(model, state_dict_missing_key, tmp_path)

        base = self._load_base_model()
        with pytest.raises(RuntimeError, match="missing adapter keys"):
            PeftModel.from_pretrained(base, tmp_path, strict_adapter_check="error")

    def test_strict_adapter_check_ignores_shared_and_prompt_encoder_keys(self, tmp_path):
        # VB-LoRA's shared vector bank and the prompt encoder path must not trip strict_adapter_check: these are
        # expected to differ from a plain per-layer key comparison for structural reasons, not load problems.
        config = VBLoRAConfig(target_modules=["q_proj", "v_proj"], vector_length=1, num_vectors=2)
        model = get_peft_model(self._load_base_model(), config)
        model.save_pretrained(tmp_path)
        del model

        # should not raise: vblora_vector_bank round-trips correctly, nothing structurally missing/unexpected
        PeftModel.from_pretrained(self._load_base_model(), tmp_path, strict_adapter_check="error")

    def test_strict_adapter_check_ignores_prompt_tuning_keys(self, tmp_path):
        # Plain prompt tuning: the prompt encoder's state (prompt_embeddings) is loaded through
        # BasePromptEncoder._load_adapter_state_dict, not model.load_state_dict, and must not trip
        # strict_adapter_check.
        config = PromptTuningConfig(task_type="CAUSAL_LM", num_virtual_tokens=4)
        model = get_peft_model(self._load_base_model(), config)
        model.save_pretrained(tmp_path)
        del model

        # should not raise
        PeftModel.from_pretrained(self._load_base_model(), tmp_path, strict_adapter_check="error")

    def test_strict_adapter_check_ignores_multitask_prompt_tuning_keys(self, tmp_path):
        # MultitaskPromptTuning loads prefix_task_cols and prefix_task_rows through the prompt encoder in addition to
        # prompt_embeddings, none of them backed by a real model.load_state_dict path. Checking only for the literal
        # key "prompt_embeddings" would wrongly flag them, the general rule is that every prompt learning key loaded
        # this way is a flat, top-level key with no "." in it.
        model_id = "peft-internal-testing/tiny-random-LlamaForCausalLM"
        config = MultitaskPromptTuningConfig(task_type="CAUSAL_LM", num_virtual_tokens=4, num_tasks=1)
        model = get_peft_model(self._load_base_model(model_id), config)
        model.save_pretrained(tmp_path)
        del model

        # should not raise
        PeftModel.from_pretrained(self._load_base_model(model_id), tmp_path, strict_adapter_check="error")


class TestLoadAdapterFailureRollback:
    """Tests that failed `load_adapter` calls roll back newly added adapters without leaving stale state. See #4127."""

    @pytest.mark.parametrize("low_cpu_mem_usage", [False, True])
    @pytest.mark.parametrize("is_trainable", [False, True])
    def test_load_adapter_rollback_and_retry_different_rank(self, tmp_path, low_cpu_mem_usage, is_trainable):
        torch.manual_seed(0)
        base_model = nn.Sequential(nn.Linear(8, 8))
        model = get_peft_model(
            copy.deepcopy(base_model),
            LoraConfig(r=4, target_modules=["0"], init_lora_weights=False),
        )
        broken_dir = tmp_path / "broken_r4"
        model.save_pretrained(broken_dir)
        (broken_dir / "adapter_model.safetensors").write_bytes(b"bad")

        torch.manual_seed(1)
        valid_r8_model = get_peft_model(
            copy.deepcopy(base_model),
            LoraConfig(r=8, target_modules=["0"], init_lora_weights=False),
        )
        valid_r8_dir = tmp_path / "valid_r8"
        valid_r8_model.save_pretrained(valid_r8_dir)
        valid_r8_model.eval()

        x = torch.ones(2, 8)
        model.eval()
        with torch.inference_mode():
            expected_default = model(x)
            expected_r8 = valid_r8_model(x)
        existing_requires_grad = {name: param.requires_grad for name, param in model.named_parameters()}

        with pytest.raises(SafetensorError):
            model.load_adapter(
                broken_dir,
                adapter_name="broken",
                torch_device="cpu",
                low_cpu_mem_usage=low_cpu_mem_usage,
                is_trainable=is_trainable,
            )

        assert list(model.peft_config) == ["default"]
        assert model.active_adapters == ["default"]
        assert not any(p.is_meta for p in model.parameters())
        assert {name: param.requires_grad for name, param in model.named_parameters()} == existing_requires_grad
        with pytest.raises(ValueError):
            model.set_adapter("broken")
        with torch.inference_mode():
            assert torch.allclose(model(x), expected_default)

        # Retrying under the same name with a different rank would raise a shape mismatch if stale layers remained.
        model.load_adapter(
            valid_r8_dir,
            adapter_name="broken",
            torch_device="cpu",
            low_cpu_mem_usage=low_cpu_mem_usage,
            is_trainable=is_trainable,
        )
        assert "broken" in model.peft_config
        assert not any(p.is_meta for p in model.parameters())
        model.set_adapter("broken", inference_mode=True)
        model.eval()
        with torch.inference_mode():
            assert torch.allclose(model(x), expected_r8)

    @pytest.mark.parametrize("low_cpu_mem_usage", [False, True])
    def test_load_adapter_rollback_on_state_dict_shape_mismatch(self, tmp_path, low_cpu_mem_usage):
        torch.manual_seed(0)
        base_model = nn.Sequential(nn.Linear(8, 8))
        model = get_peft_model(base_model, LoraConfig(r=4, target_modules=["0"], init_lora_weights=False))
        bad_shape_dir = tmp_path / "bad_shape"
        model.save_pretrained(bad_shape_dir)

        weights_path = bad_shape_dir / "adapter_model.safetensors"
        state_dict = load_file(weights_path)
        first_key = next(iter(state_dict))
        state_dict[first_key] = torch.zeros(1, 1)
        save_file(state_dict, weights_path)

        x = torch.ones(2, 8)
        model.eval()
        with torch.inference_mode():
            expected_default = model(x)

        with pytest.raises(RuntimeError):
            model.load_adapter(
                bad_shape_dir,
                adapter_name="broken",
                torch_device="cpu",
                low_cpu_mem_usage=low_cpu_mem_usage,
            )

        assert list(model.peft_config) == ["default"]
        assert model.active_adapters == ["default"]
        assert not any(p.is_meta for p in model.parameters())
        with torch.inference_mode():
            assert torch.allclose(model(x), expected_default)

    def test_load_adapter_rollback_prompt_learning(self, tmp_path):
        model_id = "peft-internal-testing/tiny-random-OPTForCausalLM"
        with hub_online_once(model_id):
            base_model = AutoModelForCausalLM.from_pretrained(model_id)
        config = PromptTuningConfig(task_type="CAUSAL_LM", num_virtual_tokens=4)
        model = get_peft_model(base_model, config)
        model.eval()

        valid_dir = tmp_path / "valid"
        model.save_pretrained(valid_dir)
        broken_dir = tmp_path / "broken"
        broken_dir.mkdir()
        (broken_dir / "adapter_config.json").write_bytes((valid_dir / "adapter_config.json").read_bytes())
        (broken_dir / "adapter_model.safetensors").write_bytes(b"bad")

        input_ids = torch.tensor([[1, 2, 3]])
        with torch.inference_mode():
            expected_logits = model(input_ids=input_ids).logits

        with pytest.raises(SafetensorError):
            model.load_adapter(broken_dir, adapter_name="broken", torch_device="cpu", low_cpu_mem_usage=True)

        assert list(model.peft_config) == ["default"]
        assert "broken" not in model.prompt_encoder
        assert "broken" not in model.prompt_tokens
        assert not any(p.is_meta for p in model.parameters())
        with torch.inference_mode():
            assert torch.allclose(model(input_ids=input_ids).logits, expected_logits)

        model.load_adapter(valid_dir, adapter_name="broken", torch_device="cpu", low_cpu_mem_usage=True)
        assert "broken" in model.peft_config
        model.set_adapter("broken")
        model.eval()
        with torch.inference_mode():
            assert torch.allclose(model(input_ids=input_ids).logits, expected_logits)

    def test_load_adapter_rollback_prompt_learning_seq_cls_multiple_adapters(self, tmp_path):
        # Deleting an inactive prompt-learning adapter on a model with an auxiliary classifier wrapper must only
        # pass the active adapter (not all remaining adapters) to `_delete_auxiliary_adapter`, so rollback does not
        # raise ValueError and mask the original load failure.
        torch.manual_seed(0)
        base_config = LlamaConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_labels=2,
            pad_token_id=0,
        )
        base_model = LlamaForSequenceClassification(base_config)
        prompt_config = PromptTuningConfig(task_type="SEQ_CLS", num_virtual_tokens=2)
        model = get_peft_model(base_model, prompt_config)
        model.add_adapter("second", copy.deepcopy(prompt_config))
        model.set_adapter("second")
        model.eval()

        broken_dir = tmp_path / "broken"
        model.save_pretrained(broken_dir, selected_adapters=["second"])
        broken_adapter_dir = broken_dir / "second"
        (broken_adapter_dir / "adapter_model.safetensors").write_bytes(b"bad")

        input_ids = torch.tensor([[1, 2, 3]])
        with torch.inference_mode():
            expected_logits = model(input_ids=input_ids).logits

        with pytest.raises(SafetensorError):
            model.load_adapter(broken_adapter_dir, adapter_name="broken", torch_device="cpu", low_cpu_mem_usage=True)

        assert list(model.peft_config) == ["default", "second"]
        assert model.active_adapters == ["second"]
        assert "broken" not in model.prompt_encoder
        assert "broken" not in model.prompt_tokens
        assert "broken" not in model.base_model.score.modules_to_save
        with torch.inference_mode():
            assert torch.allclose(model(input_ids=input_ids).logits, expected_logits)

    @pytest.mark.parametrize("low_cpu_mem_usage", [False, True])
    def test_load_adapter_rollback_restores_shared_embedding_weights(self, tmp_path, low_cpu_mem_usage):
        # When a checkpoint saves shared embedding weights (`save_embedding_layers=True`) and fails strict validation
        # after `set_peft_model_state_dict`, rollback must restore the shared weights so the original adapter's
        # predictions remain unchanged.
        model_id = "peft-internal-testing/tiny-random-OPTForCausalLM"
        with hub_online_once(model_id):
            base_model = AutoModelForCausalLM.from_pretrained(model_id)

        torch.manual_seed(0)
        model = get_peft_model(copy.deepcopy(base_model), LoraConfig(init_lora_weights=False))
        model.eval()

        # Create a checkpoint with modified shared embeddings and a missing lora_B key to trip strict_adapter_check.
        bad_model = get_peft_model(copy.deepcopy(base_model), LoraConfig(init_lora_weights=False))
        with torch.no_grad():
            bad_model.get_input_embeddings().weight.add_(1.0)
        bad_dir = tmp_path / "bad_embed"
        bad_model.save_pretrained(bad_dir, save_embedding_layers=True)
        weights_path = bad_dir / "adapter_model.safetensors"
        state_dict = load_file(weights_path)
        missing_key = next(k for k in state_dict if "lora_B" in k)
        del state_dict[missing_key]
        save_file(state_dict, weights_path)

        input_ids = torch.tensor([[1, 2, 3]])
        orig_embed = model.get_input_embeddings().weight.detach().clone()
        with torch.inference_mode():
            expected_logits = model(input_ids=input_ids).logits

        with pytest.raises(RuntimeError, match="missing adapter keys"):
            model.load_adapter(
                bad_dir,
                adapter_name="other",
                torch_device="cpu",
                low_cpu_mem_usage=low_cpu_mem_usage,
                strict_adapter_check="error",
            )

        assert list(model.peft_config) == ["default"]
        assert torch.equal(model.get_input_embeddings().weight, orig_embed)
        with torch.inference_mode():
            assert torch.allclose(model(input_ids=input_ids).logits, expected_logits)

    def test_load_adapter_rollback_unwraps_newly_wrapped_modules(self, tmp_path):
        # A failed load that wraps a previously plain module in a tuner layer (or ModulesToSaveWrapper) must unwrap it
        # during rollback so retrying under the same name with a different target/modules_to_save split works.
        class TwoLayerNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Linear(8, 8)
                self.b = nn.Linear(8, 8)

            def forward(self, x):
                return self.b(self.a(x))

        torch.manual_seed(0)
        base_model = TwoLayerNet()
        model = get_peft_model(copy.deepcopy(base_model), LoraConfig(target_modules=["a"], init_lora_weights=False))

        broken_b_tuner_dir = tmp_path / "broken_b_tuner"
        get_peft_model(
            copy.deepcopy(base_model), LoraConfig(target_modules=["b"], init_lora_weights=False)
        ).save_pretrained(broken_b_tuner_dir)
        (broken_b_tuner_dir / "adapter_model.safetensors").write_bytes(b"bad")

        valid_b_saved_dir = tmp_path / "valid_b_saved"
        get_peft_model(
            copy.deepcopy(base_model),
            LoraConfig(target_modules=["a"], modules_to_save=["b"], init_lora_weights=False),
        ).save_pretrained(valid_b_saved_dir)

        with pytest.raises(SafetensorError):
            model.load_adapter(broken_b_tuner_dir, adapter_name="broken", torch_device="cpu", low_cpu_mem_usage=True)

        assert list(model.peft_config) == ["default"]
        assert isinstance(model.base_model.model.b, nn.Linear)
        # Retrying with `b` in modules_to_save would fail with TypeError if the empty LoRA wrapper remained.
        model.load_adapter(valid_b_saved_dir, adapter_name="broken", torch_device="cpu", low_cpu_mem_usage=True)
        assert "broken" in model.peft_config

        # Also check the reverse: a failed adapter that newly wrapped `b` in ModulesToSaveWrapper must unwrap it.
        model2 = get_peft_model(copy.deepcopy(base_model), LoraConfig(target_modules=["a"], init_lora_weights=False))
        broken_b_saved_dir = tmp_path / "broken_b_saved"
        get_peft_model(
            copy.deepcopy(base_model),
            LoraConfig(target_modules=["a"], modules_to_save=["b"], init_lora_weights=False),
        ).save_pretrained(broken_b_saved_dir)
        (broken_b_saved_dir / "adapter_model.safetensors").write_bytes(b"bad")

        valid_b_tuner_dir = tmp_path / "valid_b_tuner"
        get_peft_model(
            copy.deepcopy(base_model), LoraConfig(target_modules=["b"], init_lora_weights=False)
        ).save_pretrained(valid_b_tuner_dir)

        with pytest.raises(SafetensorError):
            model2.load_adapter(broken_b_saved_dir, adapter_name="broken", torch_device="cpu", low_cpu_mem_usage=True)

        assert list(model2.peft_config) == ["default"]
        assert isinstance(model2.base_model.model.b, nn.Linear)
        model2.load_adapter(valid_b_tuner_dir, adapter_name="broken", torch_device="cpu", low_cpu_mem_usage=True)
        assert "broken" in model2.peft_config

    def test_load_adapter_rollback_preserves_frozen_trainable_tokens(self, tmp_path):
        # Deleting an inactive adapter with TrainableTokensWrapper must not unfreeze an already-active frozen adapter.
        class EmbLinear(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(16, 8)
                self.lin = nn.Linear(8, 8)

            def forward(self, x):
                return self.lin(self.emb(x))

        torch.manual_seed(0)
        config = LoraConfig(target_modules=["lin"], trainable_token_indices={"emb": [0, 1]}, init_lora_weights=False)
        model = get_peft_model(EmbLinear(), config)
        broken_dir = tmp_path / "broken_tokens"
        model.save_pretrained(broken_dir)
        (broken_dir / "adapter_model.safetensors").write_bytes(b"bad")

        model.set_adapter("default", inference_mode=True)
        assert all(not p.requires_grad for p in model.parameters())

        with pytest.raises(SafetensorError):
            model.load_adapter(broken_dir, adapter_name="broken", torch_device="cpu", low_cpu_mem_usage=True)

        assert list(model.peft_config) == ["default"]
        assert model.active_adapters == ["default"]
        assert all(not p.requires_grad for p in model.parameters())


class TestNamingConflictWarning:
    """
    Tests for warnings related to naming conflicts between adapter names and tuner prefixes. References: Issue 2252
    """

    @pytest.fixture(autouse=True)
    def setup(self):
        self.peft_config = LoraConfig()
        self.prefix = PEFT_TYPE_TO_PREFIX_MAPPING[self.peft_config.peft_type]
        self.base_model = AutoModelForCausalLM.from_pretrained("peft-internal-testing/tiny-random-OPTForCausalLM")

    def _save_and_reload_model(self, model, adapter_name, tmp_path):
        # Helper method to save and reload the PEFT model
        model.save_pretrained(tmp_path, selected_adapters=[adapter_name])
        del model
        reloaded_base_model = AutoModelForCausalLM.from_pretrained(tmp_path / adapter_name)
        return PeftModel.from_pretrained(reloaded_base_model, tmp_path / adapter_name)

    def test_no_warning_without_naming_conflict_get_peft_model(self, recwarn):
        # No warning should be raised when there is no naming conflict during get_peft_model.
        non_conflict_adapter = "adapter"
        _ = get_peft_model(self.base_model, self.peft_config, adapter_name=non_conflict_adapter)
        expected_msg = f"Adapter name '{non_conflict_adapter}' should not be contained in the prefix '{self.prefix}'."
        assert not any(expected_msg in str(w.message) for w in recwarn.list)

    def test_no_warning_without_naming_conflict_add_adapter(self, recwarn):
        # No warning should be raised when adding an adapter without naming conflict.
        non_conflict_adapter = "adapter"
        other_non_conflict_adapter = "other_adapter"
        model = get_peft_model(self.base_model, self.peft_config, adapter_name=non_conflict_adapter)
        _ = model.add_adapter(other_non_conflict_adapter, self.peft_config)
        expected_msg = (
            f"Adapter name '{other_non_conflict_adapter}' should not be contained in the prefix '{self.prefix}'."
        )
        assert not any(expected_msg in str(w.message) for w in recwarn.list)

    def test_no_warning_without_naming_conflict_save_and_load(self, recwarn, tmp_path):
        # No warning should be raised when saving and loading the model without naming conflict.
        non_conflict_adapter = "adapter"
        model = get_peft_model(self.base_model, self.peft_config, adapter_name=non_conflict_adapter)
        _ = self._save_and_reload_model(model, non_conflict_adapter, tmp_path)
        expected_msg = f"Adapter name '{non_conflict_adapter}' should not be contained in the prefix '{self.prefix}'."
        assert not any(expected_msg in str(w.message) for w in recwarn.list)

    def test_warning_naming_conflict_get_peft_model(self, recwarn):
        # Warning is raised when the adapter name conflicts with the prefix in get_peft_model.
        conflicting_adapter_name = self.prefix[:-1]
        _ = get_peft_model(self.base_model, self.peft_config, adapter_name=conflicting_adapter_name)
        expected_msg = (
            f"Adapter name '{conflicting_adapter_name}' should not be contained in the prefix '{self.prefix}'."
        )
        assert any(expected_msg in str(w.message) for w in recwarn.list)

    def test_warning_naming_conflict_add_adapter(self, recwarn):
        # Warning is raised when adding an adapter with a name that conflicts with the prefix.
        conflicting_adapter = self.prefix[1:]
        non_conflict_adapter = "adapter"
        model = get_peft_model(self.base_model, self.peft_config, adapter_name=non_conflict_adapter)
        _ = model.add_adapter(conflicting_adapter, self.peft_config)
        expected_msg = f"Adapter name '{conflicting_adapter}' should not be contained in the prefix '{self.prefix}'."
        assert any(expected_msg in str(w.message) for w in recwarn.list)

    def test_warning_naming_conflict_save_and_load(self, recwarn, tmp_path):
        # Warning is raised when saving and loading the model with a naming conflict.
        conflicting_adapter = self.prefix[:-1]
        model = get_peft_model(self.base_model, self.peft_config, adapter_name=conflicting_adapter)
        _ = self._save_and_reload_model(model, conflicting_adapter, tmp_path)
        expected_msg = f"Adapter name '{conflicting_adapter}' should not be contained in the prefix '{self.prefix}'."
        assert any(expected_msg in str(w.message) for w in recwarn.list)


class TestCordaInitialization:
    """Test class to check the initialization of CorDA adapters."""

    torch_device = infer_device()

    def get_model(self):
        class MyModule(nn.Module):
            def __init__(self):
                super().__init__()
                # choose a large weight so that averages are close to expected values
                self.linear = nn.Linear(1000, 1000)

            def forward(self, x):
                return self.linear(x)

        return MyModule().eval().to(self.torch_device)

    @pytest.fixture
    def data(self):
        # larger data is required to pass KPM test
        torch.manual_seed(233)
        return torch.rand(1000, 1000).to(self.torch_device)

    @pytest.mark.parametrize("corda_method", ("ipm", "kpm"))
    def test_lora_corda_no_redundant_fields(self, data, corda_method):
        original_model = self.get_model()
        model = deepcopy(original_model)

        corda_config = CordaConfig(
            corda_method=corda_method,
        )
        config = LoraConfig(
            init_lora_weights="corda",
            target_modules=["linear"],
            corda_config=corda_config,
        )
        preprocess_corda(
            model,
            config,
            run_model=lambda: model(data),
            hooked_model=model,
        )
        peft_model = get_peft_model(model, config)

        # check if the redundant fields are removed
        assert not hasattr(peft_model.base_model.linear, "sample_count")
        assert not hasattr(peft_model.base_model.linear, "covariance_matrix")
        assert not hasattr(peft_model.base_model.linear, "corda_method")
        assert not hasattr(peft_model.base_model.linear, "rank")
        assert not hasattr(peft_model.base_model.linear, "eigens")

        # legacy debug fields
        assert not hasattr(peft_model.base_model.linear, "mean")
        assert not hasattr(peft_model.base_model.linear, "std")

    @pytest.mark.parametrize("corda_method", ("ipm", "kpm"))
    def test_lora_corda_sample_count(self, data, corda_method):
        original_model = self.get_model()
        model = deepcopy(original_model)

        corda_config = CordaConfig(
            corda_method=corda_method,
            prune_temporary_fields=False,
        )
        config = LoraConfig(
            init_lora_weights="corda",
            target_modules=["linear"],
            corda_config=corda_config,
        )
        preprocess_corda(
            model,
            config,
            run_model=lambda: [model(data), model(data)],  # running model twice to test `sample_count`
            hooked_model=model,
        )

        # covariance of linear should be data.T @ data
        layer = model.linear
        assert hasattr(layer, "covariance_matrix")
        assert torch.allclose(layer.covariance_matrix, data.T @ data, atol=1e-06)

        # sample count of linear should be 2
        assert hasattr(layer, "sample_count")
        assert layer.sample_count == 2

    @pytest.mark.parametrize("corda_method", ("ipm", "kpm"))
    def test_lora_corda_hook_unregister(self, data, corda_method):
        original_model = self.get_model()
        model = deepcopy(original_model)

        hook_call_count = 0

        def hook(*args):
            nonlocal hook_call_count
            hook_call_count += 1

        model.linear.register_forward_hook(hook)

        corda_config = CordaConfig(
            corda_method=corda_method,
            prune_temporary_fields=False,
        )
        config = LoraConfig(
            init_lora_weights="corda",
            target_modules=["linear"],
            corda_config=corda_config,
        )
        preprocess_corda(
            model,
            config,
            run_model=lambda: model(data),
            hooked_model=model,
        )

        # after preprocessing, external and internal hook should be run once
        assert hook_call_count == 1
        assert model.linear.sample_count == 1

        # run preprocessed model once
        model(data)[0]

        # the external hook should be kept, but the internal hook should be gone
        assert hook_call_count == 2
        assert model.linear.sample_count == 1

    @pytest.mark.parametrize("corda_method", ("ipm", "kpm"))
    def test_lora_corda_linear_init_default(self, data, tmp_path, corda_method):
        original_model = self.get_model()
        model = deepcopy(original_model)
        output_base = model(data)[0]

        corda_config = CordaConfig(
            cache_file=tmp_path / "corda_cache.pt",
            covariance_file=tmp_path / "covariance_cache.pt",
            corda_method=corda_method,
        )
        config = LoraConfig(
            init_lora_weights="corda",
            target_modules=["linear"],
            corda_config=corda_config,
        )
        preprocess_corda(
            model,
            config,
            run_model=lambda: model(data),
            hooked_model=model,
        )
        peft_model = get_peft_model(model, config)

        # check if adapter performs an identity transformantion
        assert torch.allclose(output_base, peft_model(data)[0], atol=1e-06)

        # modify the weights, or else the adapter performs an identity transformation
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        output_corda = peft_model(data)[0]

        # sanity check
        tol = 1e-06
        assert not torch.allclose(output_base, output_corda, atol=tol, rtol=tol)

        # if load SVD result from cache, the output should be the same
        model = deepcopy(original_model)
        config = LoraConfig(
            init_lora_weights="corda",
            target_modules=["linear"],
            corda_config=CordaConfig(cache_file=tmp_path / "corda_cache.pt", corda_method=corda_method),
        )
        preprocess_corda(model, config)
        peft_model = get_peft_model(model, config)
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        assert torch.allclose(output_corda, peft_model(data)[0], atol=1e-06)

        # if load covariance from cache, the output should be the same
        model = deepcopy(original_model)
        config = LoraConfig(
            init_lora_weights="corda",
            target_modules=["linear"],
            corda_config=CordaConfig(covariance_file=tmp_path / "covariance_cache.pt", corda_method=corda_method),
        )
        preprocess_corda(model, config)
        peft_model = get_peft_model(model, config)
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        assert torch.allclose(output_corda, peft_model(data)[0], atol=1e-06)

    @pytest.mark.parametrize("corda_method", ("ipm", "kpm"))
    def test_lora_corda_hooked_model_linear_init_default(self, data, tmp_path, corda_method):
        original_model = self.get_model()
        model = deepcopy(original_model)
        hooked_model = deepcopy(model)
        output_base = model(data)[0]

        corda_config = CordaConfig(
            cache_file=tmp_path / "corda_cache.pt",
            covariance_file=tmp_path / "covariance_cache.pt",
            corda_method=corda_method,
        )
        config = LoraConfig(
            init_lora_weights="corda",
            target_modules=["linear"],
            corda_config=corda_config,
        )

        # difference from the above test: this test uses a copied model as hooked model
        preprocess_corda(
            model,
            config,
            run_model=lambda: hooked_model(data),
            hooked_model=hooked_model,
        )
        peft_model = get_peft_model(model, config)

        # check if adapter performs an identity transformantion
        assert torch.allclose(output_base, peft_model(data)[0], atol=1e-06)

        # modify the weights, or else the adapter performs an identity transformation
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        output_corda = peft_model(data)[0]

        # sanity check
        tol = 1e-06
        assert not torch.allclose(output_base, output_corda, atol=tol, rtol=tol)

        # if load SVD result from cache, the output should be the same
        model = deepcopy(original_model)
        config = LoraConfig(
            init_lora_weights="corda",
            target_modules=["linear"],
            corda_config=CordaConfig(cache_file=tmp_path / "corda_cache.pt", corda_method=corda_method),
        )
        preprocess_corda(model, config)
        peft_model = get_peft_model(model, config)
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        assert torch.allclose(output_corda, peft_model(data)[0], atol=1e-06)

        # if load covariance from cache, the output should be the same
        model = deepcopy(original_model)
        config = LoraConfig(
            init_lora_weights="corda",
            target_modules=["linear"],
            corda_config=CordaConfig(covariance_file=tmp_path / "covariance_cache.pt", corda_method=corda_method),
        )
        preprocess_corda(model, config)
        peft_model = get_peft_model(model, config)
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        assert torch.allclose(output_corda, peft_model(data)[0], atol=1e-06)

    @pytest.mark.parametrize("corda_method", ("ipm", "kpm"))
    def test_lora_corda_linear_init_default_with_rank_pattern(self, data, tmp_path, corda_method):
        original_model = self.get_model()
        model = deepcopy(original_model)
        output_base = model(data)[0]

        corda_config = CordaConfig(
            cache_file=tmp_path / "corda_cache.pt",
            covariance_file=tmp_path / "covariance_cache.pt",
            corda_method=corda_method,
        )
        config = LoraConfig(
            rank_pattern={"linear": 8, "embed": 16, "conv2d": 32},
            init_lora_weights="corda",
            target_modules=["linear"],
            corda_config=corda_config,
        )
        preprocess_corda(
            model,
            config,
            run_model=lambda: model(data),
        )
        peft_model = get_peft_model(model, config)

        # check if adapter performs an identity transformantion
        assert torch.allclose(output_base, peft_model(data)[0], atol=1e-06)

        # modify the weights, or else the adapter performs an identity transformation
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        output_corda = peft_model(data)[0]

        # sanity check
        tol = 1e-06
        assert not torch.allclose(output_base, output_corda, atol=tol, rtol=tol)

        # if load SVD result from cache, the output should be the same
        model = deepcopy(original_model)
        config = LoraConfig(
            rank_pattern={"linear": 8, "embed": 16, "conv2d": 32},
            init_lora_weights="corda",
            target_modules=["linear"],
            corda_config=CordaConfig(cache_file=tmp_path / "corda_cache.pt", corda_method=corda_method),
        )
        preprocess_corda(model, config)
        peft_model = get_peft_model(model, config)
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        assert torch.allclose(output_corda, peft_model(data)[0], atol=1e-06)

        # if load covariance from cache, the output should be the same
        model = deepcopy(original_model)
        config = LoraConfig(
            rank_pattern={"linear": 8, "embed": 16, "conv2d": 32},
            init_lora_weights="corda",
            target_modules=["linear"],
            corda_config=CordaConfig(covariance_file=tmp_path / "covariance_cache.pt", corda_method=corda_method),
        )
        preprocess_corda(model, config)
        peft_model = get_peft_model(model, config)
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        assert torch.allclose(output_corda, peft_model(data)[0], atol=1e-06)

    @pytest.mark.parametrize("corda_method", ("ipm", "kpm"))
    def test_lora_corda_conversion_same_output_after_loading(self, data, tmp_path, corda_method):
        model = self.get_model()
        output_base = model(data)[0]

        corda_config = CordaConfig(corda_method=corda_method)
        config = LoraConfig(init_lora_weights="corda", target_modules=["linear"], r=8, corda_config=corda_config)
        preprocess_corda(model, config, run_model=lambda: model(data), hooked_model=model)
        peft_model = get_peft_model(deepcopy(model), config)
        # save the initial model
        peft_model.peft_config["default"].init_lora_weights = True
        peft_model.save_pretrained(tmp_path / "init-model")
        peft_model.peft_config["default"].init_lora_weights = "corda"

        # modify the weights, or else the adapter performs an identity transformation
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        output_corda = peft_model(data)[0]

        # sanity check
        tol = MUTATED_BASE_TOL
        assert not torch.allclose(output_base, output_corda, atol=tol, rtol=tol)

        # save the model normally
        peft_model.save_pretrained(tmp_path / "corda-model")
        model_loaded = PeftModel.from_pretrained(deepcopy(model), tmp_path / "corda-model")
        output_loaded = model_loaded(data)[0]

        assert torch.allclose(output_corda, output_loaded, atol=tol, rtol=tol)
        # sanity check: ranks should still be 8 as initially
        assert model_loaded.peft_config["default"].r == 8
        assert model_loaded.base_model.model.linear.lora_A["default"].weight.shape[0] == 8
        # sanity check: the base model weights were indeed changed
        assert not torch.allclose(
            model.linear.weight, model_loaded.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

        # save the model with conversion
        peft_config_keys_before = list(peft_model.peft_config.keys())
        peft_config_dict_before = peft_model.peft_config["default"].to_dict()
        peft_model.save_pretrained(
            tmp_path / "corda-model-converted", path_initial_model_for_weight_conversion=tmp_path / "init-model"
        )
        peft_config_keys_after = list(peft_model.peft_config.keys())
        peft_config_dict_after = peft_model.peft_config["default"].to_dict()
        assert peft_config_keys_before == peft_config_keys_after
        assert peft_config_dict_before == peft_config_dict_after

        model_converted = PeftModel.from_pretrained(deepcopy(model), tmp_path / "corda-model-converted")
        output_converted = model_converted(data)[0]

        assert torch.allclose(output_corda, output_converted, atol=tol, rtol=tol)
        # rank should be double of what it was initially
        assert model_converted.peft_config["default"].r == 16
        assert model_converted.base_model.model.linear.lora_A["default"].weight.shape[0] == 16
        # base model weights should be the same as the initial model
        assert torch.allclose(
            model.linear.weight, model_converted.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

    @pytest.mark.parametrize("corda_method", ("ipm", "kpm"))
    def test_lora_corda_conversion_same_output_after_loading_with_rank_pattern(self, data, tmp_path, corda_method):
        # same as above, but using rank_pattern
        model = self.get_model()
        output_base = model(data)[0]

        # use rank_pattern here; note that since there is only a single linear layer, r is completely overridden
        corda_config = CordaConfig(corda_method=corda_method)
        config = LoraConfig(
            init_lora_weights="corda",
            target_modules=["linear"],
            r=8,
            rank_pattern={"linear": 32},
            corda_config=corda_config,
        )
        preprocess_corda(model, config, run_model=lambda: model(data), hooked_model=model)
        peft_model = get_peft_model(deepcopy(model), config)
        # save the initial model
        peft_model.peft_config["default"].init_lora_weights = True
        peft_model.save_pretrained(tmp_path / "init-model")
        peft_model.peft_config["default"].init_lora_weights = "corda"

        # modify the weights, or else the adapter performs an identity transformation
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        output_corda = peft_model(data)[0]

        # sanity check
        tol = MUTATED_BASE_TOL
        assert not torch.allclose(output_base, output_corda, atol=tol, rtol=tol)

        # save the model normally
        peft_model.save_pretrained(tmp_path / "corda-model")
        model_loaded = PeftModel.from_pretrained(deepcopy(model), tmp_path / "corda-model")
        output_loaded = model_loaded(data)[0]

        assert torch.allclose(output_corda, output_loaded, atol=tol, rtol=tol)
        # sanity check: ranks should still be 8 as initially
        assert model_loaded.peft_config["default"].r == 8
        assert model_loaded.base_model.model.linear.lora_A["default"].weight.shape[0] == 32
        # sanity check: the base model weights were indeed changed
        assert not torch.allclose(
            model.linear.weight, model_loaded.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

        # save the model with conversion
        peft_model.save_pretrained(
            tmp_path / "corda-model-converted", path_initial_model_for_weight_conversion=tmp_path / "init-model"
        )
        model_converted = PeftModel.from_pretrained(deepcopy(model), tmp_path / "corda-model-converted")
        output_converted = model_converted(data)[0]

        assert torch.allclose(output_corda, output_converted, atol=tol, rtol=tol)
        # rank should be double of what it was initially
        assert model_converted.peft_config["default"].r == 16
        assert model_converted.base_model.model.linear.lora_A["default"].weight.shape[0] == 64
        # base model weights should be the same as the initial model
        assert torch.allclose(
            model.linear.weight, model_converted.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

    @pytest.mark.parametrize("corda_method", ("ipm", "kpm"))
    def test_lora_corda_conversion_same_output_after_loading_with_alpha_pattern(self, data, tmp_path, corda_method):
        # same as above, but using alpha_pattern
        model = self.get_model()
        output_base = model(data)[0]

        # use alpha_pattern here; note that since there is only a single linear layer, lora_alpha is completely
        # overridden
        corda_config = CordaConfig(corda_method=corda_method)
        config = LoraConfig(
            init_lora_weights="corda",
            target_modules=["linear"],
            alpha_pattern={"linear": 5},
            corda_config=corda_config,
        )
        preprocess_corda(model, config, run_model=lambda: model(data), hooked_model=model)
        peft_model = get_peft_model(deepcopy(model), config)
        # save the initial model
        peft_model.peft_config["default"].init_lora_weights = True
        peft_model.save_pretrained(tmp_path / "init-model")
        peft_model.peft_config["default"].init_lora_weights = "corda"

        # modify the weights, or else the adapter performs an identity transformation
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        output_corda = peft_model(data)[0]

        # sanity check
        tol = MUTATED_BASE_TOL
        assert not torch.allclose(output_base, output_corda, atol=tol, rtol=tol)

        # save the model normally
        peft_model.save_pretrained(tmp_path / "corda-model")
        model_loaded = PeftModel.from_pretrained(deepcopy(model), tmp_path / "corda-model")
        output_loaded = model_loaded(data)[0]

        assert torch.allclose(output_corda, output_loaded, atol=tol, rtol=tol)
        # sanity check: ranks should still be 8 as initially
        assert model_loaded.peft_config["default"].r == 8
        assert model_loaded.base_model.model.linear.lora_A["default"].weight.shape[0] == 8
        assert model_loaded.base_model.model.linear.scaling["default"] == 5 / 8
        # sanity check: the base model weights were indeed changed
        assert not torch.allclose(
            model.linear.weight, model_loaded.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

        # save the model with conversion
        peft_model.save_pretrained(
            tmp_path / "corda-model-converted", path_initial_model_for_weight_conversion=tmp_path / "init-model"
        )
        model_converted = PeftModel.from_pretrained(deepcopy(model), tmp_path / "corda-model-converted")
        output_converted = model_converted(data)[0]

        assert torch.allclose(output_corda, output_converted, atol=tol, rtol=tol)
        # rank should be double of what it was initially
        assert model_converted.peft_config["default"].r == 16
        assert model_converted.base_model.model.linear.lora_A["default"].weight.shape[0] == 16
        assert model_converted.base_model.model.linear.scaling["default"] == 10 / 16
        # base model weights should be the same as the initial model
        assert torch.allclose(
            model.linear.weight, model_converted.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

    @pytest.mark.parametrize("corda_method", ("ipm", "kpm"))
    def test_lora_corda_conversion_same_output_after_loading_with_rslora(self, data, tmp_path, corda_method):
        model = self.get_model()
        output_base = model(data)[0]

        corda_config = CordaConfig(corda_method=corda_method)
        config = LoraConfig(
            init_lora_weights="corda", target_modules=["linear"], r=8, use_rslora=True, corda_config=corda_config
        )
        preprocess_corda(model, config, run_model=lambda: model(data), hooked_model=model)
        peft_model = get_peft_model(deepcopy(model), config)
        # save the initial model
        peft_model.peft_config["default"].init_lora_weights = True
        peft_model.save_pretrained(tmp_path / "init-model")
        peft_model.peft_config["default"].init_lora_weights = "corda"

        # modify the weights, or else the adapter performs an identity transformation
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        output_corda = peft_model(data)[0]

        # sanity check
        tol = MUTATED_BASE_TOL
        assert not torch.allclose(output_base, output_corda, atol=tol, rtol=tol)

        # save the model normally
        peft_model.save_pretrained(tmp_path / "corda-model")
        model_loaded = PeftModel.from_pretrained(deepcopy(model), tmp_path / "corda-model")
        output_loaded = model_loaded(data)[0]

        assert torch.allclose(output_corda, output_loaded, atol=tol, rtol=tol)
        # sanity check: ranks should still be 8 as initially
        assert model_loaded.peft_config["default"].r == 8
        assert model_loaded.base_model.model.linear.lora_A["default"].weight.shape[0] == 8
        assert model_loaded.base_model.model.linear.scaling["default"] == 8 / (8**0.5)
        # sanity check: the base model weights were indeed changed
        assert not torch.allclose(
            model.linear.weight, model_loaded.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

        # save the model with conversion
        peft_model.save_pretrained(
            tmp_path / "corda-model-converted", path_initial_model_for_weight_conversion=tmp_path / "init-model"
        )
        model_converted = PeftModel.from_pretrained(deepcopy(model), tmp_path / "corda-model-converted")
        output_converted = model_converted(data)[0]

        assert torch.allclose(output_corda, output_converted, atol=tol, rtol=tol)
        # rank should be double of what it was initially
        assert model_converted.peft_config["default"].r == 16
        assert model_converted.base_model.model.linear.lora_A["default"].weight.shape[0] == 16
        # same scale as before with a little bit of floating point imprecision
        assert model_converted.base_model.model.linear.scaling["default"] == pytest.approx(8 / (8**0.5))
        # base model weights should be the same as the initial model
        assert torch.allclose(
            model.linear.weight, model_converted.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

    @pytest.mark.parametrize("corda_method", ("ipm", "kpm"))
    def test_lora_corda_rank_pattern_and_rslora_raises(self, data, tmp_path, corda_method):
        # it's not possible to determine the correct scale when using rslora with rank or alpha pattern, because the
        # scale is not stored in the state_dict
        model = self.get_model()
        corda_config = CordaConfig(corda_method=corda_method)
        config = LoraConfig(
            init_lora_weights="corda",
            target_modules=["linear"],
            r=8,
            rank_pattern={"linear": 2},
            use_rslora=True,
            corda_config=corda_config,
        )
        preprocess_corda(model, config, run_model=lambda: model(data), hooked_model=model)
        peft_model = get_peft_model(model, config)
        peft_model.save_pretrained(tmp_path / "init-model")

        msg = re.escape("Passing `path_initial_model_for_weight_conversion` to `save_pretrained`")
        with pytest.raises(ValueError, match=msg):
            peft_model.save_pretrained(
                tmp_path / "corda-model", path_initial_model_for_weight_conversion=tmp_path / "init-model"
            )

    @pytest.mark.parametrize("corda_method", ("ipm", "kpm"))
    def test_lora_corda_alpha_pattern_and_rslora_raises(self, data, tmp_path, corda_method):
        # it's not possible to determine the correct scale when using rslora with rank or alpha pattern, because the
        # scale is not stored in the state_dict
        model = self.get_model()
        corda_config = CordaConfig(corda_method=corda_method)
        config = LoraConfig(
            init_lora_weights="corda",
            target_modules=["linear"],
            r=8,
            alpha_pattern={"linear": 2},
            use_rslora=True,
            corda_config=corda_config,
        )
        preprocess_corda(model, config, run_model=lambda: model(data), hooked_model=model)
        peft_model = get_peft_model(model, config)
        peft_model.save_pretrained(tmp_path / "init-model")

        msg = re.escape("Passing `path_initial_model_for_weight_conversion` to `save_pretrained`")
        with pytest.raises(ValueError, match=msg):
            peft_model.save_pretrained(
                tmp_path / "corda-model", path_initial_model_for_weight_conversion=tmp_path / "init-model"
            )

    @pytest.mark.parametrize("corda_method", ("ipm", "kpm"))
    def test_lora_corda_conv1d_gpt2(self, tmp_path, corda_method):
        """Test that CoRDA works with Conv1D layers (GPT-2)."""
        model = AutoModelForCausalLM.from_pretrained("peft-internal-testing/tiny-random-gpt2").to(self.torch_device)

        # Create random input
        input_ids = torch.randint(0, model.config.vocab_size, (1, 10), device=self.torch_device)

        # Get baseline output
        with torch.no_grad():
            output_base = model(input_ids).logits

        corda_config = CordaConfig(
            cache_file=tmp_path / "corda_cache.pt",
            corda_method=corda_method,
        )
        config = LoraConfig(
            init_lora_weights="corda",
            target_modules=["c_fc"],  # Conv1D layer in GPT-2
            fan_in_fan_out=True,  # Required for Conv1D
            corda_config=corda_config,
        )

        # Preprocess with CoRDA - this is the critical step that used to fail with Conv1D layers
        # See issue: https://github.com/huggingface/peft/issues/2991
        preprocess_corda(
            model,
            config,
            run_model=lambda: model(input_ids),
        )

        # Create PEFT model
        peft_model = get_peft_model(model, config)

        # Sanity check: verify adapter performs identity transformation initially
        # The important test is the preprocessing step above - this just confirms correctness
        with torch.no_grad():
            output_peft = peft_model(input_ids).logits
        assert torch.allclose(output_base, output_peft, atol=1e-5)


class TestAstraInitialization:
    """Test class to check the initialization of Astra adapters."""

    torch_device = infer_device()

    def get_model(self):
        class MyModule(nn.Module):
            def __init__(self):
                super().__init__()
                # choose a large weight so that averages are close to expected values
                self.linear = nn.Linear(1000, 1000)

            def forward(self, x):
                return self.linear(x)

        return MyModule().eval().to(self.torch_device)

    def get_small_model(self):
        class SmallModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(64, 16)

            def forward(self, x):
                return self.linear(x)

        return SmallModule().eval().to(self.torch_device)

    @pytest.fixture
    def data(self):
        torch.manual_seed(233)
        return torch.rand(1000, 1000).to(self.torch_device)

    def test_lora_astra_requires_rank_at_most_out_features(self, tmp_path):
        model = self.get_small_model()
        data = torch.rand(4, 64).to(self.torch_device)

        config = LoraConfig(init_lora_weights="astra", target_modules=["linear"], r=32)
        with pytest.raises(ValueError, match="Astra requires `r` <= out_features"):
            preprocess_astra(model, config, run_model=lambda: model(data))

        # when the cache is reused, preprocessing does not crop, so the rank is checked when the adapter is created
        cache_file = tmp_path / "astra_cache.pt"
        config = LoraConfig(
            init_lora_weights="astra",
            target_modules=["linear"],
            r=8,
            astra_config=AstraConfig(cache_file=cache_file),
        )
        preprocess_astra(model, config, run_model=lambda: model(data))

        config = LoraConfig(
            init_lora_weights="astra",
            target_modules=["linear"],
            r=32,
            astra_config=AstraConfig(cache_file=cache_file),
        )
        preprocess_astra(model, config)
        with pytest.raises(ValueError, match="Astra requires `r` <= out_features"):
            get_peft_model(model, config)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_lora_astra_linear_init_low_precision_base(self, data, dtype):
        # The residual weight is rounded to the base dtype after the fp32 projection has been subtracted, so the
        # identity property only holds up to that rounding.
        model = self.get_model().to(dtype)
        data = data.to(dtype)
        output_base = model(data)

        config = LoraConfig(init_lora_weights="astra", target_modules=["linear"], r=8)
        preprocess_astra(model, config, run_model=lambda: model(data), hooked_model=model)
        peft_model = get_peft_model(model, config)

        assert torch.allclose(output_base, peft_model(data), atol=1e-2)

    def test_lora_astra_file_paths_without_directory(self, data, tmp_path, monkeypatch):
        # a bare filename has no directory component, so no directory needs to be created
        monkeypatch.chdir(tmp_path)
        model = self.get_model()
        config = LoraConfig(
            init_lora_weights="astra",
            target_modules=["linear"],
            astra_config=AstraConfig(cache_file="astra_cache.pt", covariance_file="covariance_cache.pt"),
        )
        preprocess_astra(model, config, run_model=lambda: model(data), hooked_model=model)

        assert (tmp_path / "astra_cache.pt").exists()
        assert (tmp_path / "covariance_cache.pt").exists()

    def test_lora_astra_requires_target_modules(self):
        model = self.get_model()
        config = LoraConfig(
            init_lora_weights="astra",
            astra_config=AstraConfig(),
        )

        with pytest.raises(ValueError, match="`target_modules` must be set explicitly"):
            preprocess_astra(model, config)

    def test_lora_astra_does_not_support_target_parameters(self):
        with pytest.raises(ValueError, match="`target_parameters` is not supported with Astra"):
            LoraConfig(
                init_lora_weights="astra",
                target_modules=["linear"],
                target_parameters=["linear.weight"],
            )

    def test_lora_astra_requires_astra_config(self):
        model = self.get_model()
        config = LoraConfig(
            target_modules=["linear"],
        )

        with pytest.raises(ValueError, match="`lora_config.astra_config` must be set to use Astra"):
            preprocess_astra(model, config)

    def test_lora_astra_no_redundant_fields(self, data):
        original_model = self.get_model()
        model = deepcopy(original_model)

        astra_config = AstraConfig()
        config = LoraConfig(
            init_lora_weights="astra",
            target_modules=["linear"],
            astra_config=astra_config,
        )
        preprocess_astra(
            model,
            config,
            run_model=lambda: model(data),
            hooked_model=model,
        )
        peft_model = get_peft_model(model, config)

        # check if the redundant fields are removed
        assert not hasattr(peft_model.base_model.linear, "sample_count")
        assert not hasattr(peft_model.base_model.linear, "covariance_matrix")
        assert not hasattr(peft_model.base_model.linear, "rank")
        assert not hasattr(peft_model.base_model.linear, "eigens")

    def test_lora_astra_sample_count(self, data):
        model = self.get_model()

        astra_config = AstraConfig(
            prune_temporary_fields=False,
        )
        config = LoraConfig(
            init_lora_weights="astra",
            target_modules=["linear"],
            astra_config=astra_config,
        )

        def run_model():
            model(data)
            model(data)

        preprocess_astra(
            model,
            config,
            run_model=run_model,
            hooked_model=model,
        )

        # Temporary fields are kept when pruning is disabled.
        layer = model.linear
        assert hasattr(layer, "covariance_matrix")
        assert hasattr(layer, "sample_count")

        # The covariance hook increments `sample_count` once per forward pass, and `run_model` performs two.
        assert layer.sample_count == 2

    def test_lora_astra_hook_unregister(self, data):
        original_model = self.get_model()
        model = deepcopy(original_model)
        hook_call_count = 0

        def hook(*args):
            nonlocal hook_call_count
            hook_call_count += 1

        model.linear.register_forward_hook(hook)

        astra_config = AstraConfig(
            prune_temporary_fields=False,
        )
        config = LoraConfig(
            init_lora_weights="astra",
            target_modules=["linear"],
            astra_config=astra_config,
        )
        preprocess_astra(
            model,
            config,
            run_model=lambda: model(data),
            hooked_model=model,
        )

        # after preprocessing, external and internal hook should be run once
        assert hook_call_count == 1
        assert model.linear.sample_count == 1

        # run preprocessed model once
        model(data)

        # the external hook should be kept, but the internal hook should be gone
        assert hook_call_count == 2
        assert model.linear.sample_count == 1

    def test_lora_astra_linear_init_default(self, data, tmp_path):
        original_model = self.get_model()
        model = deepcopy(original_model)
        output_base = model(data)

        astra_config = AstraConfig(
            cache_file=tmp_path / "astra_cache.pt",
            covariance_file=tmp_path / "covariance_cache.pt",
        )
        config = LoraConfig(
            init_lora_weights="astra",
            target_modules=["linear"],
            astra_config=astra_config,
        )
        preprocess_astra(
            model,
            config,
            run_model=lambda: model(data),
            hooked_model=model,
        )
        peft_model = get_peft_model(model, config)

        # check if adapter performs an identity transformation; the tolerance accounts for the float32 rounding
        # error of subtracting and re-adding the projected weight
        assert torch.allclose(output_base, peft_model(data), atol=1e-05)

        # modify the weights, or else the adapter performs an identity transformation
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        output_astra = peft_model(data)

        # sanity check
        tol = 1e-06
        assert not torch.allclose(output_base, output_astra, atol=tol, rtol=tol)

        # if load eigendecomposition result from cache, the output should be the same
        model = deepcopy(original_model)
        config = LoraConfig(
            init_lora_weights="astra",
            target_modules=["linear"],
            astra_config=AstraConfig(cache_file=tmp_path / "astra_cache.pt"),
        )
        preprocess_astra(model, config)
        peft_model = get_peft_model(model, config)
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        assert torch.allclose(output_astra, peft_model(data), atol=1e-06)

    def test_lora_astra_conversion_same_output_after_loading(self, data, tmp_path):
        model = self.get_model()
        output_base = model(data)

        astra_config = AstraConfig()
        config = LoraConfig(init_lora_weights="astra", target_modules=["linear"], r=8, astra_config=astra_config)
        preprocess_astra(model, config, run_model=lambda: model(data), hooked_model=model)
        peft_model = get_peft_model(deepcopy(model), config)
        # save the initial model
        peft_model.peft_config["default"].init_lora_weights = True
        peft_model.save_pretrained(tmp_path / "init-model")
        peft_model.peft_config["default"].init_lora_weights = "astra"

        # modify the weights, or else the adapter performs an identity transformation
        peft_model.base_model.linear.lora_B["default"].weight.data *= 2.0
        output_astra = peft_model(data)

        # sanity check
        tol = 1e-06
        assert not torch.allclose(output_base, output_astra, atol=tol, rtol=tol)

        # save the model normally
        peft_model.save_pretrained(tmp_path / "astra-model")
        model_loaded = PeftModel.from_pretrained(deepcopy(model), tmp_path / "astra-model")
        output_loaded = model_loaded(data)

        assert torch.allclose(output_astra, output_loaded, atol=tol, rtol=tol)
        # sanity check: ranks should still be 8 as initially
        assert model_loaded.peft_config["default"].r == 8
        assert model_loaded.base_model.model.linear.lora_A["default"].weight.shape[0] == 8
        # sanity check: the base model weights were indeed changed
        assert not torch.allclose(
            model.linear.weight, model_loaded.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )

        # save the model with conversion
        peft_config_keys_before = list(peft_model.peft_config.keys())
        peft_config_dict_before = peft_model.peft_config["default"].to_dict()
        peft_model.save_pretrained(
            tmp_path / "astra-model-converted", path_initial_model_for_weight_conversion=tmp_path / "init-model"
        )
        peft_config_keys_after = list(peft_model.peft_config.keys())
        peft_config_dict_after = peft_model.peft_config["default"].to_dict()
        assert peft_config_keys_before == peft_config_keys_after
        assert peft_config_dict_before == peft_config_dict_after

        model_converted = PeftModel.from_pretrained(deepcopy(model), tmp_path / "astra-model-converted")
        output_converted = model_converted(data)

        # tolerance accounts for the float32 rounding error of subtracting and re-adding the projected weight
        assert torch.allclose(output_astra, output_converted, atol=1e-05, rtol=tol)
        # rank should be double of what it was initially
        assert model_converted.peft_config["default"].r == 16
        assert model_converted.base_model.model.linear.lora_A["default"].weight.shape[0] == 16
        # base model weights should be the same as the initial model
        assert torch.allclose(
            model.linear.weight, model_converted.base_model.model.linear.base_layer.weight, atol=tol, rtol=tol
        )


class TestEvaInitialization:
    """Tests for the EVA (Explained Variance Adaptation) initialization method.

    Only tests the config validation, as running EVA can be slow (see test_gpu_examples::TestEvaInitializationGPU for
    more thorough tests)

    """

    def test_eva_config_rho(self):
        """
        Tests that EvaConfig.__init__ raises a ValueError when rho is negative.
        """
        with pytest.raises(ValueError, match="`rho` must be >= 1.0"):
            EvaConfig(rho=-1)

    def test_eva_config_tau(self):
        """
        Tests that EvaConfig.__init__ raises a ValueError when tau is not between 0.0 and 1.0.
        """
        with pytest.raises(ValueError, match="`tau` must be between 0.0 and 1.0."):
            EvaConfig(tau=-0.1)
        with pytest.raises(ValueError, match="`tau` must be between 0.0 and 1.0."):
            EvaConfig(tau=1.1)

    def test_lora_config_raises_warning_with_eva_init_but_not_eva_config(self):
        """
        Tests that LoraConfig.__init__ raises a warning when init_lora_weights='eva' but eva_config is not set.
        """
        with pytest.warns(
            UserWarning,
            match="`init_lora_weights` is 'eva' but `eva_config` is not specified. Using default EVA config.",
        ):
            LoraConfig(init_lora_weights="eva")

    def test_lora_config_raises_warning_with_eva_config_but_not_eva_init(self):
        """
        Tests that LoraConfig.__init__ raises a warning when init_lora_weights is not 'eva' but eva_config is set.
        """
        with pytest.warns(
            UserWarning, match="`eva_config` specified but will be ignored when `init_lora_weights` is not 'eva'."
        ):
            LoraConfig(init_lora_weights=True, eva_config=EvaConfig())


class TestLilyInitialization:
    """Tests for Lily adapter initialization and parameter sharing.

    The model uses a two-level structure: self.blocks is a ModuleList of simple Block wrappers, each containing two
    Linears named "lin0" and "lin1". This way all target Linear layers of the same name share the same suffix, which is
    required for _post_injection_hook to group them and apply A/B sharing correctly. Sharing should only happen within
    layers of the same name (e.g. lin0 with lin0, lin1 with lin1), never across different layer names.
    """

    torch_device = infer_device()

    def get_model(self, num_layers=6):
        """MLP with `num_layers` Block modules, each containing two Linear layers
        named 'lin0' and 'lin1'."""

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin0 = nn.Linear(32, 32, bias=False)
                self.lin1 = nn.Linear(32, 32, bias=False)

            def forward(self, x):
                return self.lin1(self.lin0(x))

        class MLP(nn.Module):
            def __init__(self, num_layers):
                super().__init__()
                self.blocks = nn.ModuleList([Block() for _ in range(num_layers)])

            def forward(self, x):
                for block in self.blocks:
                    x = block(x)
                return x

        return MLP(num_layers).to(self.torch_device).eval()

    def _get_lily_layers(self, model, adapter_name="default"):
        """Return all LilyLayer modules in traversal order."""
        from peft.tuners.lily.layer import LilyLayer

        return [m for _, m in model.named_modules() if isinstance(m, LilyLayer) and adapter_name in m.lily_A]

    def _get_lily_layers_by_suffix(self, model, suffix, adapter_name="default"):
        """Return all LilyLayer modules whose key ends with `suffix`, in traversal order."""
        from peft.tuners.lily.layer import LilyLayer

        return [
            m
            for key, m in model.named_modules()
            if isinstance(m, LilyLayer) and adapter_name in m.lily_A and key.endswith(suffix)
        ]

    @pytest.mark.parametrize("suffix", ["lin0", "lin1"])
    def test_stride_A_1_no_A_sharing(self, suffix):
        """With stride_A=1, every layer should have a distinct A adapter."""
        num_layers = 4
        model = self.get_model(num_layers=num_layers)
        config = LilyConfig(
            target_modules=["lin0", "lin1"],
            r=8,
            stride_A=1,
            num_B=2,
        )
        model = get_peft_model(model, config)

        layers = self._get_lily_layers_by_suffix(model, suffix)
        assert len(layers) == num_layers

        A_ptrs = [layer.lily_A["default"].weight.data_ptr() for layer in layers]
        assert len(set(A_ptrs)) == num_layers, f"With stride_A=1, all A adapters for {suffix} should be distinct"

    @pytest.mark.parametrize("suffix", ["lin0", "lin1"])
    def test_stride_A_equals_num_layers_all_share_one_A(self, suffix):
        """With stride_A >= num_layers, all layers should share the same single A adapter."""
        num_layers = 4
        model = self.get_model(num_layers=num_layers)
        config = LilyConfig(
            target_modules=["lin0", "lin1"],
            r=8,
            stride_A=num_layers,
            num_B=2,
        )
        model = get_peft_model(model, config)

        layers = self._get_lily_layers_by_suffix(model, suffix)
        assert len(layers) == num_layers

        A_ptrs = [layer.lily_A["default"].weight.data_ptr() for layer in layers]
        assert len(set(A_ptrs)) == 1, f"With stride_A=num_layers, all {suffix} layers should share the same A"

    @pytest.mark.parametrize("suffix", ["lin0", "lin1"])
    def test_stride_A_partial_sharing(self, suffix):
        """With stride_A=2 and 6 layers, there should be 3 distinct A adapters per layer name."""
        num_layers = 6
        stride_A = 2
        model = self.get_model(num_layers=num_layers)
        config = LilyConfig(
            target_modules=["lin0", "lin1"],
            r=8,
            stride_A=stride_A,
            num_B=2,
        )
        model = get_peft_model(model, config)

        layers = self._get_lily_layers_by_suffix(model, suffix)
        assert len(layers) == num_layers

        A_ptrs = [layer.lily_A["default"].weight.data_ptr() for layer in layers]
        num_distinct_A = len(set(A_ptrs))
        expected = num_layers // stride_A
        assert num_distinct_A == expected, (
            f"Expected {expected} distinct A adapters for {suffix} with stride_A={stride_A}, got {num_distinct_A}"
        )

        for block_start in range(0, num_layers, stride_A):
            block = layers[block_start : block_start + stride_A]
            block_A_ptrs = {layer.lily_A["default"].weight.data_ptr() for layer in block}
            assert len(block_A_ptrs) == 1, f"Layers in {suffix} block starting at {block_start} should share one A"

    @pytest.mark.parametrize("suffix", ["lin0", "lin1"])
    def test_stride_A_greater_than_num_layers(self, suffix):
        """With stride_A > num_layers, all layers should still share one A."""
        num_layers = 3
        model = self.get_model(num_layers=num_layers)
        config = LilyConfig(
            target_modules=["lin0", "lin1"],
            r=8,
            stride_A=100,
            num_B=2,
        )
        model = get_peft_model(model, config)

        layers = self._get_lily_layers_by_suffix(model, suffix)
        assert len(layers) == num_layers

        A_ptrs = [layer.lily_A["default"].weight.data_ptr() for layer in layers]
        assert len(set(A_ptrs)) == 1, f"stride_A > num_layers should still result in a single shared A for {suffix}"

    @pytest.mark.parametrize("stride_A", [1, 2, 3, 6])
    @pytest.mark.parametrize("suffix", ["lin0", "lin1"])
    def test_B_always_shared_across_all_layers(self, suffix, stride_A):
        """All layers should always share the same B adapter object, regardless of stride_A."""
        num_layers = 6
        model = self.get_model(num_layers=num_layers)
        config = LilyConfig(
            target_modules=["lin0", "lin1"],
            r=8,
            stride_A=stride_A,
            num_B=2,
        )
        model = get_peft_model(model, config)

        layers = self._get_lily_layers_by_suffix(model, suffix)
        assert len(layers) == num_layers

        B_ptrs = [layer.lily_B["default"].weight.data_ptr() for layer in layers]
        assert len(set(B_ptrs)) == 1, (
            f"All {suffix} layers should share one B adapter (stride_A={stride_A}), got {len(set(B_ptrs))} distinct"
        )

    @pytest.mark.parametrize("suffix", ["lin0", "lin1"])
    def test_stride_A_non_divisible_num_layers(self, suffix):
        """With stride_A=4 and 6 layers, there should be ceil(6/4)=2 distinct A adapters per layer name."""
        num_layers = 6
        stride_A = 4
        model = self.get_model(num_layers=num_layers)
        config = LilyConfig(
            target_modules=["lin0", "lin1"],
            r=8,
            stride_A=stride_A,
            num_B=2,
        )
        model = get_peft_model(model, config)

        layers = self._get_lily_layers_by_suffix(model, suffix)
        assert len(layers) == num_layers

        A_ptrs = [layer.lily_A["default"].weight.data_ptr() for layer in layers]
        expected = math.ceil(num_layers / stride_A)
        assert len(set(A_ptrs)) == expected, (
            f"Expected {expected} distinct A adapters for {suffix} with stride_A={stride_A}, num_layers={num_layers}"
        )

        first_block_A_ptrs = {layers[i].lily_A["default"].weight.data_ptr() for i in range(4)}
        second_block_A_ptrs = {layers[i].lily_A["default"].weight.data_ptr() for i in range(4, 6)}
        assert len(first_block_A_ptrs) == 1
        assert len(second_block_A_ptrs) == 1
        assert first_block_A_ptrs != second_block_A_ptrs

    def test_no_sharing_across_different_layer_names(self):
        """A and B adapters should never be shared between lin0 and lin1 layers."""
        num_layers = 6
        stride_A = 2
        model = self.get_model(num_layers=num_layers)
        config = LilyConfig(
            target_modules=["lin0", "lin1"],
            r=8,
            stride_A=stride_A,
            num_B=2,
        )
        model = get_peft_model(model, config)

        lin0_layers = self._get_lily_layers_by_suffix(model, "lin0")
        lin1_layers = self._get_lily_layers_by_suffix(model, "lin1")
        assert len(lin0_layers) == num_layers
        assert len(lin1_layers) == num_layers

        lin0_A_ptrs = {layer.lily_A["default"].weight.data_ptr() for layer in lin0_layers}
        lin1_A_ptrs = {layer.lily_A["default"].weight.data_ptr() for layer in lin1_layers}
        assert lin0_A_ptrs.isdisjoint(lin1_A_ptrs), "A adapters should not be shared between lin0 and lin1 layers"

        lin0_B_ptrs = {layer.lily_B["default"].weight.data_ptr() for layer in lin0_layers}
        lin1_B_ptrs = {layer.lily_B["default"].weight.data_ptr() for layer in lin1_layers}
        assert lin0_B_ptrs.isdisjoint(lin1_B_ptrs), "B adapters should not be shared between lin0 and lin1 layers"


def test_prepare_model_for_compiled_hotswap_preserves_conv2d_attributes():
    # Regression test for https://github.com/huggingface/peft/issues/3697: rank padding reconstructs Conv2d LoRA
    # modules, which must retain the spatial attributes copied from the base layer.
    class ConvModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, 2, kernel_size=3, padding=2, dilation=2, padding_mode="reflect")

        def forward(self, X):
            return self.conv(X)

    torch.manual_seed(0)
    inputs = torch.randn(2, 1, 8, 8)
    model = get_peft_model(
        ConvModel(),
        LoraConfig(target_modules=["conv"], r=2, init_lora_weights=False),
    )
    layer = model.base_model.model.conv
    output_before = model(inputs)

    prepare_model_for_compiled_hotswap(model, target_rank=4)
    output_after = model(inputs)

    assert layer.lora_A["default"].dilation == layer.base_layer.dilation
    assert layer.lora_A["default"].padding_mode == layer.base_layer.padding_mode
    assert torch.allclose(output_before, output_after, atol=1e-6, rtol=1e-5)


class TestInactiveAdapterHotSwapping:
    @pytest.mark.parametrize(
        "config_key, value, compatible",
        [
            ("lora_dropout", 0.5, False),
            ("lora_dropout", 0.5, True),
            ("use_dora", True, False),
            ("use_rslora", True, False),
            ("use_rslora", True, True),
        ],
    )
    def test_hotswap_checks_target_config_of_correct_adapter(self, config_key, value, compatible, tmp_path):
        # Regression for #3821: validate the requested adapter, not the active default adapter.
        # Hotswap-load an inactive adapter. Compatible configs should swap successfully without changing the active
        # adapter; incompatible configs should raise without changing any model parameters.
        base_model = nn.Sequential(nn.Linear(10, 5))
        current_config = LoraConfig(target_modules=["0"], r=2, init_lora_weights=False, **{config_key: value})
        # Hotswap incompatibility is achieved by ignoring the additional config_key/value pair.
        incoming_config = deepcopy(current_config) if compatible else LoraConfig(target_modules=["0"], r=2)

        model = get_peft_model(deepcopy(base_model), LoraConfig(target_modules=["0"], r=2)).eval()
        model.add_adapter("other", current_config)
        model.eval()

        incoming_path = tmp_path
        incoming = get_peft_model(deepcopy(base_model), incoming_config).eval()
        incoming.save_pretrained(incoming_path)

        inputs = torch.randn(3, 10)
        with torch.inference_mode():
            active_output = model(inputs)
            incoming_output = incoming(inputs)

        if compatible:
            # Replacing inactive adapter "other" must preserve the active "default" output. After activating
            # "other", its output must match "incoming" rather than the adapter weights it replaced.
            hotswap_adapter(model, incoming_path, adapter_name="other", torch_device="cpu")
            assert model.active_adapters == ["default"]
            with torch.inference_mode():
                torch.testing.assert_close(model(inputs), active_output)
                model.set_adapter("other")
                torch.testing.assert_close(model(inputs), incoming_output)
        else:
            before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
            with pytest.raises(ValueError, match=f"Configs are incompatible: for {config_key}"):
                hotswap_adapter(model, incoming_path, adapter_name="other", torch_device="cpu")
            assert model.active_adapters == ["default"]
            for name, parameter in model.named_parameters():
                torch.testing.assert_close(parameter, before[name])


@pytest.mark.skipif(
    platform.system() != "Linux", reason="Out of the box, torch.compile does not work on Windows or MacOS"
)
class TestHotSwapping:
    """Tests for the hotswapping function"""

    torch_device = infer_device()

    def compile(self, model, do_compile):
        if not do_compile:
            return model
        return torch.compile(model)

    def get_model(self):
        class MLP(nn.Module):
            def __init__(self, bias=True):
                super().__init__()
                self.lin0 = nn.Linear(10, 20, bias=True)
                self.relu = nn.ReLU()
                self.lin1 = nn.Linear(20, 5, bias=False)

            def forward(self, X):
                X = X.float()
                X = self.lin0(X)
                X = self.relu(X)
                X = self.lin1(X)
                return X

        torch.manual_seed(0)
        return MLP().to(self.torch_device)

    def get_model_conv2d(self):
        class ConvModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 10, kernel_size=3)

            def forward(self, X):
                return self.conv(X)

        torch.manual_seed(0)
        return ConvModel().to(self.torch_device)

    def get_model_conv2d_groups(self):
        class ConvModelGroups(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(4, 4, kernel_size=3, groups=2)

            def forward(self, X):
                return self.conv(X)

        torch.manual_seed(0)
        return ConvModelGroups().to(self.torch_device)

    @pytest.mark.parametrize(
        "config",
        [
            LoraConfig(init_lora_weights=False, target_modules=["lin0"]),
            LoraConfig(init_lora_weights=False, target_modules=["lin0", "lin1"]),
        ],
    )
    @pytest.mark.parametrize("do_compile", [False, True])
    def test_hotswap_works(self, config, do_compile, tmp_path):
        # Load 2 different adapters and check that we can hotswap between them, with the model optionally being
        # compiled.
        atol, rtol = 1e-4, 1e-4
        inputs = torch.rand(3, 10).to(self.torch_device)

        # create adapter 0
        model = self.get_model()
        torch.manual_seed(0)
        model = get_peft_model(model, config)
        model = self.compile(model, do_compile=do_compile)
        model.eval()
        with torch.inference_mode():
            output0 = model(inputs)
        model.save_pretrained(tmp_path / "adapter0")

        del model

        # create adapter 1
        model = self.get_model()
        torch.manual_seed(1)
        model = get_peft_model(model, config)
        model = self.compile(model, do_compile=do_compile)
        model.eval()
        with torch.inference_mode():
            output1 = model(inputs)
        model.save_pretrained(tmp_path / "adapter1")

        # sanity check: they're not the same
        assert not torch.allclose(output0, output1, atol=atol, rtol=rtol)

        del model

        # load adapter 0
        model = self.get_model()
        model = PeftModel.from_pretrained(model, tmp_path / "adapter0")
        model = self.compile(model, do_compile=do_compile)
        with torch.inference_mode():
            output_loaded0 = model(inputs)

        # sanity check: same output after loading for adapter 0
        assert torch.allclose(output0, output_loaded0, atol=atol, rtol=rtol)

        # hotswap with adapter 1
        hotswap_adapter(model, tmp_path / "adapter1", adapter_name="default")
        with torch.inference_mode():
            output_loaded1 = model(inputs)

        # real check: model now behaves like adapter 1
        assert torch.allclose(output1, output_loaded1, atol=atol, rtol=rtol)

        # hotswap back to adapter 0
        hotswap_adapter(model, tmp_path / "adapter0", adapter_name="default")
        with torch.inference_mode():
            output_loaded_back0 = model(inputs)

        # real check: model now behaves again like adapter 0
        assert torch.allclose(output0, output_loaded_back0, atol=atol, rtol=rtol)

    def test_hotswap_preserves_adapter_with_shared_name_prefix(self, tmp_path):
        """Regression for #3780: replacing `foo` must leave `foobar`'s output unchanged."""
        base_model = self.get_model()
        config = LoraConfig(target_modules=["lin0"], r=2, init_lora_weights=False)
        torch.manual_seed(1)
        model = get_peft_model(deepcopy(base_model), config, adapter_name="foo").eval()
        model.add_adapter("foobar", config)

        torch.manual_seed(2)
        incoming_model = get_peft_model(deepcopy(base_model), config).eval()
        incoming_model.save_pretrained(tmp_path / "incoming")
        inputs = torch.rand(3, 10, device=self.torch_device)

        with torch.inference_mode():
            incoming_output = incoming_model(inputs)
            model.set_adapter("foo")
            old_foo_output = model(inputs)
            model.set_adapter("foobar")
            expected_foobar_output = model(inputs)
        assert not torch.allclose(old_foo_output, incoming_output)
        assert not torch.allclose(expected_foobar_output, incoming_output)

        hotswap_adapter(model, tmp_path / "incoming", adapter_name="foo")

        with torch.inference_mode():
            model.set_adapter("foo")
            torch.testing.assert_close(model(inputs), incoming_output)
            model.set_adapter("foobar")
            torch.testing.assert_close(model(inputs), expected_foobar_output)

    @pytest.mark.parametrize("use_rslora", [False, True])
    @pytest.mark.parametrize("do_compile", [False, True])
    @pytest.mark.parametrize("pattern_key", ["lin1", "lin[1]"])
    @pytest.mark.parametrize("pattern", [["rank"], ["alpha"], ["rank", "alpha"]])
    def test_hotswap_rank_and_alpha_patterns(self, use_rslora, do_compile, pattern_key, pattern, tmp_path):
        # Regression for #3738: hotswapping must use the same per-module scaling as normal loading.
        inputs = torch.rand(3, 10, device=self.torch_device)
        base_model = self.get_model()
        configs = [
            LoraConfig(r=3, lora_alpha=9, target_modules=["lin0", "lin1"]),
            LoraConfig(r=2, lora_alpha=4, target_modules=["lin0"]),
            LoraConfig(r=1, lora_alpha=3, target_modules=["lin1"]),
        ]
        expected_outputs = []
        with torch.inference_mode():
            for index, config in enumerate(configs):
                config.init_lora_weights = False
                config.use_rslora = use_rslora
                if "rank" in pattern:
                    config.rank_pattern = {pattern_key: 4 - index}
                if "alpha" in pattern:
                    # Hotswap requires identical alpha patterns across adapters.
                    config.alpha_pattern = {pattern_key: 7}
                adapter = get_peft_model(deepcopy(base_model), config).eval()
                adapter.save_pretrained(tmp_path / str(index))
                expected_outputs.append(adapter(inputs))

        model = PeftModel.from_pretrained(deepcopy(base_model), tmp_path / "0").eval()
        if do_compile:
            from torch._dynamo.testing import CompileCounter

            prepare_model_for_compiled_hotswap(model, target_rank=4)
            torch._dynamo.reset()
            counter = CompileCounter()
            model = torch.compile(model, backend=counter, fullgraph=True)
        with torch.inference_mode():
            torch.testing.assert_close(model(inputs), expected_outputs[0])
            # Re-swapping the first adapter pins the same-checkpoint case, then exercise missing targets and return.
            for index in [0, 1, 2, 0]:
                hotswap_adapter(model, tmp_path / str(index), adapter_name="default")
                torch.testing.assert_close(model(inputs), expected_outputs[index], atol=1e-4, rtol=1e-4)
        if do_compile:
            assert counter.frame_count == 1

    def test_hotswap_different_peft_types_raises(self, tmp_path):
        # When the configs of the two adapters are different PEFT methods, raise
        config0 = LoraConfig(target_modules=["lin0"])
        config1 = IA3Config(target_modules=["lin0"], feedforward_modules=[])

        model = self.get_model()
        model = get_peft_model(model, config0)
        model.save_pretrained(tmp_path / "adapter0")
        del model

        model = self.get_model()
        model = get_peft_model(model, config1)
        model.save_pretrained(tmp_path / "adapter1")
        del model

        # load adapter 0
        model = self.get_model()
        model = PeftModel.from_pretrained(model, tmp_path / "adapter0")

        msg = r"Incompatible PEFT types found: LORA and IA3"
        with pytest.raises(ValueError, match=msg):
            hotswap_adapter(model, tmp_path / "adapter1", adapter_name="default")

    def test_hotswap_wrong_peft_types_raises(self, tmp_path):
        # Only LoRA is supported at the moment
        config0 = IA3Config(target_modules=["lin0"], feedforward_modules=[])
        config1 = IA3Config(target_modules=["lin0"], feedforward_modules=[])

        model = self.get_model()
        model = get_peft_model(model, config0)
        model.save_pretrained(tmp_path / "adapter0")
        del model

        model = self.get_model()
        model = get_peft_model(model, config1)
        model.save_pretrained(tmp_path / "adapter1")
        del model

        # load adapter 0
        model = self.get_model()
        model = PeftModel.from_pretrained(model, tmp_path / "adapter0")

        msg = r"Hotswapping only supports LORA but IA3 was passed"
        with pytest.raises(ValueError, match=msg):
            hotswap_adapter(model, tmp_path / "adapter1", adapter_name="default")

    def test_hotswap_missing_key_works(self, tmp_path):
        # When a key is missing, it is fine, the extra weight is zeroed out
        config = LoraConfig(target_modules=["lin0", "lin1"])

        model = self.get_model()
        model = get_peft_model(model, config)
        model.save_pretrained(tmp_path / "adapter0")
        del model

        model = self.get_model()
        model = get_peft_model(model, config)

        # remove one key from the state_dict
        key = "base_model.model.lin1.lora_A.default.weight"
        state_dict = model.state_dict()
        del state_dict[key]
        model.state_dict = lambda: state_dict
        model.save_pretrained(tmp_path / "adapter1")
        del model

        # load adapter 0
        model = self.get_model()
        model = PeftModel.from_pretrained(model, tmp_path / "adapter0")

        # sanity check: the missing weight is not already all zeros
        assert not (model.base_model.model.lin1.lora_A["default"].weight == 0).all()
        hotswap_adapter(model, tmp_path / "adapter1", adapter_name="default")
        # after hotswapping, it is zeroed out
        assert (model.base_model.model.lin1.lora_A["default"].weight == 0).all()

    def test_hotswap_extra_key_raises(self, tmp_path):
        # When there is an extra key, raise
        config = LoraConfig(target_modules=["lin0"])

        model = self.get_model()
        model = get_peft_model(model, config)
        model.save_pretrained(tmp_path / "adapter0")
        del model

        model = self.get_model()
        model = get_peft_model(model, config)
        model.save_pretrained(tmp_path / "adapter1")
        del model

        # add an unexpected key to the checkpoint of adapter 1
        file_name = tmp_path / "adapter1" / "adapter_model.safetensors"
        state_dict = load_file(file_name)
        state_dict["base_model.model.lin1.lora_A.weight"] = torch.zeros(8, 20)
        save_file(state_dict, file_name, metadata={"format": "pt"})

        # load adapter 0
        model = self.get_model()
        model = PeftModel.from_pretrained(model, tmp_path / "adapter0")

        new_key = "base_model.model.lin1.lora_A.default.weight"  # the adapter name is inserted when loading
        msg = f"Hot swapping the adapter did not succeed, unexpected keys found: {new_key}"
        with pytest.raises(RuntimeError, match=msg):
            hotswap_adapter(model, tmp_path / "adapter1", adapter_name="default")

    @pytest.mark.parametrize("ranks", [(7, 13), (13, 7)])
    def test_hotswap_works_different_ranks_alphas(self, ranks, tmp_path):
        # same as test_hotswap_works but different rank and alpha
        # Load 2 different adapters and check that we can hotswap between them, with the model optionally being
        # compiled.
        atol, rtol = 1e-4, 1e-4
        inputs = torch.rand(3, 10).to(self.torch_device)

        # create adapter 0
        config0 = LoraConfig(target_modules=["lin0", "lin1"], r=ranks[0], lora_alpha=ranks[0], init_lora_weights=False)
        model = self.get_model()
        torch.manual_seed(0)
        model = get_peft_model(model, config0)
        model.eval()
        with torch.inference_mode():
            output0 = model(inputs)
        model.save_pretrained(tmp_path / "adapter0")

        del model

        # create adapter 1
        config1 = LoraConfig(target_modules=["lin0"], r=ranks[1], lora_alpha=ranks[1], init_lora_weights=False)
        model = self.get_model()
        torch.manual_seed(1)
        model = get_peft_model(model, config1)
        model.eval()
        with torch.inference_mode():
            output1 = model(inputs)
        model.save_pretrained(tmp_path / "adapter1")

        # sanity check: they're not the same
        assert not torch.allclose(output0, output1, atol=atol, rtol=rtol)

        del model

        # load adapter 0
        model = self.get_model()
        model = PeftModel.from_pretrained(model, tmp_path / "adapter0")
        with torch.inference_mode():
            output_loaded0 = model(inputs)

        # sanity check: same output after loading for adapter 0
        assert torch.allclose(output0, output_loaded0, atol=atol, rtol=rtol)

        # hotswap with adapter 1
        hotswap_adapter(model, tmp_path / "adapter1", adapter_name="default")
        with torch.inference_mode():
            output_loaded1 = model(inputs)

        # real check: model now behaves like adapter 1
        assert torch.allclose(output1, output_loaded1, atol=atol, rtol=rtol)

        # hotswap back to adapter 0
        hotswap_adapter(model, tmp_path / "adapter0", adapter_name="default")
        with torch.inference_mode():
            output_loaded_back0 = model(inputs)

        # real check: model now behaves again like adapter 0
        assert torch.allclose(output0, output_loaded_back0, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("ranks", [(7, 13), (13, 7)])
    def test_hotswap_works_different_ranks_alphas_conv2d(self, ranks, tmp_path):
        # same as previous test, but for a Conv2d model
        atol, rtol = 1e-4, 1e-4
        inputs = torch.rand(3, 3, 10, 10).to(self.torch_device)

        # create adapter 0
        config0 = LoraConfig(target_modules=["conv"], r=ranks[0], init_lora_weights=False)
        model = self.get_model_conv2d()
        torch.manual_seed(0)
        model = get_peft_model(model, config0)
        model.eval()
        with torch.inference_mode():
            output0 = model(inputs)
        model.save_pretrained(tmp_path / "adapter0")

        del model

        # create adapter 1
        config1 = LoraConfig(target_modules=["conv"], r=ranks[1], init_lora_weights=False)
        model = self.get_model_conv2d()
        torch.manual_seed(1)
        model = get_peft_model(model, config1)
        model.eval()
        with torch.inference_mode():
            output1 = model(inputs)
        model.save_pretrained(tmp_path / "adapter1")

        # sanity check: they're not the same
        assert not torch.allclose(output0, output1, atol=atol, rtol=rtol)

        del model

        # load adapter 0
        model = self.get_model_conv2d()
        model = PeftModel.from_pretrained(model, tmp_path / "adapter0")
        with torch.inference_mode():
            output_loaded0 = model(inputs)

        # sanity check: same output after loading for adapter 0
        assert torch.allclose(output0, output_loaded0, atol=atol, rtol=rtol)

        # hotswap with adapter 1
        hotswap_adapter(model, tmp_path / "adapter1", adapter_name="default")
        with torch.inference_mode():
            output_loaded1 = model(inputs)

        # real check: model now behaves like adapter 1
        assert torch.allclose(output1, output_loaded1, atol=atol, rtol=rtol)

        # hotswap back to adapter 0
        hotswap_adapter(model, tmp_path / "adapter0", adapter_name="default")
        with torch.inference_mode():
            output_loaded_back0 = model(inputs)

        # real check: model now behaves again like adapter 0
        assert torch.allclose(output0, output_loaded_back0, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("ranks", [(2, 4), (4, 2)])
    def test_hotswap_works_different_ranks_conv2d_groups(self, ranks, tmp_path):
        # same as previous test, but for a grouped Conv2d model
        atol, rtol = 1e-4, 1e-4
        inputs = torch.rand(1, 4, 8, 8).to(self.torch_device)

        # create adapter 0
        config0 = LoraConfig(target_modules=["conv"], r=ranks[0], init_lora_weights=False)
        model = self.get_model_conv2d_groups()
        torch.manual_seed(0)
        model = get_peft_model(model, config0)
        model.eval()
        with torch.inference_mode():
            output0 = model(inputs)
        model.save_pretrained(tmp_path / "adapter0")

        del model

        # create adapter 1
        config1 = LoraConfig(target_modules=["conv"], r=ranks[1], init_lora_weights=False)
        model = self.get_model_conv2d_groups()
        torch.manual_seed(1)
        model = get_peft_model(model, config1)
        model.eval()
        with torch.inference_mode():
            output1 = model(inputs)
        model.save_pretrained(tmp_path / "adapter1")

        # sanity check: they're not the same
        assert not torch.allclose(output0, output1, atol=atol, rtol=rtol)

        del model

        # load adapter 0 and pad to max rank to allow hotswapping
        model = self.get_model_conv2d_groups()
        model = PeftModel.from_pretrained(model, tmp_path / "adapter0")
        prepare_model_for_compiled_hotswap(model, target_rank=max(ranks))
        with torch.inference_mode():
            output_loaded0 = model(inputs)

        # sanity check: same output after loading and padding for adapter 0
        assert torch.allclose(output0, output_loaded0, atol=atol, rtol=rtol)

        # hotswap with adapter 1
        hotswap_adapter(model, tmp_path / "adapter1", adapter_name="default")
        with torch.inference_mode():
            output_loaded1 = model(inputs)

        # real check: model now behaves like adapter 1
        assert torch.allclose(output1, output_loaded1, atol=atol, rtol=rtol)

        # hotswap back to adapter 0
        hotswap_adapter(model, tmp_path / "adapter0", adapter_name="default")
        with torch.inference_mode():
            output_loaded_back0 = model(inputs)

        # real check: model now behaves again like adapter 0
        assert torch.allclose(output0, output_loaded_back0, atol=atol, rtol=rtol)

    def test_hotswap_raises_when_target_adapter_merged(self, tmp_path):
        # Regression test for https://github.com/huggingface/peft/issues/3581 (case 1):
        # hot-swapping an adapter that is currently merged into the base weights would silently keep the old
        # adapter active (merged forward ignores adapter weights) and a subsequent unmerge would subtract the NEW
        # delta from a base containing the OLD delta, corrupting the weights. Hot-swapping must refuse to run in
        # this case.
        config = LoraConfig(target_modules=["lin0"], init_lora_weights=False)

        torch.manual_seed(0)
        model0 = get_peft_model(self.get_model(), config)
        model0.save_pretrained(tmp_path / "adapter0")

        model0.merge_adapter()

        with pytest.raises(ValueError, match="merged"):
            hotswap_adapter(model0, tmp_path / "adapter0", adapter_name="default")

    def test_hotswap_allowed_when_other_adapter_merged(self, tmp_path):
        # Similar to test_hotswap_raises_when_target_adapter_merged, but the merged adapter ("other") is not
        # the one being swapped out ("default"), so the swap should be allowed.
        config = LoraConfig(target_modules=["lin0"], init_lora_weights=False)

        torch.manual_seed(0)
        model0 = get_peft_model(self.get_model(), config)
        model0.save_pretrained(tmp_path / "adapter0")

        # add a second adapter and merge IT, then hotswap the unrelated "default" adapter
        model0.add_adapter("other", config)
        model0.merge_adapter(adapter_names=["other"])

        # must not raise: the adapter being swapped out ("default") is not merged
        hotswap_adapter(model0, tmp_path / "adapter0", adapter_name="default")

    def test_prepare_model_for_compiled_hotswap_scalings_are_tensors(self):
        config = LoraConfig(target_modules=["lin0", "lin1"])
        model = self.get_model()
        model = get_peft_model(model, config)

        # sanity check: all scalings are floats
        scalings_before = {}
        for name, module in model.named_modules():
            if hasattr(module, "scaling"):
                for key, val in module.scaling.items():
                    assert isinstance(val, float)
                    scalings_before[f"{name}.{key}"] = val

        prepare_model_for_compiled_hotswap(model)

        scalings_after = {}
        for name, module in model.named_modules():
            if hasattr(module, "scaling"):
                for key, val in module.scaling.items():
                    assert isinstance(val, torch.Tensor)
                    scalings_after[f"{name}.{key}"] = val.item()

        assert scalings_before == scalings_after

    def test_prepare_model_for_compiled_hotswap_rank_padding_works(self):
        old_rank = 8
        config = LoraConfig(target_modules=["lin0", "lin1"], r=old_rank)
        model = self.get_model()
        model = get_peft_model(model, config)

        # sanity check
        for name, param in model.named_parameters():
            if "lora_A" in name:
                assert param.shape[0] == old_rank
            elif "lora_B" in name:
                assert param.shape[1] == old_rank

        new_rank = 13
        prepare_model_for_compiled_hotswap(model, target_rank=new_rank)

        for name, param in model.named_parameters():
            if "lora_A" in name:
                assert param.shape[0] == new_rank
            elif "lora_B" in name:
                assert param.shape[1] == new_rank

    def test_prepare_model_for_compiled_hotswap_same_rank_padding_works(self):
        # same as previous test, but ensure there is no error if the rank to pad to is the same
        old_rank = 8
        config = LoraConfig(target_modules=["lin0", "lin1"], r=old_rank)
        model = self.get_model()
        model = get_peft_model(model, config)
        prepare_model_for_compiled_hotswap(model, target_rank=old_rank)

        for name, param in model.named_parameters():
            if "lora_A" in name:
                assert param.shape[0] == old_rank
            elif "lora_B" in name:
                assert param.shape[1] == old_rank

    def test_prepare_model_for_compiled_hotswap_conv2d_rank_padding_works(self):
        # same as previous test, but for a Conv2d model
        old_rank = 8
        config = LoraConfig(target_modules=["conv"], r=old_rank)
        model = self.get_model_conv2d()
        model = get_peft_model(model, config)

        # sanity check
        for name, param in model.named_parameters():
            if "lora_A" in name:
                assert param.shape[0] == old_rank
            elif "lora_B" in name:
                assert param.shape[1] == old_rank

        new_rank = 13
        prepare_model_for_compiled_hotswap(model, target_rank=new_rank)

        for name, param in model.named_parameters():
            if "lora_A" in name:
                assert param.shape[0] == new_rank
            elif "lora_B" in name:
                assert param.shape[1] == new_rank

    def test_prepare_model_for_compiled_hotswap_conv2d_groups_rank_padding_works(self):
        # same as previous test, but for a grouped Conv2d model (groups > 1)
        old_rank = 2
        config = LoraConfig(target_modules=["conv"], r=old_rank)
        model = self.get_model_conv2d_groups()
        model = get_peft_model(model, config)

        # sanity check: lora_A rank is out_channels; lora_B rank is in_channels * groups
        for name, param in model.named_parameters():
            if "lora_A" in name:
                assert param.shape[0] == old_rank
            elif "lora_B" in name:
                assert param.shape[1] * model.base_model.model.conv.base_layer.groups == old_rank

        new_rank = 4
        prepare_model_for_compiled_hotswap(model, target_rank=new_rank)

        for name, param in model.named_parameters():
            if "lora_A" in name:
                assert param.shape[0] == new_rank
            elif "lora_B" in name:
                assert param.shape[1] * model.base_model.model.conv.base_layer.groups == new_rank

    def test_prepare_model_for_compiled_hotswap_conv2d_groups_rank_not_divisible_raises(self):
        # when trying to pad a grouped Conv2d LoRA adapter to a rank that is not divisible by the number of groups, raise an error
        config = LoraConfig(target_modules=["conv"], r=2)
        model = self.get_model_conv2d_groups()
        model = get_peft_model(model, config)

        groups = model.base_model.model.conv.base_layer.groups
        target_rank = 3
        msg = (
            f"Trying to pad a Conv2d LoRA adapter with groups={groups} to target rank {target_rank}, but the target rank "
            f"is not divisible by {groups}. Please choose a target rank that is divisible by {groups}."
        )
        with pytest.raises(ValueError, match=re.escape(msg)):
            prepare_model_for_compiled_hotswap(model, target_rank=target_rank)

    def test_prepare_model_for_compiled_hotswap_lower_rank_padding_raises(self):
        # when trying to pad to a lower rank, raise an error
        old_rank0 = 8
        old_rank1 = 10
        new_rank = 9
        config = LoraConfig(target_modules=["lin0", "lin1"], r=old_rank0, rank_pattern={"lin1": old_rank1})
        model = self.get_model()
        model = get_peft_model(model, config)

        msg = re.escape("Trying to pad the adapter to the target rank 9, but the original rank is larger (10)")
        with pytest.raises(ValueError, match=msg):
            prepare_model_for_compiled_hotswap(model, target_rank=new_rank)

    def test_prepare_model_for_compiled_hotswap_with_rank_pattern(self):
        old_rank0 = 8
        old_rank1 = 9
        config = LoraConfig(target_modules=["lin0", "lin1"], r=old_rank0, rank_pattern={"lin1": old_rank1})
        model = self.get_model()
        model = get_peft_model(model, config)

        # sanity check
        for name, param in model.named_parameters():
            if "lora_A" in name:
                if "lin0" in name:
                    assert param.shape[0] == old_rank0
                else:
                    assert param.shape[0] == old_rank1
            elif "lora_B" in name:
                if "lin0" in name:
                    assert param.shape[1] == old_rank0
                else:
                    assert param.shape[1] == old_rank1

        new_rank = 13
        prepare_model_for_compiled_hotswap(model, target_rank=new_rank)

        for name, param in model.named_parameters():
            if "lora_A" in name:
                assert param.shape[0] == new_rank
            elif "lora_B" in name:
                assert param.shape[1] == new_rank

    @pytest.mark.parametrize("previous_requires_grad", [False, True])
    def test_prepare_model_for_compiled_hotswap_conserves_requires_grad(self, previous_requires_grad):
        # check that preparing the LoRA weights does not change requires_grad
        old_rank = 8
        target_rank = old_rank + 1
        config = LoraConfig(target_modules=["lin0", "lin1"], r=old_rank)
        model = self.get_model()
        model = get_peft_model(model, config)

        # set requires_grad of LoRA weights
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.requires_grad_(previous_requires_grad)

        prepare_model_for_compiled_hotswap(model, target_rank=target_rank)

        # check requires_grad of LoRA weights
        for name, param in model.named_parameters():
            if "lora_" in name:
                assert param.requires_grad is previous_requires_grad

    @pytest.mark.parametrize("previous_requires_grad", [False, True])
    def test_prepare_model_for_compiled_hotswap_conv2d_conserves_requires_grad(self, previous_requires_grad):
        # check that preparing the LoRA weights does not change requires_grad
        old_rank = 8
        target_rank = old_rank + 1
        config = LoraConfig(target_modules=["conv"], r=old_rank)
        model = self.get_model_conv2d()
        model = get_peft_model(model, config)

        # set requires_grad of LoRA weights
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.requires_grad_(previous_requires_grad)

        prepare_model_for_compiled_hotswap(model, target_rank=target_rank)

        # check requires_grad of LoRA weights
        for name, param in model.named_parameters():
            if "lora_" in name:
                assert param.requires_grad is previous_requires_grad

    def test_prepare_model_for_compiled_hotswap_model_already_compiled_raises(self):
        config = LoraConfig(target_modules=["lin0"])
        model = self.get_model()
        model = get_peft_model(model, config)
        model = torch.compile(model, mode="reduce-overhead")

        msg = re.escape("Call prepare_model_for_compiled_hotswap *before* compiling the model")
        with pytest.raises(ValueError, match=msg):
            prepare_model_for_compiled_hotswap(model)

    def test_prepare_model_for_compiled_hotswap_model_already_compiled_warns(self, recwarn):
        config = LoraConfig(target_modules=["lin0"])
        model = self.get_model()
        model = get_peft_model(model, config)
        model = torch.compile(model, mode="reduce-overhead")

        msg = "prepare_model_for_compiled_hotswap was called with a model that is already compiled"
        prepare_model_for_compiled_hotswap(model, check_compiled="warn")
        assert any(msg in str(w.message) for w in recwarn)

    def test_prepare_model_for_compiled_hotswap_model_already_compiled_ignore(self, recwarn):
        config = LoraConfig(target_modules=["lin0"])
        model = self.get_model()
        model = get_peft_model(model, config)
        model = torch.compile(model, mode="reduce-overhead")

        msg = "prepare_model_for_compiled_hotswap was called with a model that is already compiled"
        prepare_model_for_compiled_hotswap(model, check_compiled="ignore")
        # no error, no warning
        assert not any(msg in str(w.message) for w in recwarn)

    def test_prepare_model_for_compiled_hotswap_model_already_compiled_wrong_argument(self, recwarn):
        config = LoraConfig(target_modules=["lin0"])
        model = self.get_model()
        model = get_peft_model(model, config)
        model = torch.compile(model, mode="reduce-overhead")

        msg = re.escape("check_compiles should be one of 'error', 'warn', or 'ignore', got 'wrong-option' instead.")
        with pytest.raises(ValueError, match=msg):
            prepare_model_for_compiled_hotswap(model, check_compiled="wrong-option")

    def test_prepare_model_for_compiled_hotswap_model_no_adapter_raises(self):
        model = self.get_model()
        msg = re.escape("No adapter layers found on the model")
        with pytest.raises(ValueError, match=msg):
            prepare_model_for_compiled_hotswap(model)

    def test_prepare_model_for_compiled_hotswap_does_not_change_output(self):
        # preparing the model for hotswapping should not change the model output
        inputs = torch.rand(3, 10).to(self.torch_device)
        model = self.get_model().eval()
        with torch.inference_mode():
            output_base = model(inputs)

        old_rank = 8
        config = LoraConfig(target_modules=["lin0", "lin1"], r=old_rank, init_lora_weights=False)
        model = get_peft_model(model, config).eval()
        with torch.inference_mode():
            output_before = model(inputs)

        # sanity check: LoRA changed output
        assert not torch.allclose(output_base, output_before)

        new_rank = 13
        prepare_model_for_compiled_hotswap(model, target_rank=new_rank)
        with torch.inference_mode():
            output_after = model(inputs)

        assert torch.allclose(output_before, output_after)

    def test_prepare_model_for_compiled_hotswap_does_not_change_output_conv2d(self):
        # preparing the model for hotswapping should not change the model output
        inputs = torch.rand(3, 3, 10, 10).to(self.torch_device)
        model = self.get_model_conv2d().eval()
        with torch.inference_mode():
            output_base = model(inputs)

        old_rank = 8
        config = LoraConfig(target_modules=["conv"], r=old_rank, init_lora_weights=False)
        model = get_peft_model(model, config).eval()
        with torch.inference_mode():
            output_before = model(inputs)

        # sanity check: LoRA changed output
        assert not torch.allclose(output_base, output_before)

        new_rank = 13
        prepare_model_for_compiled_hotswap(model, target_rank=new_rank)
        with torch.inference_mode():
            output_after = model(inputs)

        assert torch.allclose(output_before, output_after)

    def test_prepare_model_for_compiled_hotswap_scalings_update_config(self):
        old_rank0 = 11
        old_rank1 = 13
        config = LoraConfig(target_modules=["lin0", "lin1"], r=old_rank0, rank_pattern={"lin1": old_rank1})
        model = self.get_model()
        model = get_peft_model(model, config)

        new_rank = 15
        prepare_model_for_compiled_hotswap(model, target_rank=new_rank, config=model.peft_config)

        assert model.peft_config["default"].r == new_rank
        assert model.peft_config["default"].rank_pattern == {"lin1": new_rank}

    def test_prepare_model_for_compiled_hotswap_lora_bias(self):
        # When setting lora_bias=True in the LoraConfig, the LoRA B parameter will have a bias term. Check that padding
        # still works correctly. Note that the LoRA A parameter still won't have a bias term.
        old_rank = 8
        config = LoraConfig(target_modules=["lin0", "lin1"], r=old_rank, lora_bias=True)
        model = self.get_model()
        model = get_peft_model(model, config)

        # sanity check
        for name, param in model.named_parameters():
            if "lora_A" in name and name.endswith(".weight"):
                assert param.shape[0] == old_rank
            elif "lora_B" in name and name.endswith(".weight"):
                assert param.shape[1] == old_rank
            elif "lora_A" in name and name.endswith(".bias"):
                assert False, "LoRA A should not have a bias term"
            elif "lora_B" in name and name.endswith(".bias"):
                assert param.shape[0] in (5, 20)  # output shapes of the 2 layers

        new_rank = 13
        prepare_model_for_compiled_hotswap(model, target_rank=new_rank)

        for name, param in model.named_parameters():
            if "lora_A" in name and name.endswith(".weight"):
                assert param.shape[0] == new_rank
            elif "lora_B" in name and name.endswith(".weight"):
                assert param.shape[1] == new_rank
            elif "lora_A" in name and name.endswith(".bias"):
                assert False, "LoRA A should not have a bias term"
            elif "lora_B" in name and name.endswith(".bias"):
                assert param.shape[0] in (5, 20)  # output shapes of the 2 layers

    def test_prepare_model_for_compiled_hotswap_conv2d_lora_bias(self):
        # same as previous test, but for a Conv2d model
        old_rank = 8
        config = LoraConfig(target_modules=["conv"], r=old_rank, lora_bias=True)
        model = self.get_model_conv2d()
        model = get_peft_model(model, config)

        # sanity check
        for name, param in model.named_parameters():
            if "lora_A" in name and name.endswith(".weight"):
                assert param.shape[0] == old_rank
            elif "lora_B" in name and name.endswith(".weight"):
                assert param.shape[1] == old_rank
            elif "lora_A" in name and name.endswith(".bias"):
                assert False, "LoRA A should not have a bias term"
            elif "lora_B" in name and name.endswith(".bias"):
                assert param.shape[0] == 10  # output shape of conv layer

        new_rank = 13
        prepare_model_for_compiled_hotswap(model, target_rank=new_rank)

        for name, param in model.named_parameters():
            if "lora_A" in name and name.endswith(".weight"):
                assert param.shape[0] == new_rank
            elif "lora_B" in name and name.endswith(".weight"):
                assert param.shape[1] == new_rank
            elif "lora_A" in name and name.endswith(".bias"):
                assert False, "LoRA A should not have a bias term"
            elif "lora_B" in name and name.endswith(".bias"):
                assert param.shape[0] == 10  # output shape of conv layer


class TestScaling:
    """Tests for scaling and unscaling

    Those methods are currently only implemented for LoRA and were added for use in diffusers.
    """

    @pytest.fixture
    def model(self):
        # tiny opt with 5 attention layers
        model_id = "peft-internal-testing/tiny-random-OPTForCausalLM"
        return AutoModelForCausalLM.from_pretrained(model_id)

    def get_scalings(self, model, adapter_name="default"):
        # helper function, returns the scalings of the 5 attention layers
        return [m.scaling[adapter_name] for m in model.modules() if isinstance(m, LoraLayer)]

    def set_scale(self, model, adapter_name, scale):
        for module in model.modules():
            if isinstance(module, LoraLayer):
                module.set_scale(adapter_name, scale)

    def scale_layer(self, model, scale):
        for module in model.modules():
            if isinstance(module, LoraLayer):
                module.scale_layer(scale)

    def unscale_layer(self, model, scale):
        for module in model.modules():
            if isinstance(module, LoraLayer):
                module.unscale_layer(scale)

    def test_scaling_simple(self, model):
        n_layers = 5
        rank, lora_alpha = 8, 16
        config = LoraConfig(
            r=rank,
            lora_alpha=lora_alpha,
            target_modules=["k_proj"],
        )
        model = get_peft_model(model, config)
        scalings = self.get_scalings(model)
        expected = [lora_alpha / rank] * n_layers
        assert scalings == expected

        # double
        self.scale_layer(model, 2)
        scalings = self.get_scalings(model)
        expected = [4.0] * n_layers
        assert scalings == expected

        # back to original
        self.unscale_layer(model, None)
        scalings = self.get_scalings(model)
        expected = [2.0] * n_layers
        assert scalings == expected

        # triple
        self.set_scale(model, "default", 3)
        scalings = self.get_scalings(model)
        expected = [6.0] * n_layers
        assert scalings == expected

        # back to original
        self.unscale_layer(model, 3)
        scalings = self.get_scalings(model)
        expected = [2.0] * n_layers
        assert scalings == expected

    def test_scaling_with_rslora(self, model):
        n_layers = 5
        rank, lora_alpha = 8, 16
        config = LoraConfig(
            r=rank,
            lora_alpha=lora_alpha,
            use_rslora=True,
            target_modules=["k_proj"],
        )
        model = get_peft_model(model, config)
        scalings = self.get_scalings(model)
        expected = [lora_alpha / math.sqrt(rank)] * n_layers
        assert scalings == expected

        # double
        self.scale_layer(model, 2)
        scalings = self.get_scalings(model)
        expected = [2 * lora_alpha / math.sqrt(rank)] * n_layers
        assert scalings == expected

        # back to original
        self.unscale_layer(model, None)
        scalings = self.get_scalings(model)
        expected = [lora_alpha / math.sqrt(rank)] * n_layers
        assert scalings == expected

        # triple
        self.set_scale(model, "default", 3)
        scalings = self.get_scalings(model)
        expected = [3 * lora_alpha / math.sqrt(rank)] * n_layers
        assert scalings == expected

        # back to original
        self.unscale_layer(model, 3)
        scalings = self.get_scalings(model)
        expected = [lora_alpha / math.sqrt(rank)] * n_layers
        assert scalings == expected

    def test_scaling_rank_pattern_alpha_pattern(self, model):
        # layer 0: 8 / 8
        # layer 1: 8 / 16
        # layer 2: 4 / 32
        # layer 3: 16 / 8
        # layer 4: 8 / 8
        config = LoraConfig(
            r=8,
            lora_alpha=8,
            target_modules=["k_proj"],
            rank_pattern={"layers.1.self_attn.k_proj": 16, "layers.2.self_attn.k_proj": 32},
            alpha_pattern={"layers.2.self_attn.k_proj": 4, "layers.3.self_attn.k_proj": 16},
        )
        model = get_peft_model(model, config)
        scalings = self.get_scalings(model)
        expected = [1.0, 0.5, 0.125, 2.0, 1.0]
        assert scalings == expected

        # double
        self.scale_layer(model, 2)
        scalings = self.get_scalings(model)
        expected = [2.0, 1.0, 0.25, 4.0, 2.0]
        assert scalings == expected

        # back to original
        self.unscale_layer(model, None)
        scalings = self.get_scalings(model)
        expected = [1.0, 0.5, 0.125, 2.0, 1.0]
        assert scalings == expected

        # triple
        self.set_scale(model, "default", 3)
        scalings = self.get_scalings(model)
        expected = [3.0, 1.5, 0.375, 6.0, 3.0]
        assert scalings == expected

        # back to original
        self.unscale_layer(model, 3)
        scalings = self.get_scalings(model)
        expected = [1.0, 0.5, 0.125, 2.0, 1.0]
        assert scalings == expected

    def test_scaling_multiple_times(self, model):
        # same as previous test, but scale and unscale multiple times in a row
        # layer 0: 8 / 8
        # layer 1: 8 / 16
        # layer 2: 4 / 32
        # layer 3: 16 / 8
        # layer 4: 8 / 8
        config = LoraConfig(
            r=8,
            lora_alpha=8,
            target_modules=["k_proj"],
            rank_pattern={"layers.1.self_attn.k_proj": 16, "layers.2.self_attn.k_proj": 32},
            alpha_pattern={"layers.2.self_attn.k_proj": 4, "layers.3.self_attn.k_proj": 16},
        )
        model = get_peft_model(model, config)
        scalings = self.get_scalings(model)
        expected = [1.0, 0.5, 0.125, 2.0, 1.0]
        assert scalings == expected

        # scale of 1 makes no difference
        self.scale_layer(model, 1)
        scalings = self.get_scalings(model)
        expected = [1.0, 0.5, 0.125, 2.0, 1.0]

        # double
        self.scale_layer(model, 2)
        scalings = self.get_scalings(model)
        expected = [2.0, 1.0, 0.25, 4.0, 2.0]
        assert scalings == expected

        # triple, on top of previous double
        self.scale_layer(model, 3)
        scalings = self.get_scalings(model)
        expected = [6.0, 3.0, 0.75, 12.0, 6.0]
        assert scalings == expected

        # half
        self.unscale_layer(model, 2)
        scalings = self.get_scalings(model)
        expected = [3.0, 1.5, 0.375, 6.0, 3.0]
        assert scalings == expected

        # divide by 3, on top of previous half
        self.unscale_layer(model, 3)
        scalings = self.get_scalings(model)
        expected = [1.0, 0.5, 0.125, 2.0, 1.0]
        assert scalings == expected

        # set scale to 2
        self.set_scale(model, "default", 2)
        scalings = self.get_scalings(model)
        expected = [2.0, 1.0, 0.25, 4.0, 2.0]
        assert scalings == expected

        # set scale to 3, it is cumulative but based on the initial scaling, so factor 3, not 6
        self.set_scale(model, "default", 3)
        scalings = self.get_scalings(model)
        expected = [3.0, 1.5, 0.375, 6.0, 3.0]
        assert scalings == expected

        # back to original
        self.unscale_layer(model, None)
        scalings = self.get_scalings(model)
        expected = [1.0, 0.5, 0.125, 2.0, 1.0]
        assert scalings == expected

        # back to original again
        self.unscale_layer(model, None)
        scalings = self.get_scalings(model)
        expected = [1.0, 0.5, 0.125, 2.0, 1.0]
        assert scalings == expected

    def test_scaling_multiple_adapters(self, model):
        # ensure that scaling works with multiple adapters
        n_layers = 5
        rank0, lora_alpha0 = 8, 16
        config0 = LoraConfig(
            r=rank0,
            lora_alpha=lora_alpha0,
            target_modules=["k_proj"],
        )
        rank1, lora_alpha1 = 16, 8
        config1 = LoraConfig(
            r=rank1,
            lora_alpha=lora_alpha1,
            target_modules=["k_proj"],
        )
        model = get_peft_model(model, config0)
        model.add_adapter("other", config1)

        scalings_default = self.get_scalings(model, "default")
        scalings_other = self.get_scalings(model, "other")
        expected_default = [lora_alpha0 / rank0] * n_layers
        expected_other = [lora_alpha1 / rank1] * n_layers
        assert scalings_default == expected_default
        assert scalings_other == expected_other

        # double the scale for other
        self.set_scale(model, "other", 2)
        scalings_default = self.get_scalings(model, "default")
        scalings_other = self.get_scalings(model, "other")
        expected_default = [lora_alpha0 / rank0] * n_layers
        expected_other = [2 * lora_alpha1 / rank1] * n_layers
        assert scalings_default == expected_default
        assert scalings_other == expected_other

        # quarter the scale for default
        self.set_scale(model, "default", 0.25)
        scalings_default = self.get_scalings(model, "default")
        scalings_other = self.get_scalings(model, "other")
        expected_default = [lora_alpha0 / rank0 / 4] * n_layers
        expected_other = [2 * lora_alpha1 / rank1] * n_layers
        assert scalings_default == expected_default
        assert scalings_other == expected_other

        # unscale resets for all *active* adapters
        self.unscale_layer(model, None)
        scalings_default = self.get_scalings(model, "default")
        scalings_other = self.get_scalings(model, "other")
        expected_default = [lora_alpha0 / rank0] * n_layers
        expected_other = [2 * lora_alpha1 / rank1] * n_layers  # stays the same as 'other' is not active
        assert scalings_default == expected_default
        assert scalings_other == expected_other

        # scale all *active* adapters by 2
        self.scale_layer(model, 2)
        scalings_default = self.get_scalings(model, "default")
        scalings_other = self.get_scalings(model, "other")
        expected_default = [2 * lora_alpha0 / rank0] * n_layers
        expected_other = [2 * lora_alpha1 / rank1] * n_layers  # stays the same as 'other' is not active
        assert scalings_default == expected_default
        assert scalings_other == expected_other

        # switch to 'other'
        model.set_adapter("other")

        # unscale, this time 'other'
        self.unscale_layer(model, None)
        scalings_default = self.get_scalings(model, "default")
        scalings_other = self.get_scalings(model, "other")
        expected_default = [2 * lora_alpha0 / rank0] * n_layers  # stays the same as 'other' is not active
        expected_other = [lora_alpha1 / rank1] * n_layers
        assert scalings_default == expected_default
        assert scalings_other == expected_other

        # scale all *active* adapters by 3
        self.scale_layer(model, 3)
        scalings_default = self.get_scalings(model, "default")
        scalings_other = self.get_scalings(model, "other")
        expected_default = [2 * lora_alpha0 / rank0] * n_layers  # stays the same as 'other' is not active
        expected_other = [3 * lora_alpha1 / rank1] * n_layers
        assert scalings_default == expected_default
        assert scalings_other == expected_other


class TestLoadPeftKeyMapping:
    # See discussion in https://github.com/huggingface/transformers/pull/38627

    # transformers PR #37033 re-arranges the way visual language models are built by moving the LM head from the
    # language model to the top-level VLM (among other things). A consequence of this is that the keys in the PEFT
    # state_dict now also follow the new architecture. This test class serves to ensure that old checkpoints can be
    # loaded with the changed architecture. Unfortunately, new checkpoints cannot be loaded with the old architecture,
    # the corresponding test is marked as xfail.

    # Note: We only test prefix tuning (prompt learning method), LoRA (non-prompt learning method), and VBLoRA (shared
    # parameters) as the other PEFT methods should work the same way. It would be excessive to test all of them here.

    @pytest.fixture
    def fake_model_config(self):
        # mimics a transformers model config
        class FakeConfig(dict):
            def __init__(self):
                self.vocab_size = 10

            def __getattr__(self, item):
                if item in self:
                    return self[item]
                raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{item}'")

        return FakeConfig()

    @pytest.fixture
    def old_model(self, fake_model_config):
        # create a small model that mimics the old architecture of, for instance, Qwen/Qwen2-VL-2B-Instruct
        # Qwen2VLForConditionalGeneration(
        #   (visual): Qwen2VisionTransformerPretrainedModel(
        #     (patch_embed): PatchEmbed(
        #       (proj): Conv3d(3, 1280, kernel_size=(2, 14, 14), stride=(2, 14, 14), bias=False)
        #     )
        #     (rotary_pos_emb): VisionRotaryEmbedding()
        #     (blocks): ModuleList(
        #       (0-31): 32 x Qwen2VLVisionBlock(
        #         (norm1): LayerNorm((1280,), eps=1e-06, elementwise_affine=True)
        #         (norm2): LayerNorm((1280,), eps=1e-06, elementwise_affine=True)
        #         (attn): VisionSdpaAttention(
        #           (qkv): Linear(in_features=1280, out_features=3840, bias=True)
        #           (proj): Linear(in_features=1280, out_features=1280, bias=True)
        #         )
        #         (mlp): VisionMlp(
        #           (fc1): Linear(in_features=1280, out_features=5120, bias=True)
        #           (act): QuickGELUActivation()
        #           (fc2): Linear(in_features=5120, out_features=1280, bias=True)
        #         )
        #       )
        #     )
        #     (merger): PatchMerger(
        #       (ln_q): LayerNorm((1280,), eps=1e-06, elementwise_affine=True)
        #       (mlp): Sequential(
        #         (0): Linear(in_features=5120, out_features=5120, bias=True)
        #         (1): GELU(approximate='none')
        #         (2): Linear(in_features=5120, out_features=1536, bias=True)
        #       )
        #     )
        #   )
        #   (model): Qwen2VLModel(
        #     (embed_tokens): Embedding(151936, 1536)
        #     (layers): ModuleList(
        #       (0-27): 28 x Qwen2VLDecoderLayer(
        #         (self_attn): Qwen2VLSdpaAttention(
        #           (q_proj): Linear(in_features=1536, out_features=1536, bias=True)
        #           (k_proj): Linear(in_features=1536, out_features=256, bias=True)
        #           (v_proj): Linear(in_features=1536, out_features=256, bias=True)
        #           (o_proj): Linear(in_features=1536, out_features=1536, bias=False)
        #           (rotary_emb): Qwen2VLRotaryEmbedding()
        #         )
        #         (mlp): Qwen2MLP(
        #           (gate_proj): Linear(in_features=1536, out_features=8960, bias=False)
        #           (up_proj): Linear(in_features=1536, out_features=8960, bias=False)
        #           (down_proj): Linear(in_features=8960, out_features=1536, bias=False)
        #           (act_fn): SiLU()
        #         )
        #         (input_layernorm): Qwen2RMSNorm((1536,), eps=1e-06)
        #         (post_attention_layernorm): Qwen2RMSNorm((1536,), eps=1e-06)
        #       )
        #     )
        #     (norm): Qwen2RMSNorm((1536,), eps=1e-06)
        #     (rotary_emb): Qwen2VLRotaryEmbedding()
        #   )
        #   (lm_head): Linear(in_features=1536, out_features=151936, bias=False)
        # )
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = nn.Linear(10, 10)

        class OldModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = fake_model_config
                self.device = "cpu"
                self.proj = nn.Conv3d(3, 10, 3)
                self.visual = nn.ModuleDict(
                    {
                        "blocks": nn.ModuleList([Block() for _ in range(2)]),
                    }
                )
                self.model = nn.ModuleDict(
                    {
                        "layers": nn.ModuleList([Block() for _ in range(2)]),
                    }
                )
                self.lm_head = nn.Linear(10, 10)

            def prepare_inputs_for_generation(self):
                return

        model = OldModel()
        return model

    @pytest.fixture
    def new_model(self, fake_model_config):
        # create a small model that mimics the new architecture of, for instance, Qwen/Qwen2-VL-2B-Instruct
        # Qwen2VLForConditionalGeneration(
        #   (model): Qwen2VLModel(
        #     (visual): Qwen2VisionTransformerPretrainedModel(
        #       (patch_embed): PatchEmbed(
        #         (proj): Conv3d(3, 1280, kernel_size=(2, 14, 14), stride=(2, 14, 14), bias=False)
        #       )
        #       (rotary_pos_emb): VisionRotaryEmbedding()
        #       (blocks): ModuleList(
        #         (0-31): 32 x Qwen2VLVisionBlock(
        #           (norm1): LayerNorm((1280,), eps=1e-06, elementwise_affine=True)
        #           (norm2): LayerNorm((1280,), eps=1e-06, elementwise_affine=True)
        #           (attn): VisionSdpaAttention(
        #             (qkv): Linear(in_features=1280, out_features=3840, bias=True)
        #             (proj): Linear(in_features=1280, out_features=1280, bias=True)
        #           )
        #           (mlp): VisionMlp(
        #             (fc1): Linear(in_features=1280, out_features=5120, bias=True)
        #             (act): QuickGELUActivation()
        #             (fc2): Linear(in_features=5120, out_features=1280, bias=True)
        #           )
        #         )
        #       )
        #       (merger): PatchMerger(
        #         (ln_q): LayerNorm((1280,), eps=1e-06, elementwise_affine=True)
        #         (mlp): Sequential(
        #           (0): Linear(in_features=5120, out_features=5120, bias=True)
        #           (1): GELU(approximate='none')
        #           (2): Linear(in_features=5120, out_features=1536, bias=True)
        #         )
        #       )
        #     )
        #     (language_model): Qwen2VLTextModel(
        #       (embed_tokens): Embedding(151936, 1536)
        #       (layers): ModuleList(
        #         (0-27): 28 x Qwen2VLDecoderLayer(
        #           (self_attn): Qwen2VLAttention(
        #             (q_proj): Linear(in_features=1536, out_features=1536, bias=True)
        #             (k_proj): Linear(in_features=1536, out_features=256, bias=True)
        #             (v_proj): Linear(in_features=1536, out_features=256, bias=True)
        #             (o_proj): Linear(in_features=1536, out_features=1536, bias=False)
        #             (rotary_emb): Qwen2VLRotaryEmbedding()
        #           )
        #           (mlp): Qwen2MLP(
        #             (gate_proj): Linear(in_features=1536, out_features=8960, bias=False)
        #             (up_proj): Linear(in_features=1536, out_features=8960, bias=False)
        #             (down_proj): Linear(in_features=8960, out_features=1536, bias=False)
        #             (act_fn): SiLU()
        #           )
        #           (input_layernorm): Qwen2RMSNorm((1536,), eps=1e-06)
        #           (post_attention_layernorm): Qwen2RMSNorm((1536,), eps=1e-06)
        #         )
        #       )
        #       (norm): Qwen2RMSNorm((1536,), eps=1e-06)
        #       (rotary_emb): Qwen2VLRotaryEmbedding()
        #     )
        #   )
        #   (lm_head): Linear(in_features=1536, out_features=151936, bias=False)
        # )
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = nn.Linear(10, 10)

        class InnerModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.visual = nn.ModuleDict(
                    {
                        "blocks": nn.ModuleList([Block() for _ in range(2)]),
                    }
                )
                self.language_model = nn.ModuleDict(
                    {
                        "layers": nn.ModuleList([Block() for _ in range(2)]),
                    }
                )

        class NewModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = fake_model_config
                self.device = "cpu"
                self.model = InnerModel()
                self.lm_head = nn.Linear(10, 10)
                # new transformers models have this attribute to map old checkpoints to new ones:
                self._checkpoint_conversion_mapping = {
                    "^visual": "model.visual",
                    "^model(?!\\.(language_model|visual))": "model.language_model",
                }

            def prepare_inputs_for_generation(self):
                return

        model = NewModel()
        return model

    def check_lora_load_no_warning(self, model1, model2, path):
        # helper method: save with model1, load with model2, ensure that there is no warning about missing keys and that
        # the parameters are loaded correctly
        model1 = copy.deepcopy(model1)
        model2 = copy.deepcopy(model2)
        config = LoraConfig(target_modules=["attn"])
        peft_model = get_peft_model(copy.deepcopy(model1), config)

        # set all values to 1.0 or 2.0 so we can check that they are loaded correctly
        for name, param in peft_model.named_parameters():
            if name.endswith("lora_A.default.weight"):
                param.data.fill_(1.0)
            elif name.endswith("lora_B.default.weight"):
                param.data.fill_(2.0)

        peft_model.save_pretrained(path)
        del peft_model

        # ensure that there is no warning: UserWarning: Found missing adapter keys while loading the checkpoint
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            loaded = PeftModel.from_pretrained(copy.deepcopy(model2), path)
            assert not any("Found missing adapter keys" in str(warning.message) for warning in w)

        # sanity check on parameter values to not only rely on the absence of warnings
        for name, param in loaded.named_parameters():
            if name.endswith("lora_A.default.weight"):
                assert torch.allclose(param, torch.full_like(param, 1.0))
            elif name.endswith("lora_B.default.weight"):
                assert torch.allclose(param, torch.full_like(param, 2.0))

    def check_prefix_tuning_load_no_warning(self, model1, model2, path):
        # helper method: save with model1, load with model2, ensure that there is no warning about missing keys and that
        # the parameters are loaded correctly.
        model1 = copy.deepcopy(model1)
        model2 = copy.deepcopy(model2)
        config = PrefixTuningConfig(
            task_type="CAUSAL_LM", num_virtual_tokens=5, num_layers=2, token_dim=10, num_attention_heads=2
        )
        peft_model = get_peft_model(copy.deepcopy(model1), config)

        # set all values to 1.0 so we can check that they are loaded correctly
        peft_model.prompt_encoder.default.embedding.weight.data.fill_(1.0)

        peft_model.save_pretrained(path)
        del peft_model

        # ensure that there is no warning: UserWarning: Found missing adapter keys while loading the checkpoint
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            loaded = PeftModel.from_pretrained(copy.deepcopy(model2), path)
            assert not any("Found missing adapter keys" in str(warning.message) for warning in w)

        # sanity check on parameter values to not only rely on the absence of warnings
        weight = loaded.prompt_encoder.default.embedding.weight
        assert torch.allclose(weight, torch.full_like(weight, 1.0))

    def check_vblora_load_no_warning(self, model1, model2, path):
        # helper method: save with model1, load with model2, ensure that there is no warning about missing keys and that
        # the parameters are loaded correctly
        model1 = copy.deepcopy(model1)
        model2 = copy.deepcopy(model2)

        config = VBLoRAConfig(target_modules=["attn"], vector_length=2, num_vectors=4)
        peft_model = get_peft_model(copy.deepcopy(model1), config)

        # set all values to 1.0 or 2.0 so we can check that they are loaded correctly
        peft_model.base_model.vblora_vector_bank["default"].data.fill_(1.0)
        for name, param in peft_model.named_parameters():
            if "logits" in name:
                param.data.fill_(2.0)

        peft_model.save_pretrained(path)
        del peft_model

        # ensure that there is no warning: UserWarning: Found missing adapter keys while loading the checkpoint
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            loaded = PeftModel.from_pretrained(copy.deepcopy(model2), path)
            assert not any("Found missing adapter keys" in str(warning.message) for warning in w)

        # sanity check on parameter values to not only rely on the absence of warnings
        param = loaded.base_model.vblora_vector_bank["default"]
        assert torch.allclose(param, torch.full_like(param, 1.0))
        for name, param in loaded.named_parameters():
            if "logits" in name:
                assert torch.allclose(param, torch.full_like(param, 2.0))

    def test_key_mapping_save_new_load_new_lora(self, new_model, tmp_path):
        # save and load the new model, should work without issues
        self.check_lora_load_no_warning(new_model, new_model, tmp_path)

    def test_key_mapping_save_old_load_old_lora(self, old_model, tmp_path):
        # save and load the old model, should work without issues
        self.check_lora_load_no_warning(old_model, old_model, tmp_path)

    def test_key_mapping_save_old_load_new_lora(self, old_model, new_model, tmp_path):
        # save the old model, load it into the new model, should work without issues (backwards compatibility)
        self.check_lora_load_no_warning(old_model, new_model, tmp_path)

    @pytest.mark.xfail(reason="Loading new checkpoints with old transformers is not supported.", strict=True)
    def test_key_mapping_save_new_load_old_lora(self, old_model, new_model, tmp_path):
        # save the new model, load it into the old model, should work without issues (forwards compatibility)
        self.check_lora_load_no_warning(new_model, old_model, tmp_path)

    def test_key_mapping_save_new_load_new_prefix_tuning(self, new_model, tmp_path):
        # save and load the new model, should work without issues
        self.check_prefix_tuning_load_no_warning(new_model, new_model, tmp_path)

    def test_key_mapping_save_old_load_old_prefix_tuning(self, old_model, tmp_path):
        # save and load the old model, should work without issues
        self.check_prefix_tuning_load_no_warning(old_model, old_model, tmp_path)

    def test_key_mapping_save_old_load_new_prefix_tuning(self, old_model, new_model, tmp_path):
        # save the old model, load it into the new model, should work without issues (backwards compatibility)
        self.check_prefix_tuning_load_no_warning(old_model, new_model, tmp_path)

    def test_key_mapping_save_new_load_old_prefix_tuning(self, old_model, new_model, tmp_path):
        # save the new model, load it into the old model, should work without issues (forwards compatibility)
        self.check_prefix_tuning_load_no_warning(new_model, old_model, tmp_path)

    def test_key_mapping_save_new_load_new_vblora(self, new_model, tmp_path):
        # save and load the new model, should work without issues
        self.check_vblora_load_no_warning(new_model, new_model, tmp_path)

    def test_key_mapping_save_old_load_old_vblora(self, old_model, tmp_path):
        # save and load the old model, should work without issues
        self.check_vblora_load_no_warning(old_model, old_model, tmp_path)

    def test_key_mapping_save_old_load_new_vblora(self, old_model, new_model, tmp_path):
        # save the old model, load it into the new model, should work without issues (backwards compatibility)
        self.check_vblora_load_no_warning(old_model, new_model, tmp_path)

    @pytest.mark.xfail(reason="Loading new checkpoints with old transformers is not supported.", strict=True)
    def test_key_mapping_save_new_load_old_vblora(self, old_model, new_model, tmp_path):
        # save the new model, load it into the old model, should work without issues (forwards compatibility)
        self.check_vblora_load_no_warning(new_model, old_model, tmp_path)


class TestWeightTying:
    """Test class to check the weight tying of adapters."""

    torch_device = infer_device()

    def get_lm_model(self, tie_weights=True, config_tie_word_embeddings=None):
        # Mimicking a LM with embed_tokens and lm_head layers
        # to test weight tying of adapters

        if config_tie_word_embeddings is None:
            config_tie_word_embeddings = tie_weights

        class MyModule(nn.Module):
            def __init__(self):
                super().__init__()

                self.embed_tokens = nn.Embedding(1000, 100)
                self.linear = nn.Linear(100, 100, bias=False)

            def forward(self, x):
                return self.linear(self.embed_tokens(x))

        class ModelConfig:
            def __init__(self, tie_word_embeddings):
                self.tie_word_embeddings = tie_word_embeddings

            def to_dict(self):
                return {"tie_word_embeddings": self.tie_word_embeddings}

        class CausalLM(nn.Module):
            if tie_weights:
                _tied_weights_keys = ["lm_head.weight"]

            def __init__(self):
                super().__init__()
                self.model = MyModule()
                self.config = ModelConfig(tie_word_embeddings=config_tie_word_embeddings)
                self.lm_head = nn.Linear(100, 1000, bias=False)

                if tie_weights:
                    self.lm_head.weight = self.model.embed_tokens.weight

            def prepare_inputs_for_generation(self):
                return

            def get_input_embeddings(self):
                return self.model.embed_tokens

            def forward(self, x):
                return self.lm_head(self.model(x))

        return CausalLM().eval().to(self.torch_device)

    def get_seq2seq_lm_model(self, tie_weights=True, config_tie_word_embeddings=None):
        # Mimicking a encoder-decoder LM with shared embeddings

        if config_tie_word_embeddings is None:
            config_tie_word_embeddings = tie_weights

        class Seq2SeqStack(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding(1000, 1000)
                self.linear = nn.Linear(1000, 1000, bias=False)

        class MySeq2SeqModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.shared = nn.Embedding(1000, 1000)
                self.encoder = Seq2SeqStack()
                self.decoder = Seq2SeqStack()

        class ModelConfig:
            def __init__(self, tie_word_embeddings):
                self.tie_word_embeddings = tie_word_embeddings

            def to_dict(self):
                return {"tie_word_embeddings": self.tie_word_embeddings}

        class Seq2SeqLM(nn.Module):
            if tie_weights:
                _tied_weights_keys = {
                    "model.encoder.embed_tokens.weight": "model.shared.weight",
                    "model.decoder.embed_tokens.weight": "model.shared.weight",
                    "lm_head.weight": "model.shared.weight",
                }

            def __init__(self):
                super().__init__()
                self.model = MySeq2SeqModule()
                self.config = ModelConfig(tie_word_embeddings=config_tie_word_embeddings)
                self.lm_head = nn.Linear(1000, 1000, bias=False)

                if tie_weights:
                    self.model.encoder.embed_tokens.weight = self.model.shared.weight
                    self.model.decoder.embed_tokens.weight = self.model.shared.weight
                    self.lm_head.weight = self.model.shared.weight

            def prepare_inputs_for_generation(self):
                return

            def get_input_embeddings(self):
                return self.model.shared

        return Seq2SeqLM().eval().to(self.torch_device)

    @pytest.mark.parametrize("modules_to_save", [["lm_head"], ["embed_tokens"], ["lm_head", "embed_tokens"]])
    def test_weight_tying_tied_model_lora(self, modules_to_save):
        # If weight tying is enabled and `embed_tokens`
        # is passed as a `modules_to_save`, it needs to be ensured
        # that lm_head is tied to the adapter added to `embed_tokens`

        model = self.get_lm_model()

        embed_token_config = LoraConfig(
            modules_to_save=modules_to_save,
            target_modules=["linear"],
            ensure_weight_tying=True,
        )

        model = get_peft_model(model, embed_token_config)

        assert isinstance(model.base_model.model.model.embed_tokens, ModulesToSaveWrapper)
        assert isinstance(model.base_model.model.lm_head, ModulesToSaveWrapper)

        # Validating that all model parameters are same
        embed_np = dict(model.base_model.model.model.embed_tokens.named_parameters())
        lm_head_np = dict(model.base_model.model.lm_head.named_parameters())

        for k in embed_np:
            assert torch.allclose(embed_np[k], lm_head_np[k])
            assert embed_np[k].data_ptr() == lm_head_np[k].data_ptr()

    @pytest.mark.parametrize(
        "modules_to_save,tie_weights",
        [
            (["lm_head"], True),
            (["lm_head"], False),
            (["embed_tokens"], True),
            (["embed_tokens"], False),
            (["embed_tokens", "lm_head"], True),
            (["embed_tokens", "lm_head"], False),
        ],
    )
    def test_alt_weight_tying_tied_model_lora(self, modules_to_save, tie_weights):
        model = self.get_lm_model(tie_weights=tie_weights)
        embed_token_config = LoraConfig(
            modules_to_save=modules_to_save,
            target_modules=["linear"],
            ensure_weight_tying=not tie_weights,
        )

        if tie_weights:
            wrn_msg = "`ensure_weight_tying` is not set to True"
        else:
            wrn_msg = "no tied modules were found in the model"

        with pytest.warns(UserWarning, match=wrn_msg):
            model = get_peft_model(model, embed_token_config)

        if modules_to_save == ["embed_tokens"]:
            assert isinstance(model.base_model.model.model.embed_tokens, ModulesToSaveWrapper)
            assert isinstance(model.base_model.model.lm_head, torch.nn.modules.linear.Linear)
        elif modules_to_save == ["lm_head"]:
            assert isinstance(model.base_model.model.model.embed_tokens, torch.nn.modules.Embedding)
            assert isinstance(model.base_model.model.lm_head, ModulesToSaveWrapper)
        elif modules_to_save == ["embed_tokens", "lm_head"]:
            assert isinstance(model.base_model.model.model.embed_tokens, ModulesToSaveWrapper)
            assert isinstance(model.base_model.model.lm_head, ModulesToSaveWrapper)
        else:
            raise NotImplementedError("Layer type {layer} is not supported for this test")

    def test_weight_tying_tied_model_no_embed_lora(self):
        model = self.get_lm_model()
        embed_token_config = LoraConfig(
            target_modules=["linear"],
            ensure_weight_tying=True,
        )

        with pytest.warns(UserWarning, match="no tied modules are added"):
            model = get_peft_model(model, embed_token_config)

        assert isinstance(model.base_model.model.model.embed_tokens, torch.nn.modules.Embedding)
        assert isinstance(model.base_model.model.lm_head, torch.nn.modules.linear.Linear)

        # Validating that all model parameters are same
        embed_np = dict(model.base_model.model.model.embed_tokens.named_parameters())
        lm_head_np = dict(model.base_model.model.lm_head.named_parameters())

        for k in embed_np:
            assert torch.allclose(embed_np[k], lm_head_np[k])
            assert embed_np[k] is lm_head_np[k]

    def test_weight_tying_tied_model_lokr(self):
        model = self.get_lm_model()

        embed_token_config = LoKrConfig(modules_to_save=["embed_tokens"], target_modules=["linear"])

        with pytest.warns(UserWarning, match="no implementation exists to tie the adapters"):
            model = get_peft_model(model, embed_token_config)

        assert isinstance(model.base_model.model.model.embed_tokens, ModulesToSaveWrapper), (
            "Embed tokens is not added in Modules to Save"
        )
        assert isinstance(model.base_model.model.lm_head, torch.nn.modules.linear.Linear)

    @pytest.mark.parametrize("target_modules", [["lm_head"], ["embed_tokens"], ["lm_head", "embed_tokens"]])
    def test_weight_tying_tied_model_target_modules_lora(self, target_modules):
        # Same as `test_weight_tying_tied_model_lora` but the tied module is passed
        # in `target_modules` instead of `modules_to_save`.
        model = self.get_lm_model()

        embed_token_config = LoraConfig(
            target_modules=["linear"] + target_modules,
            ensure_weight_tying=True,
        )

        model = get_peft_model(model, embed_token_config)

        assert isinstance(model.base_model.model.model.embed_tokens, LoraLayer)
        assert isinstance(model.base_model.model.lm_head, LoraLayer)

        # Since embed_tokens and lm_head weights are transpose of each other
        # lm_head lora_A == embed_tokens lora_B
        adapter_name = "default"

        embed_lora_A = model.base_model.model.model.embed_tokens.lora_embedding_A[adapter_name]
        embed_lora_B = model.base_model.model.model.embed_tokens.lora_embedding_B[adapter_name]

        lm_lora_A = model.base_model.model.lm_head.lora_A[adapter_name].weight
        lm_lora_B = model.base_model.model.lm_head.lora_B[adapter_name].weight

        assert torch.allclose(embed_lora_A, lm_lora_B.T)
        assert torch.allclose(embed_lora_B, lm_lora_A.T)
        assert embed_lora_A.data_ptr() == lm_lora_B.data_ptr()
        assert embed_lora_B.data_ptr() == lm_lora_A.data_ptr()

    def get_tied_model(self, dtype=torch.float32):
        # tiny OPT model whose lm_head is tied to embed_tokens
        model_id = "peft-internal-testing/tiny-random-OPTForCausalLM"
        with hub_online_once(model_id):
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
        return model.to(self.torch_device).eval()

    def get_lora_tied_pairs(self, model, adapter_name="default"):
        emb = model.get_input_embeddings()
        head = model.base_model.model.lm_head
        return [
            (emb.lora_embedding_A[adapter_name], head.lora_B[adapter_name].weight),
            (emb.lora_embedding_B[adapter_name], head.lora_A[adapter_name].weight),
        ]

    def assert_lora_tied(self, model, dtype, adapter_name="default"):
        for source, target in self.get_lora_tied_pairs(model, adapter_name):
            assert source.data_ptr() == target.data_ptr()
            assert source.dtype == target.dtype == dtype
            torch.testing.assert_close(source.t(), target, rtol=0, atol=0)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("autocast_adapter_dtype", [True, False])
    def test_weight_tying_lora_survives_adapter_dtype_cast(self, dtype, autocast_adapter_dtype):
        # Upcasting the adapter weights of a float16/bfloat16 model must not untie the lm_head LoRA weights from the
        # embedding LoRA weights, see #3929
        model = self.get_tied_model(dtype)
        config = LoraConfig(
            target_modules=["embed_tokens", "lm_head"], ensure_weight_tying=True, init_lora_weights=False
        )
        model = get_peft_model(model, config, autocast_adapter_dtype=autocast_adapter_dtype)
        expected_dtype = torch.float32 if autocast_adapter_dtype else dtype
        self.assert_lora_tied(model, expected_dtype)

        # the weights stay tied during training
        model.train()
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
        input_ids = torch.arange(10, device=self.torch_device).view(1, -1)
        model(input_ids=input_ids, labels=input_ids).loss.backward()
        optimizer.step()
        self.assert_lora_tied(model, expected_dtype)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("low_cpu_mem_usage", [False, True])
    def test_weight_tying_lora_save_load(self, tmp_path, recwarn, dtype, low_cpu_mem_usage):
        config = LoraConfig(
            target_modules=["embed_tokens", "lm_head"], ensure_weight_tying=True, init_lora_weights=False
        )
        model = get_peft_model(self.get_tied_model(dtype), config)
        input_ids = torch.arange(10, device=self.torch_device).view(1, -1)
        with torch.inference_mode():
            logits = model(input_ids).logits
        model.save_pretrained(tmp_path)

        loaded = PeftModel.from_pretrained(
            self.get_tied_model(dtype), tmp_path, is_trainable=True, low_cpu_mem_usage=low_cpu_mem_usage
        )
        assert not any("diverged" in str(w.message) for w in recwarn)
        self.assert_lora_tied(loaded, torch.float32)
        with torch.inference_mode():
            logits_loaded = loaded(input_ids).logits
        torch.testing.assert_close(logits_loaded, logits)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("low_cpu_mem_usage", [False, True])
    def test_weight_tying_lora_load_diverged_checkpoint(self, tmp_path, dtype, low_cpu_mem_usage):
        # The old bug only untied the LoRA weights when upcasting adapters on an fp16 or bf16 base model.
        # The normal, still-tied fp32 checkpoint is covered by test_weight_tying_lora_save_load.
        config = LoraConfig(
            target_modules=["embed_tokens", "lm_head"], ensure_weight_tying=True, init_lora_weights=False
        )
        model = get_peft_model(self.get_tied_model(dtype), config)
        head = model.base_model.model.lm_head
        # Simulate separate optimizer updates to the accidentally untied head weights.
        for lora_layer in (head.lora_A["default"], head.lora_B["default"]):
            weight = lora_layer.weight.detach().clone()
            lora_layer.weight = nn.Parameter(weight + 0.125)
        expected_pairs = self.get_lora_tied_pairs(model)

        input_ids = torch.arange(10, device=self.torch_device).view(1, -1)
        if not low_cpu_mem_usage:
            with torch.inference_mode():
                logits = model(input_ids).logits
        model.save_pretrained(tmp_path)

        with pytest.warns(UserWarning, match="have diverged"):
            loaded = PeftModel.from_pretrained(
                self.get_tied_model(dtype), tmp_path, is_trainable=True, low_cpu_mem_usage=low_cpu_mem_usage
            )
        # Low-memory loading rounds through the base dtype before the adapters are upcast again.
        checkpoint_dtype = dtype if low_cpu_mem_usage else torch.float32
        for (expected_source, expected_target), (source, target) in zip(
            expected_pairs, self.get_lora_tied_pairs(loaded), strict=True
        ):
            assert source.data_ptr() != target.data_ptr()
            assert not torch.allclose(source.t(), target)
            torch.testing.assert_close(source, expected_source.to(checkpoint_dtype).float(), rtol=0, atol=0)
            torch.testing.assert_close(target, expected_target.to(checkpoint_dtype).float(), rtol=0, atol=0)

        if not low_cpu_mem_usage:
            with torch.inference_mode():
                logits_loaded = loaded(input_ids).logits
            torch.testing.assert_close(logits_loaded, logits)

    @pytest.mark.parametrize("init_lora_weights", ["pissa", "pissa_niter_2", "olora", "orthogonal", "mica"])
    def test_weight_tying_lora_incompatible_init_raises(self, init_lora_weights):
        # These initializations replace the tied LoRA weights (and some also the tied base weight) of lm_head
        model = self.get_tied_model()
        config = LoraConfig(
            target_modules=["embed_tokens", "lm_head"], ensure_weight_tying=True, init_lora_weights=init_lora_weights
        )
        msg = f"init_lora_weights='{init_lora_weights}' is not supported with ensure_weight_tying=True"
        with pytest.raises(ValueError, match=re.escape(msg)):
            get_peft_model(model, config)

    @pytest.mark.parametrize("init_lora_weights", [True, False, "gaussian", "nora"])
    def test_weight_tying_lora_compatible_init(self, init_lora_weights):
        model = self.get_tied_model()
        config = LoraConfig(
            target_modules=["embed_tokens", "lm_head"], ensure_weight_tying=True, init_lora_weights=init_lora_weights
        )
        model = get_peft_model(model, config)
        self.assert_lora_tied(model, torch.float32)

    @pytest.mark.parametrize("target_modules", [".*embed_tokens$", ".*lm_head$", ".*(embed_tokens|lm_head)$"])
    def test_weight_tying_tied_model_target_modules_str_lora(self, target_modules):
        # Same as `test_weight_tying_tied_model_target_modules_lora` but the tied module
        # are passed as str
        model = self.get_lm_model()

        embed_token_config = LoraConfig(
            target_modules=target_modules,
            ensure_weight_tying=True,
        )

        model = get_peft_model(model, embed_token_config)

        assert isinstance(model.base_model.model.model.embed_tokens, LoraLayer)
        assert isinstance(model.base_model.model.lm_head, LoraLayer)

        # Since embed_tokens and lm_head weights are transpose of each other
        # lm_head lora_A == embed_tokens lora_B
        adapter_name = "default"

        embed_lora_A = model.base_model.model.model.embed_tokens.lora_embedding_A[adapter_name]
        embed_lora_B = model.base_model.model.model.embed_tokens.lora_embedding_B[adapter_name]

        lm_lora_A = model.base_model.model.lm_head.lora_A[adapter_name].weight
        lm_lora_B = model.base_model.model.lm_head.lora_B[adapter_name].weight

        assert torch.allclose(embed_lora_A, lm_lora_B.T)
        assert torch.allclose(embed_lora_B, lm_lora_A.T)
        assert embed_lora_A.data_ptr() == lm_lora_B.data_ptr()
        assert embed_lora_B.data_ptr() == lm_lora_A.data_ptr()

    @pytest.mark.parametrize("target_modules", ["all-linear"])
    def test_weight_tying_tied_model_target_modules_all_linear_lora(self, target_modules):
        # Passing just the all-linear as target_modules
        model = self.get_lm_model()

        embed_token_config = LoraConfig(
            target_modules=target_modules,
            ensure_weight_tying=True,
        )

        model = get_peft_model(model, embed_token_config)

        assert isinstance(model.base_model.model.model.linear, LoraLayer)
        assert isinstance(model.base_model.model.model.embed_tokens, torch.nn.modules.Embedding)

    @pytest.mark.parametrize(
        "target_modules,tie_weights",
        [
            (["lm_head"], True),
            (["lm_head"], False),
            (["embed_tokens"], True),
            (["embed_tokens"], False),
            (["embed_tokens", "lm_head"], True),
            (["embed_tokens", "lm_head"], False),
        ],
    )
    def test_alt_weight_tying_tied_model_target_modules_lora(self, target_modules, tie_weights):
        # When model weights are not tied, ensure a warning is raised even if
        # the tied module name is present in `target_modules`.
        model = self.get_lm_model(tie_weights=tie_weights)
        embed_token_config = LoraConfig(
            target_modules=["linear"] + target_modules,
            ensure_weight_tying=not tie_weights,
        )

        if tie_weights:
            wrn_msg = "`ensure_weight_tying` is not set to True"
        else:
            wrn_msg = "no tied modules were found in the model"

        with pytest.warns(UserWarning, match=wrn_msg):
            model = get_peft_model(model, embed_token_config)

        if target_modules == ["embed_tokens"]:
            assert isinstance(model.base_model.model.model.embed_tokens, LoraLayer)
            assert isinstance(model.base_model.model.lm_head, torch.nn.modules.linear.Linear)
        elif target_modules == ["lm_head"]:
            assert isinstance(model.base_model.model.model.embed_tokens, torch.nn.modules.Embedding)
            assert isinstance(model.base_model.model.lm_head, LoraLayer)
        elif target_modules == ["embed_tokens", "lm_head"]:
            assert isinstance(model.base_model.model.model.embed_tokens, LoraLayer)
            assert isinstance(model.base_model.model.lm_head, LoraLayer)

            adapter_name = "default"

            embed_lora_A = model.base_model.model.model.embed_tokens.lora_embedding_A[adapter_name]
            embed_lora_B = model.base_model.model.model.embed_tokens.lora_embedding_B[adapter_name]

            lm_lora_A = model.base_model.model.lm_head.lora_A[adapter_name].weight
            lm_lora_B = model.base_model.model.lm_head.lora_B[adapter_name].weight

            assert embed_lora_A.data_ptr() != lm_lora_B.data_ptr()
            assert embed_lora_B.data_ptr() != lm_lora_A.data_ptr()
        else:
            raise NotImplementedError("Layer type {layer} is not supported for this test")

    def test_weight_tying_tied_model_target_modules_lokr(self):
        model = self.get_lm_model()

        embed_token_config = LoKrConfig(target_modules=["linear", "lm_head"])

        with pytest.warns(UserWarning, match="no implementation exists to tie the adapters"):
            model = get_peft_model(model, embed_token_config)

        assert isinstance(model.base_model.model.model.embed_tokens, torch.nn.modules.Embedding)
        assert isinstance(model.base_model.model.lm_head, LoKrLayer)

    @pytest.mark.parametrize("modules_to_save", [["lm_head"], ["embed_tokens"], ["lm_head", "embed_tokens"]])
    def test_weight_tying_enc_dec_modules_to_save_lora(self, modules_to_save):
        model = self.get_seq2seq_lm_model()
        embed_token_config = LoraConfig(
            modules_to_save=modules_to_save,
            target_modules=["linear"],
            ensure_weight_tying=True,
        )

        model = get_peft_model(model, embed_token_config)

        assert isinstance(model.base_model.model.model.shared, ModulesToSaveWrapper)
        assert isinstance(model.base_model.model.model.encoder.embed_tokens, ModulesToSaveWrapper)
        assert isinstance(model.base_model.model.model.decoder.embed_tokens, ModulesToSaveWrapper)
        assert isinstance(model.base_model.model.lm_head, ModulesToSaveWrapper)

        shared_np = dict(model.base_model.model.model.shared.named_parameters())
        lm_head_np = dict(model.base_model.model.lm_head.named_parameters())

        for k in shared_np:
            assert torch.allclose(shared_np[k], lm_head_np[k])
            assert shared_np[k].data_ptr() == lm_head_np[k].data_ptr()

    @pytest.mark.parametrize("target_modules", [["lm_head"], ["embed_tokens"], ["lm_head", "embed_tokens"]])
    def test_weight_tying_enc_dec_target_modules_lora(self, target_modules):
        model = self.get_seq2seq_lm_model()
        embed_token_config = LoraConfig(
            target_modules=["linear"] + target_modules,
            ensure_weight_tying=True,
        )

        model = get_peft_model(model, embed_token_config)

        assert isinstance(model.base_model.model.model.shared, LoraLayer)
        assert isinstance(model.base_model.model.model.encoder.embed_tokens, LoraLayer)
        assert isinstance(model.base_model.model.model.decoder.embed_tokens, LoraLayer)
        assert isinstance(model.base_model.model.lm_head, LoraLayer)

        adapter_name = "default"

        shared_lora_A = model.base_model.model.model.shared.lora_embedding_A[adapter_name]
        shared_lora_B = model.base_model.model.model.shared.lora_embedding_B[adapter_name]

        lm_lora_A = model.base_model.model.lm_head.lora_A[adapter_name].weight
        lm_lora_B = model.base_model.model.lm_head.lora_B[adapter_name].weight

        assert torch.allclose(shared_lora_A, lm_lora_B.T)
        assert torch.allclose(shared_lora_B, lm_lora_A.T)
        assert shared_lora_A.data_ptr() == lm_lora_B.data_ptr()
        assert shared_lora_B.data_ptr() == lm_lora_A.data_ptr()

    @pytest.mark.parametrize("target_modules", [["linear"], ["encoder.linear"], ["decoder.linear"]])
    def test_weight_tying_enc_dec_no_tied_module_targeted_warns(self, target_modules):
        model = self.get_seq2seq_lm_model()
        embed_token_config = LoraConfig(
            target_modules=target_modules,
            ensure_weight_tying=True,
        )

        with pytest.warns(UserWarning, match="no tied modules are added"):
            model = get_peft_model(model, embed_token_config)

        assert isinstance(model.base_model.model.model.shared, torch.nn.modules.sparse.Embedding)
        assert isinstance(model.base_model.model.model.encoder.embed_tokens, torch.nn.modules.sparse.Embedding)
        assert isinstance(model.base_model.model.model.decoder.embed_tokens, torch.nn.modules.sparse.Embedding)
        assert isinstance(model.base_model.model.lm_head, torch.nn.modules.linear.Linear)

    @pytest.mark.parametrize("modules_to_save", [["lm_head"], ["embed_tokens"], ["lm_head", "embed_tokens"]])
    def test_ensure_weight_tying_not_tying_when_model_config_tie_false(self, modules_to_save):
        # When tie_word_embeddings=False, ensure_weight_tying=True should not tie weights.
        # Regression test for issue #2944
        model = self.get_lm_model(tie_weights=True, config_tie_word_embeddings=False)
        config = LoraConfig(
            modules_to_save=modules_to_save,
            target_modules=["linear"],
            ensure_weight_tying=True,
        )

        with pytest.warns(UserWarning, match="no tied modules were found in the model"):
            model = get_peft_model(model, config)

        if "embed_tokens" in modules_to_save:
            assert isinstance(model.base_model.model.model.embed_tokens, ModulesToSaveWrapper)
        else:
            assert isinstance(model.base_model.model.model.embed_tokens, torch.nn.modules.Embedding)

        if "lm_head" in modules_to_save:
            assert isinstance(model.base_model.model.lm_head, ModulesToSaveWrapper)
        else:
            assert isinstance(model.base_model.model.lm_head, torch.nn.modules.linear.Linear)

        assert (
            model.base_model.model.model.embed_tokens.weight.data_ptr()
            != model.base_model.model.lm_head.weight.data_ptr()
        )

    @pytest.mark.parametrize("target_modules", [["lm_head"], ["embed_tokens"], ["lm_head", "embed_tokens"]])
    def test_ensure_weight_tying_not_tying_when_model_config_tie_false_target_modules(self, target_modules):
        # When tie_word_embeddings=False, ensure_weight_tying=True should not tie weights.
        # Regression test for issue #2944
        model = self.get_lm_model(tie_weights=True, config_tie_word_embeddings=False)
        config = LoraConfig(
            target_modules=["linear"] + target_modules,
            ensure_weight_tying=True,
        )

        with pytest.warns(UserWarning, match="no tied modules were found in the model"):
            model = get_peft_model(model, config)

        if "embed_tokens" in target_modules:
            assert isinstance(model.base_model.model.model.embed_tokens, LoraLayer)
        else:
            assert isinstance(model.base_model.model.model.embed_tokens, torch.nn.modules.Embedding)

        if "lm_head" in target_modules:
            assert isinstance(model.base_model.model.lm_head, LoraLayer)
        else:
            assert isinstance(model.base_model.model.lm_head, torch.nn.modules.linear.Linear)

        if set(target_modules) == {"embed_tokens", "lm_head"}:
            adapter_name = "default"
            embed_lora_A = model.base_model.model.model.embed_tokens.lora_embedding_A[adapter_name]
            embed_lora_B = model.base_model.model.model.embed_tokens.lora_embedding_B[adapter_name]
            lm_lora_A = model.base_model.model.lm_head.lora_A[adapter_name].weight
            lm_lora_B = model.base_model.model.lm_head.lora_B[adapter_name].weight
            assert embed_lora_A.data_ptr() != lm_lora_B.data_ptr()
            assert embed_lora_B.data_ptr() != lm_lora_A.data_ptr()

    @pytest.mark.xfail(reason="Tied weights don't correctly handle merging yet", strict=True)
    @pytest.mark.parametrize(
        "target_modules",
        [["lm_head"], ["embed_tokens"], ["lm_head", "embed_tokens"], ["lm_head", "embed_tokens", "linear"]],
    )
    @pytest.mark.parametrize("ensure_weight_tying", [False, True])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("autocast_adapter_dtype", [True, False])
    def test_weight_tying_merge(self, target_modules, ensure_weight_tying, dtype, autocast_adapter_dtype):
        # Ensure that merging tied weights works as expected, most notably not merging into the same weight
        # twice. Explicitly test dtypes because dtype casting may untie the LoRA weights.
        model = self.get_lm_model().to(dtype)
        x = torch.arange(10).view(1, -1)
        with torch.inference_mode():
            output_base = model(x)

        config = LoraConfig(
            target_modules=target_modules,
            ensure_weight_tying=ensure_weight_tying,
            init_lora_weights=False,
        )

        model = get_peft_model(model, config, autocast_adapter_dtype=autocast_adapter_dtype)
        # sanity check
        if ensure_weight_tying or "embed_tokens" in target_modules:
            assert isinstance(model.base_model.model.model.embed_tokens, LoraLayer)
        if ensure_weight_tying or "lm_head" in target_modules:
            assert isinstance(model.base_model.model.lm_head, LoraLayer)

        with torch.inference_mode():
            output_before = model(x)
        # sanity check
        atol = rtol = {torch.float32: 1e-6, torch.float16: 1e-3, torch.bfloat16: 1e-2}[dtype]
        assert not torch.allclose(output_before, output_base, atol=atol, rtol=rtol)

        model.merge_adapter()
        with torch.inference_mode():
            output_merged = model(x)

        model.unmerge_adapter()
        with torch.inference_mode():
            output_unmerged = model(x)

        unloaded = model.merge_and_unload()
        with torch.inference_mode():
            output_unloaded = unloaded(x)

        assert torch.allclose(output_before, output_merged, atol=atol, rtol=rtol)
        assert torch.allclose(output_before, output_unmerged, atol=atol, rtol=rtol)
        assert torch.allclose(output_before, output_unloaded, atol=atol, rtol=rtol)


class TestTinyLoraInitialization:
    """Regression tests for the model-level `_target_key_to_idx` cache used to compute `weight_tying` groups."""

    def get_mlp(self):
        class MLP(nn.Module):
            def __init__(self, bias=True):
                super().__init__()
                self.lin0 = nn.Linear(10, 10, bias=bias)
                self.lin1 = nn.Linear(10, 10, bias=bias)
                self.lin2 = nn.Linear(10, 10, bias=bias)
                self.lin3 = nn.Linear(10, 10, bias=bias)
                self.relu = nn.ReLU()
                self.sm = nn.LogSoftmax(dim=-1)

            def forward(self, X):
                X = self.lin0(X)
                X = self.relu(X)
                X = self.lin1(X)
                X = self.relu(X)
                X = self.lin2(X)
                X = self.relu(X)
                X = self.lin3(X)
                X = self.sm(X)
                return X

        torch.manual_seed(0)
        return MLP()

    def test_second_adapter_overlapping_target_modules_matches_fresh_control(self):
        """Adding a 2nd adapter whose target_modules overlap with (but differ from) a prior adapter's must not reuse
        the first adapter's stale layer-index mapping to compute the `weight_tying` groups.

        This is a regression test for a bug in `TinyLoraModel._create_and_replace` where the model-level mapping from
        module key to layer index (used to derive the number of `weight_tying` groups) was only rebuilt when the
        current module's key was missing from the existing mapping, instead of whenever a new adapter's injection cycle
        starts. Because `PeftModel.add_adapter` calls `inject_adapter` directly (bypassing `_pre_injection_hook`), a
        second adapter whose target_modules overlapped with the first adapter's kept reusing the first adapter's
        mapping (wrong layer index and module count) for any overlapping module, which silently corrupted the
        `weight_tying` group assignment with no error or warning.
        """
        # First adapter targets all 4 linear layers. This seeds the model-level layer-index cache that must not
        # leak into the second adapter's group computation below.
        mlp = self.get_mlp()
        config_default = TinyLoraConfig(target_modules=["lin0", "lin1", "lin2", "lin3"], r=2, u=4, weight_tying=0.0)
        model = get_peft_model(mlp, config_default)

        # Second adapter targets a different (strict subset) but overlapping set of modules, with partial
        # weight_tying, so lin1 and lin2 are expected to share a single trainable v (1 group, not 2).
        config_b = TinyLoraConfig(target_modules=["lin1", "lin2"], r=2, u=4, weight_tying=1 / 3)
        model.add_adapter("b", config_b)

        # Control: a freshly built model with ONLY the second adapter's config, so nothing precedes it.
        mlp_control = self.get_mlp()
        model_control = get_peft_model(mlp_control, config_b, adapter_name="b")

        b_groups = model.tinylora_v["b"]
        control_groups = model_control.tinylora_v["b"]

        # Both should resolve to exactly 1 group (full tying between the 2 targeted modules) with u=4 parameters.
        assert len(control_groups) == 1
        assert sum(p.numel() for p in control_groups.values()) == 4
        assert len(b_groups) == len(control_groups)
        assert sum(p.numel() for p in b_groups.values()) == sum(p.numel() for p in control_groups.values())

        # lin1 and lin2 must share the exact same trainable vector (full tying), matching the control model.
        lin1 = model.base_model.model.lin1
        lin2 = model.base_model.model.lin2
        lin1_v = lin1.tinylora_v["b"][lin1._tinylora_v_key["b"]]
        lin2_v = lin2.tinylora_v["b"][lin2._tinylora_v_key["b"]]
        assert lin1_v.data_ptr() == lin2_v.data_ptr()

        control_lin1 = model_control.base_model.model.lin1
        control_lin2 = model_control.base_model.model.lin2
        control_lin1_v = control_lin1.tinylora_v["b"][control_lin1._tinylora_v_key["b"]]
        control_lin2_v = control_lin2.tinylora_v["b"][control_lin2._tinylora_v_key["b"]]
        assert control_lin1_v.data_ptr() == control_lin2_v.data_ptr()

    def test_second_adapter_overlapping_target_modules_after_delete_and_readd(self):
        """Deleting an adapter and re-adding one with the same name but different target_modules must also rebuild
        the layer-index mapping instead of reusing the stale one left behind by the deleted adapter.
        """
        mlp = self.get_mlp()
        config_default = TinyLoraConfig(target_modules=["lin0", "lin1", "lin2", "lin3"], r=2, u=4, weight_tying=0.0)
        model = get_peft_model(mlp, config_default)

        config_b1 = TinyLoraConfig(target_modules=["lin0", "lin1", "lin2", "lin3"], r=2, u=4, weight_tying=0.0)
        model.add_adapter("b", config_b1)
        model.delete_adapter("b")

        config_b2 = TinyLoraConfig(target_modules=["lin1", "lin2"], r=2, u=4, weight_tying=1 / 3)
        model.add_adapter("b", config_b2)

        mlp_control = self.get_mlp()
        model_control = get_peft_model(mlp_control, config_b2, adapter_name="b")

        assert len(model.tinylora_v["b"]) == len(model_control.tinylora_v["b"]) == 1


class TestAdapterNameCollisionFiltering:
    # Bug-fix test for https://github.com/huggingface/peft/issues/3584: the adapter-name filter used to
    # match by raw string containment, so an adapter whose NAME equals a base-model module path segment
    # (e.g. an adapter called "mlp" while a submodule is literally named "mlp") silently dropped the
    # saved adapter's own tensors. The filter now matches by tuner-slot position.

    @pytest.fixture
    def mlp_net(self):
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin0 = nn.Linear(32, 32)
                self.mlp = nn.Linear(32, 32)

        return Net()

    def test_partial_collision_saves_all_default_tensors(self, mlp_net):
        # The "default" adapter targets both `lin0` and `mlp`. A second adapter is named "mlp" -- the same
        # string as the submodule. The containment filter used to drop every key containing ".mlp."; after
        # the fix all default keys are kept.
        torch.manual_seed(0)
        model = get_peft_model(
            mlp_net,
            LoraConfig(r=4, lora_alpha=8, target_modules=["lin0", "mlp"], lora_dropout=0.0),
        )
        model.add_adapter("mlp", LoraConfig(r=4, lora_alpha=8, target_modules=["lin0"], lora_dropout=0.0))

        state_dict = get_peft_model_state_dict(model, adapter_name="default")
        assert set(state_dict.keys()) == {
            "base_model.model.lin0.lora_A.weight",
            "base_model.model.lin0.lora_B.weight",
            "base_model.model.mlp.lora_A.weight",
            "base_model.model.mlp.lora_B.weight",
        }

    def test_full_collision_keeps_default_tensors(self, mlp_net):
        # The "default" adapter targets ONLY `mlp` while the second adapter is named "mlp": every default
        # key collided, so the checkpoint was written empty. After the fix the keys survive.
        torch.manual_seed(0)
        model = get_peft_model(
            mlp_net,
            LoraConfig(r=4, lora_alpha=8, target_modules=["mlp"], lora_dropout=0.0),
        )
        model.add_adapter("mlp", LoraConfig(r=4, lora_alpha=8, target_modules=["lin0"], lora_dropout=0.0))

        state_dict = get_peft_model_state_dict(model, adapter_name="default")
        assert set(state_dict.keys()) == {
            "base_model.model.mlp.lora_A.weight",
            "base_model.model.mlp.lora_B.weight",
        }

    def test_colliding_name_first_adapter_selects_right_keys(self, mlp_net):
        # Reversed order: the FIRST adapter is named "mlp", the second is "default". Selecting "mlp" must
        # return the mlp adapter's own weights (not default's), and vice versa. Non-zero init makes the
        # two adapters' weights distinct so a mix-up would fail.
        torch.manual_seed(0)
        model = get_peft_model(
            mlp_net,
            LoraConfig(r=4, lora_alpha=8, target_modules=["lin0", "mlp"], lora_dropout=0.0, init_lora_weights=False),
            adapter_name="mlp",
        )
        model.add_adapter(
            "default",
            LoraConfig(r=4, lora_alpha=8, target_modules=["lin0", "mlp"], lora_dropout=0.0, init_lora_weights=False),
        )

        for name in ("mlp", "default"):
            state_dict = get_peft_model_state_dict(model, adapter_name=name)
            assert set(state_dict.keys()) == {
                "base_model.model.lin0.lora_A.weight",
                "base_model.model.lin0.lora_B.weight",
                "base_model.model.mlp.lora_A.weight",
                "base_model.model.mlp.lora_B.weight",
            }
            for key in state_dict:
                module_name = key.rpartition(".")[0]
                weight = model.get_submodule(module_name)[name].weight
                assert torch.equal(state_dict[key], weight)

    def test_save_load_round_trip_with_colliding_adapter_name(self, mlp_net, tmp_path):
        # End-to-end: save the default adapter, reload it on a fresh model, and assert the saved weights
        # survive the round trip. Non-zero init keeps the check meaningful (B is not trivially zero).
        torch.manual_seed(0)
        model = get_peft_model(
            mlp_net,
            LoraConfig(r=4, lora_alpha=8, target_modules=["lin0", "mlp"], lora_dropout=0.0, init_lora_weights=False),
        )
        model.add_adapter(
            "mlp",
            LoraConfig(r=4, lora_alpha=8, target_modules=["lin0"], lora_dropout=0.0, init_lora_weights=False),
        )

        before = {n: p.detach().clone() for n, p in get_peft_model_state_dict(model, adapter_name="default").items()}
        model.save_pretrained(str(tmp_path), selected_adapters=["default"])

        reloaded = PeftModel.from_pretrained(type(mlp_net)(), str(tmp_path), adapter_name="default")
        after = {n: p.detach().clone() for n, p in get_peft_model_state_dict(reloaded, adapter_name="default").items()}
        assert set(after) == set(before)
        for k in before:
            assert torch.equal(before[k], after[k]), f"weight for {k} changed across save/load"

    def test_real_second_adapter_is_still_filtered(self, mlp_net):
        # The fix must not regress the original behaviour: a real second adapter that shares no name with
        # any module path segment must still be filtered out when saving only the default adapter.
        torch.manual_seed(0)
        model = get_peft_model(
            mlp_net,
            LoraConfig(r=4, lora_alpha=8, target_modules=["lin0", "mlp"], lora_dropout=0.0),
        )
        model.add_adapter("foo", LoraConfig(r=4, lora_alpha=8, target_modules=["lin0"], lora_dropout=0.0))

        # The raw state contains both adapters — the filtered view for "default" must not leak "foo".
        assert any("foo" in k for k in model.state_dict().keys())
        state_dict = get_peft_model_state_dict(model, adapter_name="default")
        assert set(state_dict.keys()) == {
            "base_model.model.lin0.lora_A.weight",
            "base_model.model.lin0.lora_B.weight",
            "base_model.model.mlp.lora_A.weight",
            "base_model.model.mlp.lora_B.weight",
        }
        # Value attribution: every returned weight must be default's, not foo's.
        for key in state_dict:
            module_name = key.rpartition(".")[0]
            weight = model.get_submodule(module_name)["default"].weight
            assert torch.equal(state_dict[key], weight)

    def test_adapter_named_like_tuner_attribute(self, mlp_net):
        # Adapter literally named "lora_A": the segment after the `lora_A` tuner prefix is the
        # adapter name here, not a module path. Selecting "default" must keep default's keys and
        # selecting "lora_A" must return only its own. Non-zero init keeps the value check below
        # meaningful.
        torch.manual_seed(0)
        model = get_peft_model(
            mlp_net,
            LoraConfig(r=4, lora_alpha=8, target_modules=["lin0", "mlp"], lora_dropout=0.0, init_lora_weights=False),
        )
        model.add_adapter(
            "lora_A",
            LoraConfig(r=4, lora_alpha=8, target_modules=["lin0"], lora_dropout=0.0, init_lora_weights=False),
        )

        default_state_dict = get_peft_model_state_dict(model, adapter_name="default")
        assert set(default_state_dict.keys()) == {
            "base_model.model.lin0.lora_A.weight",
            "base_model.model.lin0.lora_B.weight",
            "base_model.model.mlp.lora_A.weight",
            "base_model.model.mlp.lora_B.weight",
        }
        lora_a_state_dict = get_peft_model_state_dict(model, adapter_name="lora_A")
        assert set(lora_a_state_dict.keys()) == {
            "base_model.model.lin0.lora_A.weight",
            "base_model.model.lin0.lora_B.weight",
        }
        # Value attribution: every returned weight must be the "lora_A" adapter's, not default's.
        for key in lora_a_state_dict:
            module_name = key.rpartition(".")[0]
            weight = model.get_submodule(module_name)["lora_A"].weight
            assert torch.equal(lora_a_state_dict[key], weight)


class TestActivationSteeringInitialization:
    @pytest.fixture
    def model(self):
        block = nn.Sequential()
        block.add_module("down_proj", nn.Linear(3, 2, bias=False))
        model = nn.Sequential()
        model.add_module("block", block)
        return model

    def get_config(self, **kwargs):
        spec = {"indices": [0], "init_val": -1.0}
        spec.update(kwargs)
        return ActivationSteeringConfig(steering_pattern={"block.down_proj": spec})

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"indices": []},
            {"indices": [0, 0]},
            {"indices": [-1]},
            {"init_val": float("nan")},
            {"indices": [0, 1], "init_val": [1.0]},
            {"dose": 1.0},
        ],
    )
    def test_invalid_steering_configuration_raises(self, kwargs):
        with pytest.raises(ValueError):
            self.get_config(**kwargs)

    def test_missing_targets_raise(self):
        with pytest.raises(ValueError, match="Specify `target_modules`"):
            ActivationSteeringConfig()

    def test_invalid_dose_unit_raises(self):
        with pytest.raises(ValueError, match="dose_unit"):
            ActivationSteeringConfig(target_modules=["down_proj"], dose_unit="residual")

    def test_steering_pattern_is_the_only_target(self, model):
        config = self.get_config()
        assert config.target_modules is None
        model = get_peft_model(model, config)
        assert model.base_model.targeted_module_names == ["block.down_proj"]
        # target_modules stays unset, so the saved config has the steering pattern as its only targets.
        assert model.peft_config["default"].target_modules is None

    @pytest.mark.parametrize(
        "kwargs", [{"target_modules": ["down_proj"]}, {"layers_to_transform": [0]}, {"exclude_modules": ["up_proj"]}]
    )
    def test_target_filters_with_steering_pattern_raise(self, kwargs):
        pattern = {"block.down_proj": {"indices": [0], "init_val": 1.0}}
        with pytest.raises(ValueError, match="cannot be combined with `steering_pattern`"):
            ActivationSteeringConfig(steering_pattern=pattern, **kwargs)

    @pytest.mark.parametrize(
        "target,indices",
        [("missing.down_proj", [0]), ("block.missing", [0]), ("block.down_proj", [3])],
    )
    def test_unknown_target_or_neuron_raises(self, model, target, indices):
        config = ActivationSteeringConfig(steering_pattern={target: {"indices": indices, "init_val": 1.0}})
        with pytest.raises(ValueError):
            get_peft_model(model, config)

    def test_encoder_decoder_model_raises(self):
        model_id = "peft-internal-testing/tiny-random-BartForConditionalGeneration"
        with hub_online_once(model_id):
            model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
        config = ActivationSteeringConfig(target_modules=["fc2"])
        with pytest.raises(ValueError, match="encoder-decoder"):
            get_peft_model(model, config)
