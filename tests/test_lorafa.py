# Copyright 2025-present the HuggingFace Inc. team.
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

import math
import warnings

import pytest
import torch
from torch import nn
from transformers import BartConfig, BartForConditionalGeneration

import peft.optimizers.lorafa as lorafa_module
from peft import LoraConfig, get_peft_model
from peft.optimizers import create_lorafa_optimizer

from .testing_utils import torch_device


class SimpleNet(nn.Module):
    def __init__(self, bias=True):
        super().__init__()
        self.embedding = nn.Embedding(100, 20)
        self.layer_norm = nn.LayerNorm(20)
        self.lin0 = nn.Linear(20, 20, bias=bias)
        self.relu = nn.ReLU()
        self.lin1 = nn.Linear(20, 16, bias=bias)

    def forward(self, X):
        X = self.lin0(self.layer_norm(self.embedding(X)))
        X = self.relu(X)
        X = self.lin1(X)
        return X


class EmbeddingNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(100, 8)
        self.lin = nn.Linear(8, 4)

    def forward(self, X):
        return self.lin(self.embedding(X))


def _run_lorafa_weight_decay_step(config: LoraConfig, lr: float, weight_decay: float):
    seed = 42

    torch.manual_seed(seed)
    model_no_wd = get_peft_model(SimpleNet(), config).to(torch_device)
    torch.manual_seed(seed)
    model_wd = get_peft_model(SimpleNet(), config).to(torch_device)

    # Shared setup invariant: both models must start from the same parameters.
    for (name_no_wd, param_no_wd), (name_wd, param_wd) in zip(
        model_no_wd.named_parameters(), model_wd.named_parameters()
    ):
        assert name_no_wd == name_wd
        assert torch.equal(param_no_wd, param_wd)

    optimizer_no_wd = create_lorafa_optimizer(model_no_wd, lr)
    optimizer_wd = create_lorafa_optimizer(model_wd, lr, weight_decay=weight_decay)
    loss = torch.nn.CrossEntropyLoss()

    # Save initial lora_A weights. Only from one model since both models params are identical
    initial_lora_A_weights = {
        name: param.clone() for name, param in model_no_wd.named_parameters() if "lora_A" in name
    }

    # Generate random input and label using different seeds
    torch.manual_seed(seed + 1)
    x = torch.randint(100, (2, 4, 10)).to(torch_device)
    output_no_wd = model_no_wd(x).permute(0, 3, 1, 2)
    output_wd = model_wd(x).permute(0, 3, 1, 2)
    torch.manual_seed(seed + 2)
    label = torch.randint(16, (2, 4, 10)).to(torch_device)

    # Calculate both losses and perform backward passes
    loss_value_no_wd = loss(output_no_wd, label)
    loss_value_no_wd.backward()
    loss_value_wd = loss(output_wd, label)
    loss_value_wd.backward()

    non_lora_trainable_names = [
        name
        for name, param in model_no_wd.named_parameters()
        if "lora" not in name and param.requires_grad and param.grad is not None
    ]

    # Perform both optimizer steps
    optimizer_no_wd.step()
    optimizer_wd.step()

    return (
        dict(model_no_wd.named_parameters()),
        dict(model_wd.named_parameters()),
        initial_lora_A_weights,
        non_lora_trainable_names,
    )


@pytest.mark.parametrize("use_rslora", [False, True])
def test_lorafa_init(use_rslora):
    """
    Test if the optimizer is correctly created for both standard LoRA and rsLoRA configs.
    """
    lora_rank = 16
    lora_alpha = 32
    lr = 7e-5

    model = SimpleNet()
    config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=["lin0", "lin1"],
        use_rslora=use_rslora,
        bias="none",
    )
    model = get_peft_model(model, config)
    # Ensure that the correct call of create_lorafa_optimizer does not warn because the signature has been changed.
    # TODO: remove in PEFT v1.2
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        optimizer = create_lorafa_optimizer(model, lr)

    expected_scaling = lora_alpha / math.sqrt(lora_rank) if use_rslora else lora_alpha / lora_rank
    scaling_factors = [factor for factor in optimizer.param_groups[0]["scaling_factors"] if factor is not None]
    assert scaling_factors
    assert all(math.isclose(factor, expected_scaling, rel_tol=1e-9, abs_tol=0.0) for factor in scaling_factors)

    all_A_fixed = True
    all_B_trainable = True

    assert optimizer is not None

    for name, param in model.named_parameters():
        if "lora_A" in name:
            all_A_fixed &= not param.requires_grad
        elif "lora_B" in name:
            all_B_trainable &= param.requires_grad

    assert all_A_fixed and all_B_trainable


# TODO: remove legacy signature coverage in PEFT v1.2
@pytest.mark.parametrize(
    ("args", "kwargs"),
    [
        pytest.param((16, 32, 0.001, 0.1), {}, id="all-positional"),
        pytest.param((16, 32), {"lr": 0.001, "weight_decay": 0.1}, id="rank-and-alpha-positional"),
        pytest.param((16,), {"lora_alpha": 32, "lr": 0.001, "weight_decay": 0.1}, id="rank-positional"),
        pytest.param((), {"r": 16, "lora_alpha": 32, "lr": 0.001, "weight_decay": 0.1}, id="all-keyword"),
    ],
)
def test_lorafa_legacy_signature_warns(args, kwargs):
    # Deliberately use a different scaling factor in the config than the legacy arguments imply.
    model = get_peft_model(SimpleNet(), LoraConfig(r=2, lora_alpha=8, target_modules=["lin0"]))

    with pytest.warns(FutureWarning, match=r"`r` and `lora_alpha` are deprecated"):
        optimizer = create_lorafa_optimizer(model, *args, **kwargs)

    group = optimizer.param_groups[0]
    assert group["lr"] == 0.001
    assert group["weight_decay"] == 0.1
    assert {factor for factor in group["scaling_factors"] if factor is not None} == {4.0}


@pytest.mark.parametrize("kwargs", [{"r": 16}, {"lora_alpha": 32}], ids=["rank-only", "alpha-only"])
def test_lorafa_legacy_signature_requires_rank_and_alpha(kwargs):
    model = get_peft_model(SimpleNet(), LoraConfig(r=2, lora_alpha=8, target_modules=["lin0"]))

    with pytest.raises(TypeError):
        create_lorafa_optimizer(model, lr=0.001, **kwargs)


def test_lorafa_init_embedding_target_module():
    """
    Test if embedding-targeted LoRA adapters resolve scaling_factors and the optimizer step works
    """
    lora_rank = 16
    lora_alpha = 32
    lr = 7e-5

    model = EmbeddingNet()
    config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=["embedding"],
        bias="none",
    )
    model = get_peft_model(model, config).to(torch_device)
    optimizer = create_lorafa_optimizer(model=model, lr=lr)

    lora_scaling_factors = [
        scaling_factor
        for name, scaling_factor in zip(
            optimizer.param_groups[0]["names"], optimizer.param_groups[0]["scaling_factors"]
        )
        if "lora" in name
    ]
    assert lora_scaling_factors
    assert all(scaling_factor is not None for scaling_factor in lora_scaling_factors)
    assert all(
        math.isclose(scaling_factor, lora_alpha / lora_rank, rel_tol=1e-9, abs_tol=0.0)
        for scaling_factor in lora_scaling_factors
    )

    # Run a single optimizer step to ensure it works without crashing
    x = torch.randint(100, (2, 3)).to(torch_device)
    output = model(x)
    output.sum().backward()

    optimizer.step()


def test_LoraFAOptimizer_step():
    """
    Test if the optimizer's step function runs without any exception and checks specific conditions on lora_A and
    lora_B weights.
    """
    lora_rank = 16
    lora_alpha = 32
    lr = 7e-5
    num_steps = 5

    model = SimpleNet()
    config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=["lin0", "lin1"],
        bias="none",
    )
    model = get_peft_model(model, config).to(torch_device)
    optimizer = create_lorafa_optimizer(model, lr)
    loss = torch.nn.CrossEntropyLoss()

    # Save initial weights of lora_A
    initial_lora_A_weights = {name: param.clone() for name, param in model.named_parameters() if "lora_A" in name}
    # Ensure lora_B is initialized to zero
    for name, param in model.named_parameters():
        if "lora_B" in name:
            assert torch.all(param == 0), f"lora_B weights not initialized to zero for {name}"

    for _ in range(num_steps):  # Run the optimizer step multiple times
        # Generate random input and label for each step
        x = torch.randint(100, (2, 4, 10)).to(torch_device)
        output = model(x).permute(0, 3, 1, 2)
        label = torch.randint(16, (2, 4, 10)).to(torch_device)

        # Calculate loss and perform backward pass
        loss_value = loss(output, label)
        loss_value.backward()

        # Perform optimizer step
        optimizer.step()

        # Zero the gradients after each step to prevent accumulation
        optimizer.zero_grad()

    # Check if lora_A weights have not changed
    for name, param in model.named_parameters():
        if "lora_A" in name:
            assert torch.equal(param, initial_lora_A_weights[name]), f"lora_A weights changed for {name}"

    # Check if lora_B weights are non-zero
    for name, param in model.named_parameters():
        if "lora_B" in name:
            assert torch.any(param != 0), f"lora_B weights are still zero for {name}"


def test_lorafa_weight_decay_decoupled_update_lora_b():
    """
    Test that one optimizer step applies decoupled weight decay to LoRA B weights.
    """
    lora_rank = 16
    lora_alpha = 32
    # Stronger lr and weight_decay to make the decay effect more pronounced for testing
    lr = 1e-2
    weight_decay = 1.0
    config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=["lin0", "lin1"],
        bias="none",
    )
    params_no_wd, params_wd, initial_lora_A_weights, _ = _run_lorafa_weight_decay_step(config, lr, weight_decay)

    # Compute the scaling factor for the expected relation of with and without weight decay
    scale = 1.0 - lr * weight_decay

    # Check if lora_A weights have not changed
    for name, param in params_no_wd.items():
        if "lora_A" in name:
            assert torch.equal(param, initial_lora_A_weights[name]), f"lora_A weights changed for {name}"

    # Check if lora_B weights are non-zero and if they follow the expected relation
    for name, param_no_wd in params_no_wd.items():
        if "lora_B" in name:
            assert torch.any(param_no_wd != 0), f"lora_B weights are still zero for {name}"
            assert torch.allclose(params_wd[name], param_no_wd * scale, rtol=1e-5, atol=1e-6), (
                f"lora_B weights for {name} do not match decoupled weight decay scaling"
            )


def test_lorafa_weight_decay_decoupled_update_non_lora_params():
    """
    Test that one optimizer step applies decoupled weight decay to non-LoRA trainable parameters.
    """
    lora_rank = 16
    lora_alpha = 32
    # Stronger lr and weight_decay to make the decay effect more pronounced for testing
    lr = 1e-2
    weight_decay = 1.0
    config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=["lin0", "lin1"],
        bias="all",  # Include bias to check non-LoRA trainable parameters
    )
    params_no_wd, params_wd, _, non_lora_trainable_names = _run_lorafa_weight_decay_step(config, lr, weight_decay)

    # Compute the scaling factor for the expected relation of with and without weight decay
    scale = 1.0 - lr * weight_decay

    # Sanity check: non-LoRA trainable parameters
    assert non_lora_trainable_names, "Expected at least one non-LoRA trainable parameter with gradients"

    # Check if all non-LoRA params also follow the expected relation
    for name in non_lora_trainable_names:
        assert torch.allclose(
            params_wd[name],
            params_no_wd[name] * scale,
            rtol=1e-5,
            atol=1e-6,
        ), f"{name} does not match decoupled weight decay scaling"


def test_lorafa_respects_layer_specific_scaling_patterns(monkeypatch):
    """
    Test if the optimizer uses each layer's own scaling when rank_pattern changes the effective rank
    """

    monkeypatch.setattr(lorafa_module, "is_bf16_available", lambda: False)

    seed = 123
    torch.manual_seed(seed)

    lora_rank = 16
    lora_alpha = 32
    lr = 7e-5
    config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=["lin0", "lin1"],
        rank_pattern={
            "lin0": 8
        },  # lin0 will have effective rank 8, lin1 will have effective rank 16, so their scaling will differ
        bias="none",
    )
    model = get_peft_model(SimpleNet(), config).to(torch_device)
    optimizer = create_lorafa_optimizer(model, lr)

    lin0 = model.base_model.model.lin0
    lin1 = model.base_model.model.lin1

    # Manually set gradients for lin0 and lin1's lora_B weights to a known value (e.g., all 0.5) to test the expected exp_avg_B update
    lin0_grad = torch.full_like(lin0.lora_B.default.weight, 0.5)
    lin1_grad = torch.full_like(lin1.lora_B.default.weight, 0.5)
    lin0.lora_B.default.weight.grad = lin0_grad
    lin1.lora_B.default.weight.grad = lin1_grad

    optimizer.step()

    # func to compute the expected exp_avg_B after one step, given the layer and its gradient
    # Replicates math from lorarfa_module.LoraFAOptimizer.step()
    def expected_exp_avg_B(layer, grad):
        # scaling factor for the layer
        scale = layer.scaling["default"]
        # A
        a_weight = layer.lora_A.default.weight

        # projection
        delta = 1e-8

        # computing the inverse matrix
        aa_T = a_weight @ a_weight.T
        aa_T_inv = torch.linalg.pinv(aa_T + delta * torch.eye(a_weight.shape[0]).to(a_weight.device))

        projected_grad_B = (1.0 / scale**2) * (grad @ aa_T_inv)

        # Get beta1 from the only one optimizer's param group created in lorarfa_module.create_lorafa_optimizer()
        beta1, _ = optimizer.param_groups[0]["betas"]

        # Since expected_exp_avg_B starts at zero, the first step's expected value is just the projected_grad scaled by (1 - beta1)
        expect_exp_avg_B = projected_grad_B * (1.0 - beta1)
        return expect_exp_avg_B

    # Retrieve the updated exp_avg_B from the optimizer's state for both lin0 and lin1
    lin0_state = optimizer.state["base_model.model.lin0.lora"]
    lin1_state = optimizer.state["base_model.model.lin1.lora"]

    # Check that the exp_avg_B values in the optimizer's state match the expected values based on the manually set gradients and the layer-specific scaling
    assert torch.allclose(lin1_state["exp_avg_B"], expected_exp_avg_B(lin1, lin1_grad), rtol=1e-5, atol=1e-6), (
        "lin1 exp_avg_B does not match the expected layer-specific scaling"
    )
    assert torch.allclose(lin0_state["exp_avg_B"], expected_exp_avg_B(lin0, lin0_grad), rtol=1e-5, atol=1e-6), (
        "lin0 exp_avg_B does not match the expected layer-specific scaling"
    )


@pytest.mark.parametrize("layerdrop", [0.0, 1.0])
def test_lorafa_bart_layerdrop(layerdrop):
    # Skipping an encoder layer leaves its LoRA gradients as None, not zero tensors. The optimizer must skip them
    # before attempting a matrix multiplication with the missing gradient (#3900).
    torch.manual_seed(42)
    base = BartForConditionalGeneration(
        BartConfig(
            vocab_size=32,
            d_model=16,
            encoder_layers=1,
            decoder_layers=1,
            encoder_attention_heads=2,
            decoder_attention_heads=2,
            encoder_ffn_dim=32,
            decoder_ffn_dim=32,
            max_position_embeddings=32,
            # Drop encoder layers only so active decoder adapters keep the loss connected to trainable parameters.
            encoder_layerdrop=layerdrop,
            decoder_layerdrop=0.0,
            dropout=0.0,
            attention_dropout=0.0,
            activation_dropout=0.0,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
            decoder_start_token_id=1,
        )
    )
    model = (
        get_peft_model(
            base, LoraConfig(r=2, lora_alpha=2, target_modules=["q_proj", "v_proj"], task_type="SEQ_2_SEQ_LM")
        )
        .to(torch_device)
        .train()
    )
    optimizer = create_lorafa_optimizer(model, lr=0.001, weight_decay=0.1)
    ids = torch.tensor([[3, 4, 5, 2]], device=torch_device)
    loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids).loss
    loss.backward()
    missing = [name for name, p in model.named_parameters() if "lora_B" in name and p.grad is None]
    assert len(missing) == (2 if layerdrop else 0)
    optimizer.step()


def test_lorafa_step_with_closure():
    # Regression for #3958: backward inside the closure must not run under no_grad.
    torch.manual_seed(42)
    model = get_peft_model(
        torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False)),
        LoraConfig(target_modules=["0"], r=2, lora_alpha=4),
    )
    optimizer = create_lorafa_optimizer(model, 0.001)
    x = torch.ones(2, 4)

    def closure():
        optimizer.zero_grad()
        loss = model(x).square().mean()
        loss.backward()
        return loss

    optimizer.step(closure)
    grad = model.get_base_model()[0].lora_B["default"].weight.grad
    assert grad is not None
    assert torch.count_nonzero(grad) > 0


def test_lorafa_projection_ignores_hardware_autocast(monkeypatch):
    """The B-gradient projection must run in float32, not in a hardware-dependent autocast.

    ``LoraFAOptimizer.step`` used to wrap ``grad_B @ AA_T_inv`` in a bf16 autocast whenever
    ``is_bf16_available()`` was true. On accelerators that support bf16 this downcasts the
    projection even when the training gradients (or the adapter weights) are fp32/fp16,
    corrupting the optimizer update. Emulate such an accelerator on CPU by forcing the
    capability check to true and assert the resulting moment matches the exact fp32 result.
    """
    monkeypatch.setattr(lorafa_module, "is_bf16_available", lambda: True)

    torch.manual_seed(0)
    model = get_peft_model(
        torch.nn.Sequential(torch.nn.Linear(8, 8, bias=False)),
        LoraConfig(target_modules=["0"], r=4, lora_alpha=8, init_lora_weights=False),
    )
    optimizer = create_lorafa_optimizer(model, 0.01)

    layer = model.get_base_model()[0]
    a = layer.lora_A["default"].weight
    b = layer.lora_B["default"].weight
    # Deterministic gradients large enough that a bf16 round-trip is measurable.
    grad = torch.randn_like(b) * 0.5
    b.grad = grad

    optimizer.step()

    delta = 1e-8
    aa_t_inv = torch.linalg.pinv(a @ a.T + delta * torch.eye(a.shape[0]))
    scale = layer.scaling["default"]
    expected_grad_b = (1.0 / scale**2) * (grad.float() @ aa_t_inv)

    state = optimizer.state["base_model.model.0.lora"]
    beta1 = optimizer.param_groups[0]["betas"][0]
    expected_exp_avg_b = expected_grad_b * (1.0 - beta1)

    assert torch.allclose(state["exp_avg_B"], expected_exp_avg_b, rtol=1e-5, atol=1e-6), (
        "LoRA-FA gradient projection must be computed in float32 regardless of hardware bf16 support"
    )
