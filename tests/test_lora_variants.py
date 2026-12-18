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

import dataclasses
from unittest.mock import PropertyMock, patch

import pytest
import torch
from torch import nn
from transformers import AutoModelForCausalLM
from transformers.pytorch_utils import Conv1D

from peft import KasaConfig, LoraConfig, TaskType, get_peft_model
from peft.tuners.lora.layer import Conv1d as LoraConv1d
from peft.tuners.lora.layer import Conv2d as LoraConv2d
from peft.tuners.lora.layer import Embedding as LoraEmbedding
from peft.tuners.lora.layer import Linear as LoraLinear
from peft.tuners.lora.layer import LoraLayer
from peft.tuners.lora.variants import (
    ALoraLinearVariant,
    DoraConv1dVariant,
    DoraConv2dVariant,
    DoraEmbeddingVariant,
    DoraLinearVariant,
    KasaLinearVariant,
    calculate_alora_offsets,
    get_alora_offsets_for_forward,
    get_alora_offsets_for_generate,
)
from peft.utils import activation_checkpointing_enable
from peft.utils.runtime_checks import MAX_CHECKED_BATCHES

from .testing_common import hub_online_once


# Custom model featuring embeddings and a 'visual stack'
class CustomModel(nn.Module):
    """pytorch module that contains common targetable layers (linear, embedding, conv, ...)"""

    def __init__(self, num_embeddings=100, embedding_dim=16, num_classes=10):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.conv1d = nn.Conv1d(in_channels=embedding_dim, out_channels=32, kernel_size=3, padding=1)
        self.conv2d = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.flatten = nn.Flatten()
        self.dummy_conv1d_output_dim = 32 * 10
        self.dummy_conv2d_output_dim = 16 * 10 * 10
        self.linear1 = nn.Linear(self.dummy_conv1d_output_dim + self.dummy_conv2d_output_dim, 64)
        self.linear2 = nn.Linear(64, num_classes)
        self.relu = nn.ReLU()

    def forward(self, input_ids, dummy_image_input):
        # Path 1: Embedding -> Conv1d
        x1 = self.embedding(input_ids)  # (batch_size, seq_len, embedding_dim)
        x1 = x1.transpose(1, 2)  # (batch_size, embedding_dim, seq_len)
        x1 = self.relu(self.conv1d(x1))  # (batch_size, 32, seq_len)
        x1_flat = self.flatten(x1)
        # Path 2: Conv2d -> Linear
        x2 = self.relu(self.conv2d(dummy_image_input))  # (batch_size, 16, H, W)
        x2_flat = self.flatten(x2)  # (batch_size, 16*H*W)
        # Combine or select paths if making a functional model.
        # For this test, we mainly care about layer types, so forward might not be fully executed.
        # Let's use x2_flat for subsequent linear layers.
        output = self.relu(self.linear1(torch.concat([x1_flat, x2_flat], dim=1)))
        output = self.linear2(output)
        return output


# A single transformers Conv1D layer, i.e. a fan_in_fan_out linear layer as used by GPT-2. Tests must use
# out_features > 1: with a single output feature the DoRA magnitude factor is a scalar, the fan_in_fan_out
# transpose is a no-op, and the unmerge test would pass trivially even without the fix.
class ModelWithConv1D(nn.Module):
    def __init__(self, out_features, in_features):
        super().__init__()
        self.c = Conv1D(out_features, in_features)


# Used for testing alora_offsets for aLoRA
class DummyLM(nn.Module):
    def __init__(self, vocab_size: int = 10, hidden_dim: int = 8):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.linear = nn.Linear(hidden_dim, vocab_size)

    def prepare_inputs_for_generation(self, *args, **kwargs):
        return kwargs

    def forward(self, X=None, embeds=None, num_beams=None, alora_offsets=None):
        if X is not None:
            embeds = self.embed(X)
        return self.linear(embeds)


class MockTransformerWrapper:
    """Mock class to behave like a transformers model.

    This is needed because the tests initialize the model by calling transformers_class.from_pretrained.

    """

    @classmethod
    def from_pretrained(cls):
        # set the seed so that from_pretrained always returns the same model
        torch.manual_seed(0)

        dtype = torch.float32

        return DummyLM().to(dtype)


VARIANT_MAP = {
    "dora": {
        LoraLinear: DoraLinearVariant,
        LoraEmbedding: DoraEmbeddingVariant,
        LoraConv1d: DoraConv1dVariant,
        LoraConv2d: DoraConv2dVariant,
    },
    "alora": {
        LoraLinear: ALoraLinearVariant,
    },
    "kasa": {
        LoraLinear: KasaLinearVariant,
    },
}


TEST_CASES = [
    (
        "dora",
        LoraConfig,
        {"target_modules": ["linear1", "linear2", "conv1d", "conv2d", "embedding"], "use_dora": True},
    ),
    (
        "alora",
        LoraConfig,
        {"target_modules": ["linear1", "linear2"], "alora_invocation_tokens": [1]},
    ),
    (
        "kasa",
        LoraConfig,
        {"target_modules": ["linear1", "linear2"], "kasa_config": KasaConfig(), "r": 4},
    ),
]


class TestLoraVariants:
    @pytest.mark.parametrize("variant_name, config_cls, config_kwargs", TEST_CASES)
    def test_variant_is_applied_to_layers(self, variant_name, config_cls, config_kwargs):
        # This test assumes that targeting and replacing layers works and that after `get_peft_model` we
        # have a model with LoRA layers. We just make sure that each LoRA layer has its variant set and
        # it is also the correct variant for that layer.
        base_model = CustomModel()
        peft_config = config_cls(**config_kwargs)
        peft_model = get_peft_model(base_model, peft_config)

        layer_type_map = VARIANT_MAP[variant_name]

        for _, module in peft_model.named_modules():
            if not hasattr(module, "lora_variant"):
                continue

            # Note that not every variant supports every layer. If it is not mapped it is deemed unsupported and
            # will not be tested.
            expected_variant_type = layer_type_map.get(type(module), None)
            if not expected_variant_type:
                continue

            assert isinstance(module.lora_variant["default"], expected_variant_type)

    def custom_model_with_loss_backpropagated(self, peft_config):
        """Returns the CustomModel + PEFT model instance with a dummy loss that was backpropagated once."""
        base_model = CustomModel()
        peft_model = get_peft_model(base_model, peft_config)

        x, y = torch.ones(10, 10).long(), torch.ones(10, 1, 10, 10)
        out = peft_model(x, y)
        loss = out.sum()
        loss.backward()

        return base_model, peft_model

    def test_dora_params_have_gradients(self):
        """Ensure that the parameters added by the DoRA variant are participating in the output computation."""
        layer_names = ["linear1", "linear2", "conv1d", "conv2d", "embedding"]
        peft_config = LoraConfig(target_modules=layer_names, use_dora=True)
        _, peft_model = self.custom_model_with_loss_backpropagated(peft_config)

        for layer in layer_names:
            assert getattr(peft_model.base_model.model, layer).lora_magnitude_vector["default"].weight.grad is not None

    @pytest.mark.parametrize("out_features, in_features", [(6, 6), (8, 4)])
    def test_dora_unmerge_inverts_merge_for_fan_in_fan_out_layer(self, out_features, in_features):
        # Regression test for DoraLinearVariant.unmerge on a fan_in_fan_out layer such as a transformers
        # Conv1D. merge applies the fan_in_fan_out transpose to the DoRA magnitude factor, so unmerge has
        # to apply it too; otherwise it divides along the wrong axis, which crashes on a non-square weight
        # and silently corrupts a square one. The discrepancy only surfaces once the magnitude has moved
        # away from its initial value, so it is perturbed here to emulate a trained adapter.
        torch.manual_seed(0)
        model = ModelWithConv1D(out_features, in_features)
        peft_model = get_peft_model(model, LoraConfig(target_modules=["c"], use_dora=True, fan_in_fan_out=True))

        magnitude = peft_model.base_model.model.c.lora_magnitude_vector["default"].weight
        with torch.no_grad():
            magnitude.add_(0.5)

        base_layer = peft_model.base_model.model.c.base_layer
        original_weight = base_layer.weight.detach().clone()

        peft_model.merge_adapter()
        peft_model.unmerge_adapter()

        assert torch.allclose(base_layer.weight, original_weight, atol=1e-4, rtol=1e-4)

    def test_kasa_params_have_gradients(self):
        """Ensure that the lora_diag parameter added by the KaSA variant participates in the output computation."""
        layer_names = ["linear1", "linear2"]
        peft_config = LoraConfig(target_modules=layer_names, kasa_config=KasaConfig(), r=4)
        _, peft_model = self.custom_model_with_loss_backpropagated(peft_config)

        for layer in layer_names:
            lora_diag = getattr(peft_model.base_model.model, layer).lora_diag["default"]
            assert lora_diag.requires_grad
            assert lora_diag.grad is not None
            # lora_diag is the new KaSA parameter of shape (r,).
            assert lora_diag.shape == (4,)

    def test_unregistered_variant_raises_error(self):
        # 1. Create a config and dummy linear layer
        config = LoraConfig()
        base_layer = nn.Linear(10, 10)
        layer = LoraLinear(base_layer, "default", config, r=8, lora_alpha=8)

        # 2. Monkey-patch the lora_variants property to include a fake variant
        with patch("peft.tuners.lora.layer.Linear.lora_variants", new_callable=PropertyMock) as mock_variants:
            mock_variants.return_value = {("fake_unregistered_variant",): None}

            # 3. Assert that the sanity check catches it and throws the right error
            with pytest.raises(
                ValueError,
                match=".*found in lora_variant.*",
            ):
                layer.resolve_lora_variant(config=config)

    def test_invalid_variant_combination_raises_error(self):
        # 1. Create a config with no variants active
        config = LoraConfig()
        base_layer = nn.Linear(10, 10)
        layer = LoraLinear(base_layer, "default", config, r=8, lora_alpha=8)

        # 2. Monkey-patch lora_variants to include a valid tagged combo that isn't active
        with patch("peft.tuners.lora.layer.Linear.lora_variants", new_callable=PropertyMock) as mock_variants:
            mock_variants.return_value = {
                ("use_dora",): None,  # only use_dora is valid, empty combo not listed
            }
            # 3. Assert invalid combination error is raised
            with pytest.raises(ValueError, match="Invalid or unsupported variant combination"):
                layer.resolve_lora_variant(config=config)

    def test_unsorted_variant_keys_raises_error(self):
        config = LoraConfig()
        base_layer = nn.Linear(10, 10)
        layer = LoraLinear(base_layer, "default", config, r=8, lora_alpha=8)

        with patch("peft.tuners.lora.layer.Linear.lora_variants", new_callable=PropertyMock) as mock_variants:
            mock_variants.return_value = {
                ("use_dora", "use_bdlora"): None,
            }
            with pytest.raises(ValueError, match="must be sorted tuples"):
                layer.resolve_lora_variant(config=config)

    def test_multiple_string_variants_in_init_lora_weights(self):
        """
        Verify that multiple variant names originating from the same configuration field (init_lora_weights) resolve to
        different LoraVariant implementations.
        """

        @dataclasses.dataclass
        class MockConfig:
            init_lora_weights: str = dataclasses.field(
                default="foobar", metadata={"lora_variants": ["mica", "foobar"]}
            )

        class MockMiCAVariant:
            pass

        class MockFoobarVariant:
            pass

        class MockLayer(LoraLayer):
            @property
            def lora_variants(self):
                return {
                    ("mica",): MockMiCAVariant,
                    ("foobar",): MockFoobarVariant,
                }

        layer = MockLayer(base_layer=nn.Linear(10, 10))

        # Resolve and verify the correct variants
        for value, expected_class in [
            ("mica", MockMiCAVariant),
            ("foobar", MockFoobarVariant),
        ]:
            config = MockConfig(init_lora_weights=value)
            resolved_instance = layer.resolve_lora_variant(config=config)

            assert isinstance(resolved_instance, expected_class)


class TestActivatedLora:
    @pytest.mark.parametrize(
        "input_ids, alora_invocation_tokens, expected_offsets",
        [
            ([[0, 1, 2, 3], [0, 4, 5, 6]], [1, 2], [3, None]),
            ([[1, 2, 1, 2], [0, 4, 1, 2]], [1, 2], [2, 2]),
            ([[1, 2, 3, 4], [0, 4, 1, 4]], [1, 2], [4, None]),
            ([[1, 2, 3, 4]], None, [None]),
        ],
    )
    # Verify alora_offsets are calculated correctly
    def test_calculate_alora_offsets(self, input_ids, alora_invocation_tokens, expected_offsets):
        config = LoraConfig(task_type=TaskType.CAUSAL_LM, alora_invocation_tokens=alora_invocation_tokens)
        peft_config = {"default": config}

        # compute offsets
        offsets = calculate_alora_offsets(peft_config, "default", torch.tensor(input_ids))

        assert offsets == expected_offsets

    @pytest.mark.parametrize(
        "input_ids, alora_invocations, expected_offsets",
        [
            ([[0, 1, 1], [0, 2, 2]], {"a1": [1], "a2": [2]}, [1, 1]),
            ([[0, 1, 1], [0, 2, 2]], {"a1": [1], "a2": None}, [1, None]),
        ],
    )
    # Verify alora_offsets are correct with adapter names
    def test_calculate_alora_offsets_with_adapter_names(self, input_ids, alora_invocations, expected_offsets):
        peft_config = {}
        for alora_name in alora_invocations.keys():
            peft_config[alora_name] = LoraConfig(alora_invocation_tokens=alora_invocations[alora_name])

        adapter_names = list(alora_invocations.keys())
        offsets = calculate_alora_offsets(
            peft_config, adapter_names[0], torch.tensor(input_ids), adapter_names=adapter_names
        )

        assert offsets == expected_offsets

    # Verify that the adapter does not modify outputs prior to invocation point
    def test_alora_activation_matches_base_until_invocation(self):
        transformers_class = MockTransformerWrapper
        base_model = transformers_class.from_pretrained()
        cfg = LoraConfig(target_modules=["linear"], alora_invocation_tokens=[2], init_lora_weights=False)
        lora_model = get_peft_model(base_model, cfg)
        lora_model.eval()

        input_ids = torch.tensor([[0, 1, 2, 3]])
        start = 2
        with lora_model.disable_adapter():
            with torch.no_grad():
                base_out = lora_model(X=input_ids)

        kwargs = get_alora_offsets_for_forward(lora_model, input_ids)
        with torch.no_grad():
            lora_out = lora_model(X=input_ids, **kwargs)
        assert torch.allclose(lora_out[:, :start], base_out[:, :start])
        assert not torch.allclose(lora_out[:, start:], base_out[:, start:])

    # Verify that warning is given for alora when providing embeddings only
    def test_input_embeds_warning(self):
        transformers_class = MockTransformerWrapper
        base_model = transformers_class.from_pretrained()
        cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            target_modules=["linear"],
            alora_invocation_tokens=[2],
            init_lora_weights=False,
        )
        lora_model = get_peft_model(base_model, cfg)
        lora_model.eval()

        input_ids = torch.tensor([[0, 1, 2, 3]])
        input_embeds = base_model.embed(input_ids)
        with pytest.warns(
            UserWarning,
            match="Cannot calculate aLoRA offsets when only inputs_embeds are provided. Disabling aLoRA for this forward pass.",
        ):
            kwargs = get_alora_offsets_for_forward(lora_model, inputs_embeds=input_embeds)
        assert kwargs.get("alora_offsets") is None
        with pytest.warns(
            UserWarning,
            match="Cannot calculate aLoRA offsets during generate as input_ids are not available. Disabling aLoRA.",
        ):
            kwargs = get_alora_offsets_for_generate(lora_model, inputs_embeds=input_embeds)
        assert kwargs.get("alora_offsets") is None

    # Verify that error is raised when requesting num_beams > 1 for alora
    def test_num_beams_error(self):
        transformers_class = MockTransformerWrapper
        base_model = transformers_class.from_pretrained()
        cfg = LoraConfig(target_modules=["linear"], alora_invocation_tokens=[2], init_lora_weights=False)
        lora_model = get_peft_model(base_model, cfg)
        lora_model.eval()

        input_ids = torch.tensor([[0, 1, 2, 3]])
        with pytest.raises(ValueError) as e:
            with torch.no_grad():
                lora_out = lora_model(X=input_ids, num_beams=2, alora_offsets=[3])
        assert "Beam search not yet supported for aLoRA." in str(e.value)

    def test_gradient_checkpointing_double_forward_raises(self):
        model_id = "peft-internal-testing/tiny-random-LlamaForCausalLM"

        with hub_online_once(model_id):
            base_model = AutoModelForCausalLM.from_pretrained(model_id)
            cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, target_modules="all-linear", alora_invocation_tokens=[0])
            lora_model = get_peft_model(base_model, cfg)
            lora_model.train()

            lora_model.prepare_model_for_gradient_checkpointing(lora_model)
            activation_checkpointing_enable(lora_model)

            inputs = {"input_ids": torch.tensor([[0, 1, 2, 3]])}

            lora_model.forward(**inputs)

            with pytest.raises(ValueError, match="Multiple invocations of PEFT forward hooks.*"):
                lora_model.forward(**inputs)

    def test_gradient_checkpointing_dpo_doesnt_raise(self):
        model_id = "peft-internal-testing/tiny-random-LlamaForCausalLM"

        with hub_online_once(model_id):
            base_model = AutoModelForCausalLM.from_pretrained(model_id)
            cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, target_modules="all-linear", alora_invocation_tokens=[0])
            lora_model = get_peft_model(base_model, cfg)
            lora_model.train()

            lora_model.prepare_model_for_gradient_checkpointing(lora_model)
            activation_checkpointing_enable(lora_model)

            inputs = {"input_ids": torch.tensor([[0, 1, 2, 3]])}

            with lora_model.disable_adapter():
                lora_model.forward(**inputs)

            lora_model.forward(**inputs)

    @pytest.mark.parametrize("batch_type", ["ragged", "smooth"])
    def test_gradients_on_input_batch_types(self, batch_type):
        # the code discerns between ragged batches (different offsets for each invocation token) and smooth batches
        # (all items in the batch have the same offset). Make sure that both cases receive gradients during training.
        model_id = "peft-internal-testing/tiny-random-LlamaForCausalLM"

        with hub_online_once(model_id):
            base_model = AutoModelForCausalLM.from_pretrained(model_id)
            cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, target_modules="all-linear", alora_invocation_tokens=[0])
            lora_model = get_peft_model(base_model, cfg)
            lora_model.train()

            if batch_type == "ragged":
                inputs = {
                    "input_ids": torch.tensor(
                        [
                            [0, 1, 2, 3],
                            [1, 0, 2, 3],
                            [1, 2, 0, 3],
                            [1, 2, 3, 0],
                        ]
                    )
                }
            else:
                inputs = {
                    "input_ids": torch.tensor(
                        [
                            [1, 2, 0, 3],
                            [1, 2, 0, 3],
                            [1, 2, 0, 3],
                            [1, 2, 0, 3],
                        ]
                    )
                }

            output = lora_model.forward(**inputs)
            output.logits.mean().backward()

            checked = 0
            for _, module in lora_model.named_modules():
                if isinstance(module, LoraLinear):
                    assert module.lora_A["default"].weight.grad is not None
                    assert module.lora_B["default"].weight.grad is not None
                    checked += 1
            assert checked > 0, "No LoRA Linear layer was found, please check the test"

    @pytest.mark.parametrize("scenario", ["all-good", "bad-then-good", "all-bad"])
    def test_runtime_check_warns_about_zero_gradient(self, scenario):
        # Test the "no ALoRA offset found in forward" runtime check.
        #
        # ALoRA is conditionally activated, that means depending on the input the adapter is active or not.
        # This means that there can be the case during training where the user doesn't pass the invocation
        # sequence. ALoRA doesn't regard this as an error because it is possible that this is the intended
        # way of training (e.g., two adapters in training with different invocation sequences). We provide
        # a runtime check that raises after MAX_CHECKED_BATCHES forwards without invocation sequence.
        model_id = "peft-internal-testing/tiny-random-LlamaForCausalLM"

        with hub_online_once(model_id):
            base_model = AutoModelForCausalLM.from_pretrained(model_id)
            cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, target_modules="all-linear", alora_invocation_tokens=[0])
            lora_model = get_peft_model(base_model, cfg, runtime_checks="raise")
            lora_model.train()

            inputs_ok = {"input_ids": torch.tensor([[0]])}
            inputs_breaking = {"input_ids": torch.tensor([[1]])}

            if scenario == "all-good":
                # exceeding the reporting threshold with good batches should obviously work.
                for _ in range(MAX_CHECKED_BATCHES + 1):
                    lora_model(**inputs_ok)

            elif scenario == "bad-then-good":
                # a few missing ones but then a good one is still healthy behavior, e.g. the
                # user has mixed on/off data.
                for _ in range(MAX_CHECKED_BATCHES - 1):
                    lora_model(**inputs_breaking)
                lora_model(**inputs_ok)
                for _ in range(MAX_CHECKED_BATCHES + 1):
                    lora_model(**inputs_breaking)

            elif scenario == "all-bad":
                # no adapter activations measured within the threshold should raise and inform
                # the user that their training setup might be broken.
                with pytest.raises(RuntimeError, match="Activated LoRA layers were called without activation offsets"):
                    for _ in range(MAX_CHECKED_BATCHES + 1):
                        lora_model(**inputs_breaking)

    @pytest.mark.parametrize("alora_offsets", [[2, 2], [4, 4], [2, 3]])
    def test_alora_dropout_applied(self, alora_offsets):
        # Verify lora_dropout is applied during training for partial uniform, full uniform, and ragged offsets.
        torch.manual_seed(0)
        base_layer = nn.Linear(16, 12)
        cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=4,
            lora_alpha=8,
            lora_dropout=0.5,
            init_lora_weights=False,
            alora_invocation_tokens=[0],
        )
        layer = LoraLinear(base_layer, "default", cfg, r=4, lora_alpha=8)

        x = torch.randn(2, 4, 16)
        layer.eval()
        out_eval = layer(x, alora_offsets=alora_offsets)

        layer.train()
        torch.manual_seed(123)
        out_train_1 = layer(x, alora_offsets=alora_offsets)
        torch.manual_seed(456)
        out_train_2 = layer(x, alora_offsets=alora_offsets)

        assert not torch.allclose(out_train_1, out_eval)
        assert not torch.allclose(out_train_1, out_train_2)

    @pytest.mark.parametrize(
        "alora_offsets,active_rows",
        [
            ([1, 1], [True, True]),
            ([1, None], [True, False]),
            ([], [False, False]),
        ],
        ids=["uniform", "ragged", "empty"],
    )
    def test_alora_2d_input_and_empty_offsets(self, alora_offsets, active_rows):
        # Verify 2D (B, D) inputs work for uniform, ragged, and empty alora_offsets without crashing or mis-broadcasting.
        torch.manual_seed(0)
        base_layer = nn.Linear(8, 6)
        cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, init_lora_weights=False, alora_invocation_tokens=[0]
        )
        layer = LoraLinear(base_layer, "default", cfg, r=4, lora_alpha=8)
        layer.eval()

        x = torch.randn(2, 8)
        base_out = base_layer(x)
        expected_delta = layer.lora_B["default"](layer.lora_A["default"](x)) * layer.scaling["default"]
        expected = base_out.clone()
        for idx, is_active in enumerate(active_rows):
            if is_active:
                expected[idx] = expected[idx] + expected_delta[idx]

        out = layer(x, alora_offsets=alora_offsets)
        assert out.shape == (2, 6)
        torch.testing.assert_close(out, expected)

    def test_alora_uniform_no_inplace_mutation(self):
        # Verify the uniform partial-offset branch does not mutate `result` in place (autograd-safe).
        torch.manual_seed(0)
        base_layer = nn.Linear(8, 6)
        cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, init_lora_weights=False, alora_invocation_tokens=[0]
        )
        layer = LoraLinear(base_layer, "default", cfg, r=4, lora_alpha=8)
        layer.train()

        x = torch.randn(2, 4, 8)
        result = torch.randn(2, 4, 6, requires_grad=True)
        result_snapshot = result.detach().clone()

        out = ALoraLinearVariant.forward(layer, "default", x, result, alora_offsets=[2, 2])
        assert torch.equal(result.detach(), result_snapshot)
        (result + out).sum().backward()
        assert result.grad is not None
        assert layer.lora_A["default"].weight.grad is not None
        assert layer.lora_B["default"].weight.grad is not None

    def test_alora_uniform_and_ragged_dtype_consistency(self):
        # Verify consistent dtype promotion between uniform and ragged paths under mixed precision.
        torch.manual_seed(0)
        base_layer = nn.Linear(8, 6)
        cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, init_lora_weights=False, alora_invocation_tokens=[0]
        )
        layer = LoraLinear(base_layer, "default", cfg, r=4, lora_alpha=8)
        layer.eval()

        x = torch.randn(2, 4, 8, dtype=torch.bfloat16)
        res_bf16 = torch.randn(2, 4, 6, dtype=torch.bfloat16)
        out_uniform = ALoraLinearVariant.forward(layer, "default", x, res_bf16, alora_offsets=[2, 2])
        out_ragged = ALoraLinearVariant.forward(layer, "default", x, res_bf16, alora_offsets=[2, 3])
        assert out_uniform.dtype == out_ragged.dtype == torch.float32
        torch.testing.assert_close(out_uniform[0], out_ragged[0])


class TestKasaRegularization:
    """Tests for the KaSA auxiliary regularization loss (LoraModel._get_kasa_loss)."""

    class MLP(nn.Module):
        def __init__(self, in_features=16, hidden=12, out_features=10, bias=False):
            super().__init__()
            self.lin0 = nn.Linear(in_features, hidden, bias=bias)
            self.lin1 = nn.Linear(hidden, out_features, bias=bias)

        def forward(self, x):
            return self.lin1(torch.relu(self.lin0(x)))

    def get_config(self, r=4, **kasa_kwargs):
        return LoraConfig(target_modules=["lin0", "lin1"], r=r, lora_alpha=8, kasa_config=KasaConfig(**kasa_kwargs))

    def test_kasa_loss_zero_when_no_kasa_layers(self):
        torch.manual_seed(0)
        model = get_peft_model(self.MLP(), LoraConfig(target_modules=["lin0"], r=4))
        assert model._get_kasa_loss() == 0.0

    def test_kasa_loss_l2_matches_closed_form(self):
        # With gamma=0 the loss reduces to beta * sum(lora_diag**2).
        torch.manual_seed(0)
        beta = 0.3
        model = get_peft_model(self.MLP(), self.get_config(beta=beta, gamma=0.0))
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, LoraLinear):
                    module.lora_diag["default"].copy_(torch.arange(1.0, 5.0))  # [1,2,3,4]

        expected_per_layer = beta * (1.0**2 + 2.0**2 + 3.0**2 + 4.0**2)  # = beta * 30
        expected = 2 * expected_per_layer  # two layers
        loss = model._get_kasa_loss()
        assert pytest.approx(loss.item(), rel=1e-5) == expected

    def test_kasa_orthogonal_reg_zero_for_orthonormal_factors(self):
        # L3 = ||B^T B - I|| + ||A A^T - I|| must be ~0 when A and B have orthonormal rows/cols, and > 0 otherwise.
        torch.manual_seed(0)
        # Use square-ish factors so A (r x in) can have orthonormal rows and B (out x r) orthonormal columns.
        model = get_peft_model(
            self.MLP(in_features=16, hidden=12, out_features=12), self.get_config(beta=0.0, gamma=1.0)
        )

        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, LoraLinear):
                    A = module.lora_A["default"].weight  # (r, in)
                    B = module.lora_B["default"].weight  # (out, r)
                    # orthonormal rows of A
                    qa, _ = torch.linalg.qr(A.T)  # (in, r) with orthonormal columns
                    module.lora_A["default"].weight.copy_(qa[:, : A.shape[0]].T)
                    # orthonormal columns of B
                    qb, _ = torch.linalg.qr(B)  # (out, r) with orthonormal columns
                    module.lora_B["default"].weight.copy_(qb)
                    module.lora_diag["default"].zero_()  # kill L2 so we isolate L3

        loss_ortho = model._get_kasa_loss()
        assert loss_ortho.item() < 1e-4

        # Now make B clearly non-orthonormal and confirm the penalty becomes strictly positive.
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, LoraLinear):
                    module.lora_B["default"].weight.mul_(3.0)
        loss_non_ortho = model._get_kasa_loss()
        assert loss_non_ortho.item() > 1e-3

    def test_kasa_loss_has_gradients(self):
        # The regularization loss must be differentiable w.r.t. the KaSA parameters. init_lora_weights=False makes
        # lora_B non-zero (lora_diag is already randomly initialized).
        torch.manual_seed(0)
        config = LoraConfig(
            target_modules=["lin0", "lin1"], r=4, lora_alpha=8, init_lora_weights=False, kasa_config=KasaConfig()
        )
        model = get_peft_model(self.MLP(), config)

        loss = model._get_kasa_loss()
        loss.backward()
        for module in model.modules():
            if isinstance(module, LoraLinear):
                assert module.lora_diag["default"].grad is not None
                assert module.lora_A["default"].weight.grad is not None
