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

# Tests for probabilistic PEFT adapters, i.e. adapters whose weights can be sampled at inference time.

import warnings

import pytest
import torch
from torch import nn

from peft import BayesianLoraConfig, IA3Config, LoraConfig, get_peft_model
from peft.helpers import enable_probabilistic_sampling


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin0 = nn.Linear(10, 20)
        self.relu = nn.ReLU()
        self.lin1 = nn.Linear(20, 2)

    def forward(self, X):
        return self.lin1(self.relu(self.lin0(X)))


class TestEnableProbabilisticSampling:
    """
    Tests for the `enable_probabilistic_sampling` context manager, which makes probabilistic adapters (here:
    Bayesian-LoRA) sample their weights in eval mode instead of using the deterministic point estimate.
    """

    def get_bayesian_lora_config(self, target_modules):
        # random initialization, so that the adapter changes the output without training
        return LoraConfig(
            target_modules=target_modules, init_lora_weights=False, bayesian_lora_config=BayesianLoraConfig()
        )

    def get_model(self):
        torch.manual_seed(0)
        return get_peft_model(MLP(), self.get_bayesian_lora_config(["lin0", "lin1"])).eval()

    def get_layers(self, model):
        layers = [module for module in model.modules() if hasattr(module, "probabilistic_sampling")]
        assert layers
        return layers

    def test_sampling_only_inside_context(self):
        model = self.get_model()
        X = torch.randn(4, 10)
        with torch.no_grad():
            out_before = model(X)
            assert torch.allclose(model(X), out_before)  # point estimate in eval mode
            with enable_probabilistic_sampling(model):
                out_sample1 = model(X)
                out_sample2 = model(X)
            out_after = model(X)
        assert not torch.allclose(out_sample1, out_sample2)
        assert not torch.allclose(out_sample1, out_before)
        assert torch.allclose(out_after, out_before)

    def test_tuner_model_accepted(self):
        model = self.get_model()
        X = torch.randn(4, 10)
        with torch.no_grad(), enable_probabilistic_sampling(model.base_model):
            assert not torch.allclose(model(X), model(X))

    def test_state_restored_after_exception(self):
        model = self.get_model()
        with pytest.raises(RuntimeError, match="boom"):
            with enable_probabilistic_sampling(model):
                raise RuntimeError("boom")
        assert not any(layer.probabilistic_sampling["default"] for layer in self.get_layers(model))

    def test_nested_context_keeps_sampling_enabled(self):
        model = self.get_model()
        X = torch.randn(4, 10)
        with torch.no_grad(), enable_probabilistic_sampling(model):
            with enable_probabilistic_sampling(model):
                pass
            # leaving the inner context must not disable the outer one
            assert not torch.allclose(model(X), model(X))

    def test_merged_adapter_warns(self):
        # merged adapters cannot be sampled: there is a warning and the output stays deterministic
        model = self.get_model()
        model.merge_adapter()
        X = torch.randn(4, 10)
        with pytest.warns(UserWarning, match="merged; their output stays deterministic"):
            with torch.no_grad(), enable_probabilistic_sampling(model):
                assert torch.allclose(model(X), model(X))

    def test_unmerged_adapter_does_not_warn(self):
        model = self.get_model()
        model.merge_adapter()
        model.unmerge_adapter()
        X = torch.randn(4, 10)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with torch.no_grad(), enable_probabilistic_sampling(model):
                assert not torch.allclose(model(X), model(X))

    def test_plain_lora_raises(self):
        model = get_peft_model(MLP(), LoraConfig(target_modules=["lin0"]))
        with pytest.raises(ValueError, match="only Bayesian-LoRA"):
            with enable_probabilistic_sampling(model):
                pass

    def test_mixed_with_plain_lora_adapter(self):
        # only the layers of the Bayesian-LoRA adapter are sampled, a plain LoRA adapter stays deterministic
        model = self.get_model()
        model.add_adapter("plain", LoraConfig(target_modules=["lin0"], init_lora_weights=False))
        X = torch.randn(4, 10)
        with torch.no_grad(), enable_probabilistic_sampling(model):
            assert not torch.allclose(model(X), model(X))
            model.set_adapter("plain")
            assert torch.allclose(model(X), model(X))

    def test_adapter_names_selects_adapters(self):
        # with two probabilistic adapters, only the ones passed as adapter_names are sampled
        model = self.get_model()
        model.add_adapter("other", self.get_bayesian_lora_config(["lin0"]))
        X = torch.randn(4, 10)
        with torch.no_grad():
            with enable_probabilistic_sampling(model, adapter_names="other"):
                # the active adapter "default" was not selected
                assert torch.allclose(model(X), model(X))
                model.set_adapter("other")
                assert not torch.allclose(model(X), model(X))
            # without adapter_names, all probabilistic adapters are sampled
            with enable_probabilistic_sampling(model):
                assert not torch.allclose(model(X), model(X))
                model.set_adapter("default")
                assert not torch.allclose(model(X), model(X))
            with enable_probabilistic_sampling(model, adapter_names=["default", "other"]):
                assert not torch.allclose(model(X), model(X))
        # Not the main point of this test, but the contexts above enabled different subsets of the adapters, so also
        # check that every flag of every adapter was reset when they exited.
        for layer in self.get_layers(model):
            assert not any(layer.probabilistic_sampling.values())

    @pytest.mark.parametrize(
        "adapter_names",
        ["plain", ["plain"], ["plain", "default"], "does-not-exist", ["default", "does-not-exist"]],
    )
    def test_adapter_names_unsupported_raises(self, adapter_names):
        # all given adapters must exist and support sampling; "default" does, "plain" is a regular LoRA adapter
        model = self.get_model()
        model.add_adapter("plain", LoraConfig(target_modules=["lin0"]))
        with pytest.raises(ValueError, match="do not exist or do not support probabilistic sampling"):
            with enable_probabilistic_sampling(model, adapter_names=adapter_names):
                pass
        # nothing was enabled
        assert not any(layer.probabilistic_sampling["default"] for layer in self.get_layers(model))

    def test_delete_adapter(self):
        # the per-adapter flag is removed together with the adapter
        model = self.get_model()
        model.add_adapter("other", self.get_bayesian_lora_config(["lin0"]))
        model.delete_adapter("other")
        assert all(list(layer.probabilistic_sampling) == ["default"] for layer in self.get_layers(model))
        with pytest.raises(ValueError, match="do not exist or do not support probabilistic sampling"):
            with enable_probabilistic_sampling(model, adapter_names="other"):
                pass

    def test_non_lora_raises(self):
        model = get_peft_model(MLP(), IA3Config(target_modules=["lin0"], feedforward_modules=[]))
        with pytest.raises(TypeError, match="not supported for IA3Model"):
            with enable_probabilistic_sampling(model):
                pass
