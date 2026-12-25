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

    def test_deterministic_after_exception(self):
        model = self.get_model()
        X = torch.randn(4, 10)
        with pytest.raises(RuntimeError, match="boom"):
            with enable_probabilistic_sampling(model):
                raise RuntimeError("boom")
        # after the error, the outputs are deterministic again
        with torch.no_grad():
            assert torch.allclose(model(X), model(X))

    def test_nested_context_keeps_sampling_enabled(self):
        model = self.get_model()
        X = torch.randn(4, 10)
        with torch.no_grad(), enable_probabilistic_sampling(model):
            with enable_probabilistic_sampling(model):
                pass
            # leaving the inner context must not disable the outer one
            assert not torch.allclose(model(X), model(X))

    def test_enabled_false_disables_sampling(self):
        model = self.get_model()
        X = torch.randn(4, 10)
        with torch.no_grad():
            out_before = model(X)
            with enable_probabilistic_sampling(model):
                with enable_probabilistic_sampling(model, enabled=False):
                    # the point estimate is used, as outside of the contexts
                    assert torch.allclose(model(X), out_before)
                # leaving the inner context enables sampling again
                assert not torch.allclose(model(X), model(X))
            # outside of another context, enabled=False changes nothing
            with enable_probabilistic_sampling(model, enabled=False):
                assert torch.allclose(model(X), out_before)

    def test_enabled_false_with_adapter_names(self):
        # only the adapters passed as adapter_names are disabled, the other ones are still sampled
        model = self.get_model()
        model.add_adapter("other", self.get_bayesian_lora_config(["lin0"]))
        X = torch.randn(4, 10)
        with torch.no_grad(), enable_probabilistic_sampling(model):
            with enable_probabilistic_sampling(model, adapter_names="other", enabled=False):
                assert not torch.allclose(model(X), model(X))
                model.set_adapter("other")
                assert torch.allclose(model(X), model(X))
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
            # Not the main point of this test: also check that both adapters are deterministic after the contexts exit.
            assert torch.allclose(model(X), model(X))
            model.set_adapter("other")
            assert torch.allclose(model(X), model(X))

    @pytest.mark.parametrize(
        "adapter_names",
        ["plain", ["plain"], ["plain", "default"], "does-not-exist", ["default", "does-not-exist"]],
    )
    def test_adapter_names_unsupported_raises(self, adapter_names):
        # all given adapters must exist and support sampling; "default" does, "plain" is a regular LoRA adapter
        model = self.get_model()
        model.add_adapter("plain", LoraConfig(target_modules=["lin0"]))
        X = torch.randn(4, 10)
        with pytest.raises(ValueError, match="do not exist or do not support probabilistic sampling"):
            with enable_probabilistic_sampling(model, adapter_names=adapter_names):
                pass
        # sampling was not enabled for any adapter, so the outputs are still deterministic
        with torch.no_grad():
            assert torch.allclose(model(X), model(X))

    def test_delete_adapter(self):
        model = self.get_model()
        model.add_adapter("other", self.get_bayesian_lora_config(["lin0"]))
        X = torch.randn(4, 10)
        with torch.no_grad():
            # deleting an adapter inside the context must not break leaving the context
            with enable_probabilistic_sampling(model):
                model.delete_adapter("other")
            # the remaining adapter is deterministic again and can still be sampled
            assert torch.allclose(model(X), model(X))
            with enable_probabilistic_sampling(model):
                assert not torch.allclose(model(X), model(X))
        # the deleted adapter cannot be selected anymore
        with pytest.raises(ValueError, match="do not exist or do not support probabilistic sampling"):
            with enable_probabilistic_sampling(model, adapter_names="other"):
                pass

    def test_non_lora_raises(self):
        model = get_peft_model(MLP(), IA3Config(target_modules=["lin0"], feedforward_modules=[]))
        with pytest.raises(TypeError, match="not supported for IA3Model"):
            with enable_probabilistic_sampling(model):
                pass


def test_bayesian_lora_with_lora_bias_raises():
    with pytest.raises(ValueError, match="lora_bias=True is not supported for Bayesian-LoRA"):
        LoraConfig(target_modules=["lin0"], lora_bias=True, bayesian_lora_config=BayesianLoraConfig())
