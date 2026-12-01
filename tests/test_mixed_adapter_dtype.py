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

import torch
from torch import nn

from peft import LoraConfig, get_peft_model


def test_adapter_dtype_does_not_leak_between_adapters():
    # Regression for #4271: casting the input in-place for one adapter must not
    # change the dtype seen by a subsequent adapter in the loop. A zero bf16
    # branch before an fp32 branch used to zero out the fp32 branch's output
    # and gradient, depending only on adapter order.
    base = nn.Sequential(nn.Linear(2, 1, bias=False))
    config = LoraConfig(r=1, lora_alpha=1, target_modules=["0"])
    model = get_peft_model(base, config, adapter_name="zero", mixed=True, autocast_adapter_dtype=False)
    model.add_adapter("delta", config, autocast_adapter_dtype=False)
    layer = base[0]

    with torch.no_grad():
        layer.base_layer.weight.zero_()
        layer.lora_A["zero"].to(torch.bfloat16)
        layer.lora_B["zero"].to(torch.bfloat16).weight.zero_()  # zero bf16 branch
        layer.lora_A["delta"].weight.copy_(torch.tensor([[1.0, -1.0]]))
        layer.lora_B["delta"].weight.fill_(1.0)

    x = torch.tensor([[1.002, 1.0]])

    def run(order):
        model.set_adapter(order)
        model.zero_grad(set_to_none=True)
        y = model(x)
        y.sum().backward()
        return y.detach().clone(), layer.lora_B["delta"].weight.grad.clone()

    y_delta, grad_delta = run(["delta"])
    y_zero_delta, grad_zero_delta = run(["zero", "delta"])

    # A zero-valued bf16 branch must not alter the fp32 branch's forward or gradient.
    torch.testing.assert_close(y_zero_delta, y_delta, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(grad_zero_delta, grad_delta, rtol=1e-5, atol=1e-6)


def test_adapter_dtype_does_not_leak_between_adapters_conv():
    # Same regression for the convolutional LoRA layer.
    base = nn.Sequential(nn.Conv2d(2, 1, 1, bias=False))
    config = LoraConfig(r=1, lora_alpha=1, target_modules=["0"])
    model = get_peft_model(base, config, adapter_name="zero", mixed=True, autocast_adapter_dtype=False)
    model.add_adapter("delta", config, autocast_adapter_dtype=False)
    layer = base[0]

    with torch.no_grad():
        layer.base_layer.weight.zero_()
        layer.lora_A["zero"].to(torch.bfloat16)
        layer.lora_B["zero"].to(torch.bfloat16).weight.zero_()
        with torch.no_grad():
            layer.lora_A["delta"].weight.copy_(torch.tensor([1.0, -1.0]).view(1, 2, 1, 1))
        layer.lora_B["delta"].weight.fill_(1.0)

    x = torch.randn(1, 2, 2, 2)

    def run(order):
        model.set_adapter(order)
        model.zero_grad(set_to_none=True)
        y = model(x).sum()
        y.backward()
        return y.detach().clone(), layer.lora_B["delta"].weight.grad.clone()

    y_delta, grad_delta = run(["delta"])
    y_zero_delta, grad_zero_delta = run(["zero", "delta"])

    torch.testing.assert_close(y_zero_delta, y_delta, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(grad_zero_delta, grad_delta, rtol=1e-4, atol=1e-5)
