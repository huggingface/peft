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

import torch

from peft.tuners.lokr.layer import make_kron


def test_make_kron_conv1d_preserves_channel_and_kernel_axes():
    # Regression for https://github.com/huggingface/peft/issues/4351
    # Conv1d factor w2 is (out2, in2, kernel). w1 must be unsqueezed on the
    # kernel axis so kron aligns (out1,in1,1) x (out2,in2,k), not (1,out1,in1).
    w1 = torch.tensor([[2.0, 0.0], [0.0, 3.0]])
    w2 = torch.arange(1, 13, dtype=torch.float32).reshape(2, 2, 3)

    actual = make_kron(w1, w2, torch.tensor(1.0)).reshape(4, 4, 3)
    expected = torch.kron(w1.unsqueeze(2), w2)

    assert torch.allclose(actual, expected)
