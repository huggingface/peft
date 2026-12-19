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

import pytest
import torch
from torch import nn

from peft import AdaLoraConfig, get_peft_model


TOTAL_STEP = 10


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin0 = nn.Linear(16, 32)
        self.lin1 = nn.Linear(32, 16)

    def forward(self, x):
        return self.lin1(torch.relu(self.lin0(x)))


def make_run():
    torch.manual_seed(0)
    config = AdaLoraConfig(
        init_r=6, target_r=2, tinit=1, tfinal=2, deltaT=1, total_step=TOTAL_STEP, target_modules=["lin0", "lin1"]
    )
    model = get_peft_model(MLP(), config)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    return model, optimizer


def train(model, optimizer, steps):
    for step in steps:
        x = torch.randn(8, 16, generator=torch.Generator().manual_seed(step))
        loss = model(x).pow(2).mean()
        loss.backward()
        optimizer.step()
        model.base_model.update_and_allocate(step)
        optimizer.zero_grad()


class TestAdaLoraRankAllocatorState:
    # Resume in the budgeting phase, where the importance scores decide the masks, at the step that fixes the final
    # rank pattern from them, and in the final phase, where the rank pattern decides the masks.
    @pytest.mark.parametrize("resume_step", [5, 8, 9])
    def test_resume_matches_uninterrupted_run(self, resume_step):
        model, optimizer = make_run()
        train(model, optimizer, range(TOTAL_STEP))
        uninterrupted = {n: p.detach().clone() for n, p in model.named_parameters()}
        uninterrupted_rank_pattern = model.peft_config["default"].rank_pattern

        model, optimizer = make_run()
        train(model, optimizer, range(resume_step))
        checkpoint = {
            "model": {k: v.clone() for k, v in model.state_dict().items()},
            "optimizer": optimizer.state_dict(),
            "rankallocator": model.base_model.rankallocator.state_dict(),
        }

        model, optimizer = make_run()
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        model.base_model.rankallocator.load_state_dict(checkpoint["rankallocator"])
        train(model, optimizer, range(resume_step, TOTAL_STEP))

        assert model.peft_config["default"].rank_pattern == uninterrupted_rank_pattern
        for n, p in model.named_parameters():
            torch.testing.assert_close(p, uninterrupted[n], msg=f"Parameter {n} differs.")

    def test_resume_keeps_importance_scores(self):
        # Within the budgeting phase, the resumed allocator continues the moving averages of the uninterrupted run.
        model, optimizer = make_run()
        train(model, optimizer, range(7))
        uninterrupted = model.base_model.rankallocator

        model, optimizer = make_run()
        train(model, optimizer, range(4))
        checkpoint = {
            "model": {k: v.clone() for k, v in model.state_dict().items()},
            "optimizer": optimizer.state_dict(),
            "rankallocator": model.base_model.rankallocator.state_dict(),
        }
        model, optimizer = make_run()
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        model.base_model.rankallocator.load_state_dict(checkpoint["rankallocator"])
        train(model, optimizer, range(4, 7))

        resumed = model.base_model.rankallocator
        for key in ("exp_avg_ipt", "exp_avg_unc"):
            assert getattr(resumed, key).keys() == getattr(uninterrupted, key).keys()
            for n, value in getattr(uninterrupted, key).items():
                torch.testing.assert_close(getattr(resumed, key)[n], value, msg=f"{key}[{n}] differs.")

    def test_state_dict_survives_torch_save(self, tmp_path):
        model, optimizer = make_run()
        train(model, optimizer, range(5))
        state = model.base_model.rankallocator.state_dict()
        torch.save(state, tmp_path / "rankallocator.pt")
        loaded = torch.load(tmp_path / "rankallocator.pt", weights_only=True)

        other, _ = make_run()
        other.base_model.rankallocator.load_state_dict(loaded)
        allocator = other.base_model.rankallocator
        assert other.peft_config["default"].rank_pattern == state["rank_pattern"]
        for key in ("ipt", "exp_avg_ipt", "exp_avg_unc"):
            assert getattr(allocator, key).keys() == state[key].keys()
            for n, value in state[key].items():
                torch.testing.assert_close(getattr(allocator, key)[n], value)
