import unittest

import torch

from peft import LoraConfig, get_peft_model


class TestLinearSafeMerge(unittest.TestCase):
    def make_layer(self, b_value):
        base = torch.nn.Linear(1, 1, bias=False, dtype=torch.bfloat16)
        model = get_peft_model(
            torch.nn.Sequential(base),
            LoraConfig(r=1, lora_alpha=1, target_modules=["0"]),
        )
        adapter = model.base_model.model[0]
        adapter.lora_A["default"].float()
        adapter.lora_B["default"].float()
        with torch.no_grad():
            base.weight.fill_(-1)
            adapter.lora_A["default"].weight.fill_(1 + 2**-9)
            adapter.lora_B["default"].weight.fill_(b_value)
        return adapter

    def test_safe_merge_matches_regular_merge_for_fp32_delta(self):
        safe = self.make_layer(1)
        regular = self.make_layer(1)
        safe.merge(safe_merge=True)
        regular.merge(safe_merge=False)
        expected = torch.tensor([[2**-9]], dtype=torch.bfloat16)
        torch.testing.assert_close(regular.get_base_layer().weight, expected, rtol=0, atol=0)
        torch.testing.assert_close(safe.get_base_layer().weight, expected, rtol=0, atol=0)

    def test_safe_merge_leaves_base_unchanged_for_nonfinite_delta(self):
        layer = self.make_layer(float("inf"))
        before = layer.get_base_layer().weight.detach().clone()
        with self.assertRaisesRegex(ValueError, "NaNs detected"):
            layer.merge(safe_merge=True)
        torch.testing.assert_close(layer.get_base_layer().weight, before, rtol=0, atol=0)
        self.assertFalse(layer.merged)


if __name__ == "__main__":
    unittest.main()
