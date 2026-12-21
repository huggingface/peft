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
from transformers import AutoModelForCausalLM, GPT2Config, LlamaConfig

from peft import IA3Config, PeftModel, get_peft_model


class TestIA3Reload:
    @pytest.mark.parametrize(
        "model_type, target_modules",
        [
            # the default feedforward module is not targeted at all
            ("llama", ["q_proj", "v_proj"]),
            # the targeted feedforward module is qualified more than the default one
            ("llama", ["q_proj", "mlp.down_proj"]),
            # targets are expanded to full module names
            ("llama", "all-linear"),
            # the targeted feedforward module is qualified less than the default one
            ("gpt2", ["c_attn", "c_proj"]),
        ],
    )
    def test_reload_with_custom_targets_and_default_feedforward_modules(self, model_type, target_modules, tmp_path):
        def get_model():
            torch.manual_seed(0)
            if model_type == "llama":
                config = LlamaConfig(
                    vocab_size=32,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                )
            else:
                config = GPT2Config(vocab_size=32, n_embd=16, n_layer=2, n_head=2, bos_token_id=0, eos_token_id=0)
            return AutoModelForCausalLM.from_config(config).eval()

        config = IA3Config(
            task_type="CAUSAL_LM",
            target_modules=target_modules,
            fan_in_fan_out=model_type == "gpt2",
            init_ia3_weights=False,
        )
        model = get_peft_model(get_model(), config)
        inputs = torch.arange(10).unsqueeze(0)
        with torch.inference_mode():
            output = model(inputs).logits

        model.save_pretrained(tmp_path)
        reloaded = PeftModel.from_pretrained(get_model(), tmp_path)
        with torch.inference_mode():
            output_reloaded = reloaded(inputs).logits

        assert torch.allclose(output, output_reloaded)
