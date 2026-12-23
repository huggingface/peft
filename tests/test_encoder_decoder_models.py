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
import tempfile

import pytest
import torch
from transformers import AutoModelForSeq2SeqLM, AutoModelForTokenClassification, DynamicCache, EncoderDecoderCache

from peft import (
    AdaLoraConfig,
    AdamssConfig,
    BeftConfig,
    BOFTConfig,
    C3AConfig,
    DeftConfig,
    DeloraConfig,
    EworaConfig,
    FourierFTConfig,
    FrodConfig,
    GloraConfig,
    GraloraConfig,
    HiraConfig,
    HRAConfig,
    IA3Config,
    LilyConfig,
    LoraConfig,
    MissConfig,
    MultitaskPromptTuningConfig,
    OFTConfig,
    OSFConfig,
    PacaConfig,
    PeanutConfig,
    PrefixTuningConfig,
    PromptEncoderConfig,
    PromptTuningConfig,
    PsoftConfig,
    PveraConfig,
    RandLoraConfig,
    RoadConfig,
    ShiraConfig,
    SupertuningConfig,
    TaskType,
    TinyLoraConfig,
    UniLoraConfig,
    VBLoRAConfig,
    VeraConfig,
    WaveFTConfig,
    get_peft_model,
)

from .testing_common import PeftCommonTester
from .testing_utils import hub_online_once, set_init_weights_false


# Note: models from peft-internal-testing are just the safetensors versions of hf-internal-testing
PEFT_ENCODER_DECODER_MODELS_TO_TEST = [
    "peft-internal-testing/tiny-random-T5ForConditionalGeneration-calibrated",
    "peft-internal-testing/tiny-random-BartForConditionalGeneration",
]

# TODO Missing from this list are LoKr, LoHa, LN Tuning, add them.
# ShadowPEFT is intentionally omitted: it only supports decoder-only models.
ALL_CONFIGS = [
    (
        AdaLoraConfig,
        {
            "target_modules": None,
            "total_step": 1,
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        BeftConfig,
        {
            "target_modules": None,
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        BOFTConfig,
        {
            "target_modules": None,
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        MissConfig,
        {
            "target_modules": None,
            "r": 2,
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        DeftConfig,
        {
            "task_type": "SEQ_2_SEQ_LM",
            "target_modules": None,
        },
    ),
    (
        DeloraConfig,
        {
            "task_type": "SEQ_2_SEQ_LM",
            "target_modules": None,
            "r": 2,
        },
    ),
    (
        EworaConfig,
        {
            "task_type": "SEQ_2_SEQ_LM",
            "target_modules": None,
            "r": 2,
            "num_experts": 2,
            "init_weights": False,
        },
    ),
    (
        FourierFTConfig,
        {
            "n_frequency": 10,
            "target_modules": None,
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        FrodConfig,
        {
            "target_modules": None,
            "task_type": "SEQ_2_SEQ_LM",
            "sparse_rate": 0.01,
        },
    ),
    (
        GloraConfig,
        {
            "target_modules": None,
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        GraloraConfig,
        {
            "target_modules": None,
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        HiraConfig,
        {
            "target_modules": None,
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        HRAConfig,
        {
            "target_modules": None,
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        IA3Config,
        {
            "target_modules": None,
            "feedforward_modules": None,
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        LilyConfig,
        {
            "target_modules": None,
            "r": 8,
            "stride_A": 1,
            "num_B": 2,
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        LoraConfig,
        {
            "r": 8,
            "lora_alpha": 32,
            "target_modules": None,
            "lora_dropout": 0.05,
            "bias": "none",
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        LoraConfig,
        {
            "r": 8,
            "lora_alpha": 32,
            "target_modules": None,
            "lora_dropout": 0.05,
            "bias": "none",
            "trainable_token_indices": [0, 1, 3],
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        OFTConfig,
        {
            "target_modules": None,
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        PrefixTuningConfig,
        {
            "num_virtual_tokens": 10,
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        PrefixTuningConfig,
        {
            "num_virtual_tokens": 10,
            "task_type": "SEQ_2_SEQ_LM",
            "init_weights": "zero",
        },
    ),
    (
        PromptEncoderConfig,
        {
            "num_virtual_tokens": 10,
            "encoder_hidden_size": 32,
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        PromptTuningConfig,
        {
            "num_virtual_tokens": 10,
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        RandLoraConfig,
        {
            "task_type": "SEQ_2_SEQ_LM",
            "target_modules": None,
            "r": 8,
            "randlora_alpha": 1,
        },
    ),
    (
        RoadConfig,
        {
            "task_type": "SEQ_2_SEQ_LM",
            "variant": "road_1",
            "group_size": 2,
        },
    ),
    (
        PacaConfig,
        {
            "r": 2,
            "task_type": "SEQ_2_SEQ_LM",
            "target_modules": None,
        },
    ),
    (
        ShiraConfig,
        {
            "r": 1,
            "task_type": "SEQ_2_SEQ_LM",
            "target_modules": None,
            "init_weights": False,
        },
    ),
    (
        SupertuningConfig,
        {
            "sparsity": 0.9,
            "task_type": "SEQ_2_SEQ_LM",
            "target_modules": None,
            "init_weights": False,
        },
    ),
    (
        VBLoRAConfig,
        {
            "target_modules": None,
            "vblora_dropout": 0.05,
            "vector_length": 1,
            "num_vectors": 2,
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        VeraConfig,
        {
            "r": 8,
            "target_modules": None,
            "vera_dropout": 0.05,
            "projection_prng_key": 0xFF,
            "d_initial": 0.1,
            "save_projection": True,
            "bias": "none",
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        UniLoraConfig,
        {
            "target_modules": None,
            "theta_d_length": 257,
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        TinyLoraConfig,
        {
            "target_modules": None,
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        PveraConfig,
        {
            "r": 8,
            "pvera_dropout": 0.05,
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        PeanutConfig,
        {
            "r": 4,
            "depth": 1,
            "scaling": 1.0,
            "act_fn": "relu",
            "target_modules": None,
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        C3AConfig,
        {
            "task_type": "SEQ_2_SEQ_LM",
            "block_size": 1,
            "target_modules": None,
        },
    ),
    (
        WaveFTConfig,
        {
            "task_type": "SEQ_2_SEQ_LM",
            "n_frequency": 8,
            "target_modules": None,
        },
    ),
    (
        OSFConfig,
        {
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
    (
        PsoftConfig,
        {
            "task_type": "SEQ_2_SEQ_LM",
            "r": 4,
            "psoft_alpha": 4,
        },
    ),
    (
        AdamssConfig,
        {
            "target_modules": None,
            "r": 8,
            "task_type": "SEQ_2_SEQ_LM",
        },
    ),
]


def _skip_osf_disable_adapter_test(config_cls):
    if config_cls is OSFConfig:
        pytest.skip(
            "Skipping OSF for disable_adapter test because OSF uses exact SVD decomposition, so outputs are identical until training."
        )


def beft_tests(config_cls, model_id, config_kwargs):
    config_name = config_cls.__name__.lower()
    if config_name != "beftconfig":
        return
    elif "t5" in model_id.lower():
        pytest.skip("Skip tests for T5 models because of no bias term")
    else:
        return


class TestEncoderDecoderModels(PeftCommonTester):
    transformers_class = AutoModelForSeq2SeqLM

    def prepare_inputs_for_testing(self):
        input_ids = torch.tensor([[1, 1, 1], [1, 2, 1]]).to(self.torch_device)
        decoder_input_ids = torch.tensor([[1, 1, 1], [1, 2, 1]]).to(self.torch_device)
        attention_mask = torch.tensor([[1, 1, 1], [1, 0, 1]]).to(self.torch_device)

        input_dict = {
            "input_ids": input_ids,
            "decoder_input_ids": decoder_input_ids,
            "attention_mask": attention_mask,
        }

        return input_dict

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_attributes_parametrized(self, model_id, config_cls, config_kwargs):
        self._test_model_attr(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_adapter_name(self, model_id, config_cls, config_kwargs):
        self._test_adapter_name(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_add_adapter_no_autocast_adapter_dtype(self, model_id, config_cls, config_kwargs, dtype):
        self._test_add_adapter_no_autocast_adapter_dtype(model_id, config_cls, config_kwargs, dtype=dtype)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_prepare_for_training_parametrized(self, model_id, config_cls, config_kwargs):
        self._test_prepare_for_training(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_save_pretrained(self, model_id, config_cls, config_kwargs):
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_save_pretrained(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_load_adapter_no_warning(self, model_id, config_cls, config_kwargs, recwarn, tmp_path):
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_load_no_warning(model_id, config_cls, config_kwargs, recwarn, tmp_path)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_save_pretrained_pickle(self, model_id, config_cls, config_kwargs):
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_save_pretrained(model_id, config_cls, config_kwargs, safe_serialization=False)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_save_pretrained_selected_adapters(self, model_id, config_cls, config_kwargs):
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_save_pretrained_selected_adapters(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_save_pretrained_selected_adapters_pickle(self, model_id, config_cls, config_kwargs):
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_save_pretrained_selected_adapters(model_id, config_cls, config_kwargs, safe_serialization=False)

    def test_load_model_low_cpu_mem_usage(self):
        # Using the first model with LoraConfig and an empty config_kwargs.
        self._test_load_model_low_cpu_mem_usage(PEFT_ENCODER_DECODER_MODELS_TO_TEST[0], LoraConfig, {})

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_from_pretrained_config_construction(self, model_id, config_cls, config_kwargs):
        self._test_from_pretrained_config_construction(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_merge_layers(self, model_id, config_cls, config_kwargs):
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        beft_tests(config_cls, model_id, config_kwargs)
        self._test_merge_layers(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_mixed_adapter_batches(self, model_id, config_cls, config_kwargs):
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_mixed_adapter_batches(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_generate_with_mixed_adapter_batches(self, model_id, config_cls, config_kwargs):
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_generate_with_mixed_adapter_batches_and_beam_search(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_generate(self, model_id, config_cls, config_kwargs):
        self._test_generate(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize(
        "config_cls", [PromptTuningConfig, PromptEncoderConfig, MultitaskPromptTuningConfig, PrefixTuningConfig]
    )
    @pytest.mark.parametrize("generation_succeeds", [True, False])
    def test_prompt_generate_restores_base_generation_method(self, model_id, config_cls, generation_succeeds):
        # Regression for #3883: generation must not leave the base model calling into a deleted prompt adapter.
        with hub_online_once(model_id):
            base_model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        original_prepare_inputs = base_model.prepare_inputs_for_generation
        config = config_cls(task_type=TaskType.SEQ_2_SEQ_LM, num_virtual_tokens=4)
        model = get_peft_model(base_model, config)
        inputs = self.prepare_inputs_for_testing()
        # max_new_tokens=0 makes the base model's generation validation raise after PEFT temporarily replaces
        # prepare_inputs_for_generation. This exercises the exception cleanup without mocking generation;
        # the failure case relies on Transformers rejecting this value inside the base model's generate method.
        generation_kwargs = {"max_new_tokens": 3 if generation_succeeds else 0}
        if config_cls is MultitaskPromptTuningConfig:
            generation_kwargs["task_ids"] = torch.zeros(2, dtype=torch.long, device=self.torch_device)

        if generation_succeeds:
            output = model.generate(**inputs, **generation_kwargs)
            assert output.shape[0] == inputs["input_ids"].shape[0]
        else:
            with pytest.raises(ValueError, match="max_new_tokens"):
                model.generate(**inputs, **generation_kwargs)

        assert base_model.prepare_inputs_for_generation == original_prepare_inputs
        model.delete_adapter("default")
        output = base_model.generate(**inputs, max_new_tokens=3)
        assert output.shape[0] == inputs["input_ids"].shape[0]

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_generate_pos_args(self, model_id, config_cls, config_kwargs):
        self._test_generate_pos_args(model_id, config_cls, config_kwargs, raises_err=True)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_generate_half_prec(self, model_id, config_cls, config_kwargs):
        self._test_generate_half_prec(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_training_encoder_decoders(self, model_id, config_cls, config_kwargs):
        self._test_training(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_training_encoder_decoders_layer_indexing(self, model_id, config_cls, config_kwargs):
        self._test_training_layer_indexing(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    @pytest.mark.parametrize("use_reentrant", [True, False])
    def test_training_encoder_decoders_gradient_checkpointing(
        self, model_id, config_cls, config_kwargs, use_reentrant
    ):
        self._test_training_gradient_checkpointing(model_id, config_cls, config_kwargs, use_reentrant=use_reentrant)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_inference_safetensors(self, model_id, config_cls, config_kwargs):
        self._test_inference_safetensors(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_peft_model_device_map(self, model_id, config_cls, config_kwargs):
        self._test_peft_model_device_map(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_delete_adapter(self, model_id, config_cls, config_kwargs):
        self._test_delete_adapter(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_delete_inactive_adapter(self, model_id, config_cls, config_kwargs):
        self._test_delete_inactive_adapter(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_adding_multiple_adapters_with_bias_raises(self, model_id, config_cls, config_kwargs):
        self._test_adding_multiple_adapters_with_bias_raises(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_unload_adapter(self, model_id, config_cls, config_kwargs):
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_unload_adapter(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_weighted_combination_of_adapters(self, model_id, config_cls, config_kwargs):
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_weighted_combination_of_adapters(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_weighted_combination_of_adapters_multiple_trainable_tokens_raises(
        self, model_id, config_cls, config_kwargs
    ):
        self._test_weighted_combination_of_adapters_multiple_trainable_tokens_raises(
            model_id, config_cls, config_kwargs.copy()
        )

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_training_prompt_learning_tasks(self, model_id, config_cls, config_kwargs):
        self._test_training_prompt_learning_tasks(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_prompt_learning_forward_with_labels(self, model_id, config_cls, config_kwargs):
        # For seq2seq models, the virtual tokens are added on the encoder side (prompt tuning / p-tuning) or to the KV
        # cache (prefix tuning), the decoder sequence itself is not extended. The loss should therefore equal the plain
        # cross entropy between the decoder logits and the unmodified labels.
        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )
        if not config.is_prompt_learning:
            pytest.skip("This test is only for prompt learning methods.")

        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        model = get_peft_model(model, config)
        model.eval()

        input_ids = torch.tensor([[1, 1, 1], [1, 2, 1]]).to(self.torch_device)
        attention_mask = torch.ones_like(input_ids)
        labels = torch.tensor([[1, 1, 1], [1, 2, 1]]).to(self.torch_device)
        # the decoder_input_ids are created by the base model from the labels
        with torch.no_grad():
            output = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

        assert output.loss is not None
        assert torch.isfinite(output.loss)
        assert output.logits.shape[1] == labels.shape[1]
        expected_loss = torch.nn.functional.cross_entropy(
            output.logits.reshape(-1, output.logits.shape[-1]).float(), labels.view(-1), ignore_index=-100
        )
        assert torch.allclose(output.loss, expected_loss, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize(
        "config_cls,config_kwargs",
        [
            (PrefixTuningConfig, {"task_type": "SEQ_2_SEQ_LM", "num_virtual_tokens": 4}),
            (PromptTuningConfig, {"task_type": "SEQ_2_SEQ_LM", "num_virtual_tokens": 4}),
        ],
    )
    def test_prompt_learning_forward_with_decoder_attention_mask(self, config_cls, config_kwargs):
        # For prefix tuning, the decoder_attention_mask must be extended by the number of virtual tokens (the decoder KV
        # cache contains the prefix), for prompt tuning it is passed unchanged. Either way, an all-ones
        # decoder_attention_mask must give the same result as passing no decoder_attention_mask (a wrong mask length
        # would raise a shape error inside the model).
        model_id = PEFT_ENCODER_DECODER_MODELS_TO_TEST[0]
        base_model = AutoModelForSeq2SeqLM.from_pretrained(model_id).to(self.torch_device)
        model = get_peft_model(base_model, config_cls(base_model_name_or_path=model_id, **config_kwargs))
        model.eval()

        input_ids = torch.tensor([[1, 1, 1], [1, 2, 1]]).to(self.torch_device)
        attention_mask = torch.ones_like(input_ids)
        decoder_input_ids = torch.tensor([[0, 1, 1], [0, 2, 1]]).to(self.torch_device)
        with torch.no_grad():
            output_no_mask = model(
                input_ids=input_ids, attention_mask=attention_mask, decoder_input_ids=decoder_input_ids
            )
            output_with_mask = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,
                decoder_attention_mask=torch.ones_like(decoder_input_ids),
            )
        assert torch.allclose(output_no_mask.logits, output_with_mask.logits, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_disable_adapter(self, model_id, config_cls, config_kwargs):
        _skip_osf_disable_adapter_test(config_cls)
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_disable_adapter(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("model_id", PEFT_ENCODER_DECODER_MODELS_TO_TEST)
    @pytest.mark.parametrize("config_cls,config_kwargs", ALL_CONFIGS)
    def test_get_base_model_state_dict(self, model_id, config_cls, config_kwargs):
        self._test_get_base_model_state_dict(model_id, config_cls, config_kwargs.copy())

    def test_active_adapters_prompt_learning(self):
        model = AutoModelForSeq2SeqLM.from_pretrained(
            "peft-internal-testing/tiny-random-BartForConditionalGeneration"
        ).to(self.torch_device)
        # any prompt learning method would work here
        config = PromptEncoderConfig(task_type=TaskType.SEQ_2_SEQ_LM, num_virtual_tokens=10)
        model = get_peft_model(model, config)
        assert model.active_adapters == ["default"]

    def test_prefix_tuning_get_prompt_returns_encoder_decoder_cache(self):
        # Directly check the cache that get_prompt builds for prefix tuning with a seq2seq model: an EncoderDecoderCache
        # whose self-attention cache is pre-filled with the virtual tokens and whose cross-attention cache is empty and
        # marked as not updated (the virtual tokens change the encoder output, so a cached cross-attention would be
        # stale).
        model_id = PEFT_ENCODER_DECODER_MODELS_TO_TEST[0]
        base_model = AutoModelForSeq2SeqLM.from_pretrained(model_id).to(self.torch_device)
        num_virtual_tokens = 4
        config = PrefixTuningConfig(task_type=TaskType.SEQ_2_SEQ_LM, num_virtual_tokens=num_virtual_tokens)
        model = get_peft_model(base_model, config)

        past_key_values = model.get_prompt(batch_size=2)
        assert isinstance(past_key_values, EncoderDecoderCache)
        assert past_key_values.self_attention_cache.get_seq_length() == num_virtual_tokens
        assert isinstance(past_key_values.cross_attention_cache, DynamicCache)
        assert past_key_values.cross_attention_cache.get_seq_length() == 0
        # the cross-attention cache is created from the config, so it knows the layer types of the decoder
        num_decoder_layers = base_model.config.get_text_config(decoder=True).num_hidden_layers
        assert len(past_key_values.cross_attention_cache) == num_decoder_layers
        assert not any(past_key_values.is_updated.values())

    def test_prefix_tuning_get_prompt_raises_without_config(self):
        # Creating a cache without a config raises an error in Transformers v5.32.0 and later, so PEFT refuses to
        # create the cross-attention cache for a base model that has no config.
        model_id = PEFT_ENCODER_DECODER_MODELS_TO_TEST[0]
        base_model = AutoModelForSeq2SeqLM.from_pretrained(model_id).to(self.torch_device)
        config = PrefixTuningConfig(task_type=TaskType.SEQ_2_SEQ_LM, num_virtual_tokens=4)
        model = get_peft_model(base_model, config)
        del model.base_model.config

        with pytest.raises(ValueError, match="base model has no `config`"):
            model.get_prompt(batch_size=2)

    def test_prompt_tuning_generate_with_encoder_outputs_warns(self):
        # encoder_outputs cannot be re-used because the virtual tokens change the encoder sequence; PEFT warns and
        # ignores the passed encoder_outputs.
        model_id = PEFT_ENCODER_DECODER_MODELS_TO_TEST[0]
        base_model = AutoModelForSeq2SeqLM.from_pretrained(model_id).to(self.torch_device)
        config = PromptTuningConfig(task_type=TaskType.SEQ_2_SEQ_LM, num_virtual_tokens=4)
        model = get_peft_model(base_model, config)

        input_ids = torch.tensor([[1, 1, 1], [1, 2, 1]]).to(self.torch_device)
        attention_mask = torch.ones_like(input_ids)
        encoder_outputs = model.get_base_model().get_encoder()(input_ids=input_ids, attention_mask=attention_mask)
        with pytest.warns(UserWarning, match="`encoder_outputs` should not be passed"):
            _ = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                encoder_outputs=encoder_outputs,
                max_new_tokens=3,
            )

    def test_save_shared_tensors(self):
        model_id = "peft-internal-testing/tiny-random-RobertaModel"
        peft_config = LoraConfig(
            task_type=TaskType.TOKEN_CLS,
            inference_mode=False,
            r=16,
            lora_alpha=16,
            lora_dropout=0.1,
            bias="all",
        )
        model = AutoModelForTokenClassification.from_pretrained(model_id, num_labels=11)
        model = get_peft_model(model, peft_config)
        with tempfile.TemporaryDirectory() as tmp_dir:
            # This should work fine
            model.save_pretrained(tmp_dir, safe_serialization=True)

    @pytest.mark.parametrize(
        "config_cls,config_kwargs",
        [
            (PrefixTuningConfig, {"task_type": "SEQ_2_SEQ_LM", "num_virtual_tokens": 4}),
            (PromptEncoderConfig, {"task_type": "SEQ_2_SEQ_LM", "num_virtual_tokens": 4, "encoder_hidden_size": 32}),
            (PromptTuningConfig, {"task_type": "SEQ_2_SEQ_LM", "num_virtual_tokens": 4}),
        ],
    )
    def test_prompt_learning_forward_with_inputs_embeds(self, config_cls, config_kwargs):
        # Passing inputs_embeds instead of input_ids should be equivalent.
        model_id = PEFT_ENCODER_DECODER_MODELS_TO_TEST[0]
        with hub_online_once(model_id):
            base_model = AutoModelForSeq2SeqLM.from_pretrained(model_id).to(self.torch_device)
            model = get_peft_model(base_model, config_cls(base_model_name_or_path=model_id, **config_kwargs))
            model.eval()

            input_ids = torch.tensor([[1, 1, 1], [1, 2, 1]]).to(self.torch_device)
            attention_mask = torch.ones_like(input_ids)
            decoder_input_ids = torch.tensor([[0, 1, 1], [0, 2, 1]]).to(self.torch_device)
            with torch.no_grad():
                output_ids = model(
                    input_ids=input_ids, attention_mask=attention_mask, decoder_input_ids=decoder_input_ids
                )
                inputs_embeds = model.get_input_embeddings()(input_ids)
                output_embeds = model(
                    inputs_embeds=inputs_embeds, attention_mask=attention_mask, decoder_input_ids=decoder_input_ids
                )
            assert torch.allclose(output_ids.logits, output_embeds.logits, atol=1e-5, rtol=1e-5)
