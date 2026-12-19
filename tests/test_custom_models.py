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
import copy
import itertools
import json
import os
import platform
import re
import shutil
import tempfile
import time
from contextlib import contextmanager
from dataclasses import fields
from functools import partial
from unittest.mock import MagicMock, patch

import packaging.version
import pytest
import torch
import torch.distributed as dist
from safetensors.torch import load_file as safe_load_file
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import apply_activation_checkpointing
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.distributed.tensor import DTensor
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    LlamaConfig,
    LlamaForCausalLM,
    LlamaModel,
)
from transformers.pytorch_utils import Conv1D

from peft import (
    AdaLoraConfig,
    AdamssConfig,
    BeftConfig,
    BOFTConfig,
    C3AConfig,
    DeftConfig,
    DeloraConfig,
    FourierFTConfig,
    FrodConfig,
    GloraConfig,
    GraloraConfig,
    HiraConfig,
    HRAConfig,
    IA3Config,
    KasaConfig,
    LilyConfig,
    LNTuningConfig,
    LoHaConfig,
    LoKrConfig,
    LoraConfig,
    MissConfig,
    MontecloraConfig,
    OFTConfig,
    OSFConfig,
    PacaConfig,
    PeanutConfig,
    PeftModel,
    PeftWarning,
    PsoftConfig,
    PveraConfig,
    RandLoraConfig,
    RoadConfig,
    ShiraConfig,
    SupertuningConfig,
    TaskType,
    TinyLoraConfig,
    TrainableTokensConfig,
    UniLoraConfig,
    VBLoRAConfig,
    VeloraConfig,
    VeraConfig,
    WaveFTConfig,
    get_base_model_state_dict,
    get_peft_model,
    get_peft_model_state_dict,
    inject_adapter_in_model,
    set_base_model_state_dict,
    set_peft_model_state_dict,
)
from peft.tuners import lora
from peft.tuners.lora.config import BdLoraConfig
from peft.tuners.lora.monteclora import MontecloraSampler
from peft.tuners.oft.layer import MultiplicativeDropoutLayer
from peft.tuners.tuners_utils import BaseTunerLayer
from peft.utils import AuxiliaryTrainingWrapper, infer_device

from . import testing_common
from .testing_common import (
    PeftCommonTester,
    _skip_if_merging_not_supported,
)
from .testing_utils import get_state_dict, hub_online_once, require_non_cpu, set_init_weights_false


# Note about `save_pretrained` and `get_peft_model_state_dict`
#
# The base models in this file are defined locally and loaded through `MockTransformerWrapper`, so their "model ids"
# (e.g. "MLP" or "Conv2d") are not Hub repo ids. With the default `save_embedding_layers="auto"`, saving such a model
# makes PEFT ask the Hub whether the base model's `config.json` exists. That can never succeed for these ids, so it only
# wastes a request (404, and rate limits when many tests save). Tests that save therefore pass
# `save_embedding_layers=False`. Tests that save through the shared `_test_*` helpers don't have to: there,
# `get_peft_model` has reset `base_model_name_or_path` to `None`, so `"auto"` never reaches the Hub. Saving the
# embedding layers of custom models is covered by test_save_pretrained_targeting_lora_to_embedding_layer and its
# variants, which pass the argument explicitly.


def _zero_unilora_theta_d(model, adapter_name="default"):
    torch.nn.init.zeros_(model.unilora_theta_d[adapter_name])


def _reset_unilora_theta_d(model, config, adapter_name="default"):
    theta_d = model.unilora_theta_d[adapter_name]
    if config.init_weights:
        torch.nn.init.uniform_(theta_d, -config.init_theta_d_bound, config.init_theta_d_bound)
    else:
        torch.nn.init.normal_(theta_d)


# MLP is a vanilla FF network with only linear layers
# EmbConv1D has an embedding and a Conv1D layer
# Conv2D has a Conv2D layer
TEST_CASES = [
    # ShadowPEFT is not tested here: it needs a real decoder stack (not MLP/Conv custom
    # models), and wiring a dedicated TinyDecoder into this suite clashes with the shared
    # custom-model assumptions. Coverage lives in test_shadow.py, test_decoder_models.py,
    # and test_seq_classifier.py instead.
    ########
    # GLoRA #
    ########
    ("Vanilla MLP 1 GLoRA", "MLP", GloraConfig, {"target_modules": "lin0"}),
    ("Vanilla MLP 2 GLoRA", "MLP", GloraConfig, {"target_modules": ["lin0"]}),
    ("Vanilla MLP 3 GLoRA", "MLP", GloraConfig, {"target_modules": ["lin1"]}),
    ("Vanilla MLP 4 GLoRA", "MLP", GloraConfig, {"target_modules": ["lin0", "lin1"]}),
    (
        "Vanilla MLP 5 GLoRA",
        "MLP",
        GloraConfig,
        {"target_modules": ["lin0"], "modules_to_save": ["lin1"]},
    ),
    (
        "Vanilla MLP 6 GLoRA",
        "MLP",
        GloraConfig,
        {"target_modules": ["lin0", "lin1"], "modules_to_save": ["lin1"]},
    ),
    ########
    # LoRA #
    ########
    ("Vanilla MLP 1 LoRA", "MLP", LoraConfig, {"target_modules": "lin0"}),
    ("Vanilla MLP 2 LoRA", "MLP", LoraConfig, {"target_modules": ["lin0"]}),
    ("Vanilla MLP 3 LoRA", "MLP", LoraConfig, {"target_modules": ["lin1"]}),
    ("Vanilla MLP 4 LoRA", "MLP", LoraConfig, {"target_modules": ["lin0", "lin1"]}),
    ("Vanilla MLP 5 LoRA", "MLP", LoraConfig, {"target_modules": ["lin0"], "modules_to_save": ["lin1"]}),
    (
        "Vanilla MLP 6 LoRA",
        "MLP",
        LoraConfig,
        {
            "target_modules": ["lin0"],
            "lora_alpha": 4,
            "lora_dropout": 0.1,
        },
    ),
    ("Vanilla MLP 7 LoRA with DoRA", "MLP", LoraConfig, {"target_modules": ["lin0"], "use_dora": True}),
    ("Vanilla MLP 8 LoRA with DoRA", "MLP", LoraConfig, {"target_modules": ["lin0", "lin1"], "use_dora": True}),
    (
        "Vanilla MLP 1 LoRA with KaSA",
        "MLP",
        LoraConfig,
        # lin1 is (20, 2), so with r=4 only lin0 can be targeted (KaSA requires r < min(in_features, out_features)).
        {"target_modules": ["lin0"], "kasa_config": KasaConfig(), "r": 4},
    ),
    (
        "Vanilla MLP 1 LoRA with MiCA",
        "MLP",
        LoraConfig,
        {"target_modules": ["lin0"], "init_lora_weights": "mica", "r": 4},
    ),
    (
        "Vanilla MLP 9 LoRA with DoRA",
        "MLP",
        LoraConfig,
        {"target_modules": "lin1", "use_dora": True, "lora_alpha": 32},
    ),
    (
        "Vanilla MLP 10 LoRA with VeLoRA random",
        "MLP",
        LoraConfig,
        {"target_modules": ["lin0"], "velora_config": VeloraConfig(num_groups=2, init_type="random")},
    ),
    (
        "Vanilla MLP 11 LoRA with VeLoRA batch_average",
        "MLP",
        LoraConfig,
        {
            "target_modules": ["lin0", "lin1"],
            "velora_config": VeloraConfig(num_groups=2, init_type="batch_average"),
        },
    ),
    (
        "Vanilla MLP 12 LoRA with VeLoRA batch_average_once",
        "MLP",
        LoraConfig,
        {"target_modules": ["lin0"], "velora_config": VeloraConfig(num_groups=2, init_type="batch_average_once")},
    ),
    ("Embedding + transformers Conv1D 1 LoRA", "EmbConv1D", LoraConfig, {"target_modules": ["conv1d"]}),
    ("Embedding + transformers Conv1D 2 LoRA", "EmbConv1D", LoraConfig, {"target_modules": ["emb"]}),
    ("Embedding + transformers Conv1D 3 LoRA", "EmbConv1D", LoraConfig, {"target_modules": ["emb", "conv1d"]}),
    (
        "Embedding + transformers Conv1D 1 DoRA",
        "EmbConv1D",
        LoraConfig,
        {"target_modules": ["conv1d"], "use_dora": True},
    ),
    ("Embedding + transformers Conv1D 2 DoRA", "EmbConv1D", LoraConfig, {"target_modules": ["emb"], "use_dora": True}),
    (
        "Embedding + transformers Conv1D 3 DoRA",
        "EmbConv1D",
        LoraConfig,
        {"target_modules": ["emb", "conv1d"], "use_dora": True},
    ),
    (
        "Embedding + transformers Conv1D 1 LoRA trainable_tokens",
        "EmbConv1D",
        LoraConfig,
        {"target_modules": ["conv1d"], "trainable_token_indices": {"emb": [0, 10]}},
    ),
    ("Conv1d LoRA", "Conv1d", LoraConfig, {"target_modules": ["conv1d"]}),
    ("Conv1d LoRA with DoRA", "Conv1d", LoraConfig, {"target_modules": ["conv1d"], "use_dora": True}),
    ("Conv2d 1 LoRA", "Conv2d", LoraConfig, {"target_modules": ["conv2d"]}),
    ("Conv2d 2 LoRA", "Conv2d", LoraConfig, {"target_modules": ["conv2d", "lin0"]}),
    ("Conv2d 1 LoRA with DoRA", "Conv2d", LoraConfig, {"target_modules": ["conv2d"], "use_dora": True}),
    ("Conv2d 2 LoRA with DoRA", "Conv2d", LoraConfig, {"target_modules": ["conv2d", "lin0"], "use_dora": True}),
    ("Conv2d Groups LoRA", "Conv2dGroups", LoraConfig, {"target_modules": ["conv2d"]}),
    ("Conv2d Groups2 LoRA", "Conv2dGroups2", LoraConfig, {"target_modules": ["conv2d"]}),
    ("Conv2d Groups LoRA with DoRA", "Conv2dGroups", LoraConfig, {"target_modules": ["conv2d"], "use_dora": True}),
    ("Conv2d Groups2 LoRA with DoRA", "Conv2dGroups2", LoraConfig, {"target_modules": ["conv2d"], "use_dora": True}),
    ("Conv3d 1 LoRA", "Conv3d", LoraConfig, {"target_modules": ["conv3d"]}),
    ("Conv3d 2 LoRA", "Conv3d", LoraConfig, {"target_modules": ["conv3d", "lin0"]}),
    ("Conv3d 1 LoRA with DoRA", "Conv3d", LoraConfig, {"target_modules": ["conv3d"], "use_dora": True}),
    ("Conv3d 2 LoRA with DoRA", "Conv3d", LoraConfig, {"target_modules": ["conv3d", "lin0"], "use_dora": True}),
    ("Conv3d 1x1 LoRA", "Conv3d1x1", LoraConfig, {"target_modules": ["conv3d"]}),
    ("Conv3d 1x1 LoRA with DoRA", "Conv3d1x1", LoraConfig, {"target_modules": ["conv3d"], "use_dora": True}),
    # LoRA with lora_B bias enabled (note: embedding is not supported)
    # It's important to set lora_alpha != r to ensure that scaling is taken into account correctly
    (
        "Vanilla MLP 1 LoRA with lora_b bias",
        "MLP",
        LoraConfig,
        {"target_modules": ["lin0", "lin1"], "lora_bias": True, "lora_alpha": 32},
    ),
    (
        "Conv2d 1 LoRA with lora_b bias",
        "Conv2d",
        LoraConfig,
        {"target_modules": ["conv2d"], "lora_bias": True, "lora_alpha": 32},
    ),
    (
        "Conv3d 1 LoRA with lora_b bias",
        "Conv3d",
        LoraConfig,
        {"target_modules": ["conv3d"], "lora_bias": True, "lora_alpha": 32},
    ),
    ("MHA 1 LoRA", "MHA", LoraConfig, {"target_modules": ["mha"]}),
    ("MHA 2 LoRA", "MHA", LoraConfig, {"target_modules": ["mha", "lin0"]}),
    # targeting parameters directly
    ("MLP 1 using nn.Parameter LoRA", "MlpUsingParameters", LoraConfig, {"target_parameters": ["lin0.weight"]}),
    (
        "MLP 2 using nn.Parameter LoRA",
        "MLP",
        LoraConfig,
        {"target_modules": ["lin0"], "target_parameters": ["lin1.weight"]},
    ),
    #############
    # MonteCLoRA #
    #############
    (
        "Vanilla MLP 1 LoRA with Monteclora",
        "MLP",
        LoraConfig,
        {
            "target_modules": ["lin0"],
            "monteclora_config": MontecloraConfig(num_samples=2),
        },
    ),
    #######
    # IA³ #
    #######
    ("Vanilla MLP 1 IA3", "MLP", IA3Config, {"target_modules": "lin0", "feedforward_modules": []}),
    ("Vanilla MLP 2 IA3", "MLP", IA3Config, {"target_modules": "lin0", "feedforward_modules": "lin0"}),
    ("Vanilla MLP 3 IA3", "MLP", IA3Config, {"target_modules": ["lin0"], "feedforward_modules": []}),
    ("Vanilla MLP 4 IA3", "MLP", IA3Config, {"target_modules": ["lin0"], "feedforward_modules": ["lin0"]}),
    ("Vanilla MLP 5 IA3", "MLP", IA3Config, {"target_modules": ["lin1"], "feedforward_modules": []}),
    ("Vanilla MLP 6 IA3", "MLP", IA3Config, {"target_modules": ["lin1"], "feedforward_modules": ["lin1"]}),
    (
        "Vanilla MLP 7 IA3",
        "MLP",
        IA3Config,
        {"target_modules": ["lin0", "lin1"], "feedforward_modules": []},
    ),
    (
        "Vanilla MLP 8 IA3",
        "MLP",
        IA3Config,
        {"target_modules": ["lin0", "lin1"], "feedforward_modules": ["lin0", "lin1"]},
    ),
    (
        "Vanilla MLP 9 IA3",
        "MLP",
        IA3Config,
        {"target_modules": ["lin0"], "modules_to_save": ["lin1"], "feedforward_modules": ["lin0"]},
    ),
    (
        "transformers Conv1D 1 IA3",
        "EmbConv1D",
        IA3Config,
        {"target_modules": ["conv1d"], "feedforward_modules": ["conv1d"]},
    ),
    (
        "transformers Conv1D 2 IA3",
        "EmbConv1D",
        IA3Config,
        {"target_modules": ["conv1d", "lin0"], "feedforward_modules": ["conv1d", "lin0"]},
    ),
    (
        "transformers Conv1D 1 IA3",
        "EmbConv1D",
        IA3Config,
        {"target_modules": ["conv1d"], "feedforward_modules": ["conv1d"], "modules_to_save": ["lin0"]},
    ),
    ("Conv2d 1 IA3", "Conv2d", IA3Config, {"target_modules": ["conv2d"], "feedforward_modules": []}),
    ("Conv2d 2 IA3", "Conv2d", IA3Config, {"target_modules": ["conv2d"], "feedforward_modules": ["conv2d"]}),
    (
        "Conv2d 3 IA3",
        "Conv2d",
        IA3Config,
        {"target_modules": ["conv2d", "lin0"], "feedforward_modules": []},
    ),
    (
        "Conv2d 4 IA3",
        "Conv2d",
        IA3Config,
        {"target_modules": ["conv2d", "lin0"], "feedforward_modules": ["conv2d"]},
    ),
    (
        "Conv2d 5 IA3",
        "Conv2d",
        IA3Config,
        {"target_modules": ["conv2d", "lin0"], "feedforward_modules": ["conv2d", "lin0"]},
    ),
    ("Conv3d 1 IA3", "Conv3d", IA3Config, {"target_modules": ["conv3d"], "feedforward_modules": []}),
    ("Conv3d 2 IA3", "Conv3d", IA3Config, {"target_modules": ["conv3d"], "feedforward_modules": ["conv3d"]}),
    (
        "Conv3d 3 IA3",
        "Conv3d",
        IA3Config,
        {"target_modules": ["conv3d", "lin0"], "feedforward_modules": []},
    ),
    (
        "Conv3d 4 IA3",
        "Conv3d",
        IA3Config,
        {"target_modules": ["conv3d", "lin0"], "feedforward_modules": ["conv3d"]},
    ),
    (
        "Conv3d 5 IA3",
        "Conv3d",
        IA3Config,
        {"target_modules": ["conv3d", "lin0"], "feedforward_modules": ["conv3d", "lin0"]},
    ),
    ########
    # BEFT #
    ########
    ("Vanilla MLP 1 BEFT", "MLP", BeftConfig, {"target_modules": "lin0"}),
    ("Vanilla MLP 2 BEFT", "MLP", BeftConfig, {"target_modules": ["lin0"]}),
    ("Vanilla MLP 3 BEFT", "MLP", BeftConfig, {"target_modules": ["lin1"]}),
    (
        "Vanilla MLP 4 BEFT",
        "MLP",
        BeftConfig,
        {"target_modules": ["lin0", "lin1"]},
    ),
    (
        "Vanilla MLP 5 BEFT",
        "MLP",
        BeftConfig,
        {"target_modules": ["lin0"], "modules_to_save": ["lin1"]},
    ),
    ########
    # LoHa #
    ########
    ("Vanilla MLP 1 LOHA", "MLP", LoHaConfig, {"target_modules": "lin0"}),
    ("Vanilla MLP 2 LOHA", "MLP", LoHaConfig, {"target_modules": ["lin0"]}),
    ("Vanilla MLP 3 LOHA", "MLP", LoHaConfig, {"target_modules": ["lin1"]}),
    ("Vanilla MLP 4 LOHA", "MLP", LoHaConfig, {"target_modules": ["lin0", "lin1"]}),
    ("Vanilla MLP 5 LOHA", "MLP", LoHaConfig, {"target_modules": ["lin0"], "modules_to_save": ["lin1"]}),
    (
        "Vanilla MLP 6 LOHA",
        "MLP",
        LoHaConfig,
        {
            "target_modules": ["lin0"],
            "alpha": 4,
            "module_dropout": 0.1,
        },
    ),
    ("Vanilla MLP 7 LOHA", "MLP", LoHaConfig, {"target_modules": "lin0", "rank_dropout": 0.5}),
    ("Conv2d 1 LOHA", "Conv2d", LoHaConfig, {"target_modules": ["conv2d"]}),
    ("Conv2d 2 LOHA", "Conv2d", LoHaConfig, {"target_modules": ["conv2d", "lin0"]}),
    ("Conv2d 3 LOHA", "Conv2d", LoHaConfig, {"target_modules": ["conv2d"], "use_effective_conv2d": True}),
    ("Conv2d 4 LOHA", "Conv2d", LoHaConfig, {"target_modules": ["conv2d", "lin0"], "use_effective_conv2d": True}),
    ("Conv1d LOHA", "Conv1d", LoHaConfig, {"target_modules": ["conv1d"]}),
    ("Conv1d LOHA 1", "Conv1d", LoHaConfig, {"target_modules": ["conv1d"]}),
    ("Conv1d LOHA 2", "Conv1d", LoHaConfig, {"target_modules": ["conv1d"], "r": 2}),
    ("Conv1d Groups LOHA", "Conv1dGroups", LoHaConfig, {"target_modules": ["conv1d"], "r": 4}),
    (
        "Conv1d LOHA 3",
        "Conv1dBigger",
        LoHaConfig,
        {"target_modules": ["conv1d"], "r": 2, "use_effective_conv2d": True},
    ),
    (
        "Conv1d LOHA 4",
        "Conv1dBigger",
        LoHaConfig,
        {"target_modules": ["conv1d"], "r": 2, "use_effective_conv2d": False},
    ),
    ("Conv2d 1x1 LOHA", "Conv2d1x1", LoHaConfig, {"target_modules": ["conv2d"]}),
    ("Conv2d Groups LOHA", "Conv2dGroups", LoHaConfig, {"target_modules": ["conv2d"]}),
    ("Conv2d Groups2 LOHA", "Conv2dGroups2", LoHaConfig, {"target_modules": ["conv2d"]}),
    # LoKr
    ("Vanilla MLP 1 LOKR", "MLP", LoKrConfig, {"target_modules": "lin0"}),
    ("Vanilla MLP 2 LOKR", "MLP", LoKrConfig, {"target_modules": ["lin0"]}),
    ("Vanilla MLP 3 LOKR", "MLP", LoKrConfig, {"target_modules": ["lin1"]}),
    ("Vanilla MLP 4 LOKR", "MLP", LoKrConfig, {"target_modules": ["lin0", "lin1"]}),
    ("Vanilla MLP 5 LOKR", "MLP", LoKrConfig, {"target_modules": ["lin0"], "modules_to_save": ["lin1"]}),
    (
        "Vanilla MLP 6 LOKR",
        "MLP",
        LoKrConfig,
        {
            "target_modules": ["lin0"],
            "alpha": 4,
            "module_dropout": 0.1,
        },
    ),
    ("Vanilla MLP 7 LOKR", "MLP", LoKrConfig, {"target_modules": "lin0", "rank_dropout": 0.5}),
    ("Vanilla MLP 8 LOKR", "MLP", LoKrConfig, {"target_modules": "lin0", "decompose_both": True, "r": 1, "alpha": 1}),
    ("Conv1d LOKR 1", "Conv1d", LoKrConfig, {"target_modules": ["conv1d"]}),
    ("Conv1d LOKR 2", "Conv1d", LoKrConfig, {"target_modules": ["conv1d"], "r": 2}),
    ("Conv1d Groups LOKR", "Conv1dGroups", LoKrConfig, {"target_modules": ["conv1d"], "r": 4}),
    (
        "Conv1d LOKR 3",
        "Conv1dBigger",
        LoKrConfig,
        {"target_modules": ["conv1d"], "r": 2, "use_effective_conv2d": True},
    ),
    (
        "Conv1d LOKR 4",
        "Conv1dBigger",
        LoKrConfig,
        {"target_modules": ["conv1d"], "r": 2, "use_effective_conv2d": False},
    ),
    ("Conv2d 1 LOKR", "Conv2d", LoKrConfig, {"target_modules": ["conv2d"]}),
    ("Conv2d 2 LOKR", "Conv2d", LoKrConfig, {"target_modules": ["conv2d", "lin0"]}),
    ("Conv2d 3 LOKR", "Conv2d", LoKrConfig, {"target_modules": ["conv2d"], "use_effective_conv2d": True}),
    ("Conv2d 4 LOKR", "Conv2d", LoKrConfig, {"target_modules": ["conv2d", "lin0"], "use_effective_conv2d": True}),
    ("Conv2d 1x1 LOKR", "Conv2d1x1", LoKrConfig, {"target_modules": ["conv2d"]}),
    (
        "Conv2d 5 LOKR",
        "Conv2d",
        LoKrConfig,
        {"target_modules": ["conv2d", "lin0"], "use_effective_conv2d": True, "decompose_both": True},
    ),
    (
        "Conv2d 6 LOKR",
        "Conv2d",
        LoKrConfig,
        {"target_modules": ["conv2d", "lin0"], "use_effective_conv2d": True, "decompose_factor": 4},
    ),
    (
        "Conv2d 7 LOKR",
        "Conv2d",
        LoKrConfig,
        {
            "target_modules": ["conv2d", "lin0"],
            "use_effective_conv2d": True,
            "decompose_both": True,
            "decompose_factor": 4,
        },
    ),
    ("Conv2d Groups LOKR", "Conv2dGroups", LoKrConfig, {"target_modules": ["conv2d"]}),
    ("Conv2d Groups2 LOKR", "Conv2dGroups2", LoKrConfig, {"target_modules": ["conv2d"]}),
    ########
    # OFT #
    ########
    (
        "Vanilla MLP 1 OFT",
        "MLP",
        OFTConfig,
        {"r": 2, "oft_block_size": 0, "target_modules": "lin0", "use_cayley_neumann": False},
    ),
    (
        "Vanilla MLP 2 OFT",
        "MLP",
        OFTConfig,
        {"r": 2, "oft_block_size": 0, "target_modules": ["lin0"], "use_cayley_neumann": False},
    ),
    (
        "Vanilla MLP 5 OFT",
        "MLP",
        OFTConfig,
        {
            "r": 2,
            "oft_block_size": 0,
            "target_modules": ["lin0"],
            "modules_to_save": ["lin1"],
            "use_cayley_neumann": False,
        },
    ),
    (
        "Vanilla MLP 6 OFT",
        "MLP",
        OFTConfig,
        {
            "r": 2,
            "oft_block_size": 0,
            "target_modules": ["lin0"],
            "module_dropout": 0.1,
            "use_cayley_neumann": False,
        },
    ),
    (
        "Vanilla MLP 7 OFT",
        "MLP",
        OFTConfig,
        {"r": 2, "oft_block_size": 0, "target_modules": ["lin0"], "coft": True, "eps": 1e-2},
    ),
    (
        "Vanilla MLP 8 OFT",
        "MLP",
        OFTConfig,
        {"r": 2, "oft_block_size": 0, "target_modules": ["lin0"], "block_share": True, "use_cayley_neumann": False},
    ),
    (
        "Vanilla MLP 9 OFT",
        "MLP",
        OFTConfig,
        {"r": 2, "oft_block_size": 0, "target_modules": ["lin0"], "coft": True, "eps": 1e-2, "block_share": True},
    ),
    (
        "Vanilla MLP 10 OFT",
        "MLP",
        OFTConfig,
        {"r": 0, "oft_block_size": 2, "target_modules": ["lin0"], "use_cayley_neumann": True},
    ),
    (
        "Vanilla MLP 11 OFT",
        "MLP",
        OFTConfig,
        {"r": 0, "oft_block_size": 2, "target_modules": ["lin0"], "use_cayley_neumann": False},
    ),
    (
        "Vanilla MLP 12 OFT",
        "MLP",
        OFTConfig,
        {
            "r": 0,
            "oft_block_size": 2,
            "target_modules": ["lin0"],
            "coft": True,
            "eps": 1e-2,
            "block_share": True,
            "use_cayley_neumann": True,
        },
    ),
    (
        "Vanilla MLP 13 OFT",
        "MLP",
        OFTConfig,
        {
            "r": 0,
            "oft_block_size": 2,
            "target_modules": ["lin0"],
            "coft": True,
            "eps": 1e-2,
            "block_share": True,
            "use_cayley_neumann": False,
        },
    ),
    (
        "Embedding + transformers Conv1D 1 OFT",
        "EmbConv1D",
        OFTConfig,
        {"r": 1, "oft_block_size": 0, "target_modules": ["emb"]},
    ),
    (
        "Embedding + transformers Conv1D 2 OFT",
        "EmbConv1D",
        OFTConfig,
        {"r": 1, "oft_block_size": 0, "target_modules": ["emb"], "block_share": True},
    ),
    ("Conv2d 1 OFT", "Conv2d", OFTConfig, {"r": 5, "oft_block_size": 0, "target_modules": ["conv2d"]}),
    ("Conv2d 3 OFT", "Conv2d", OFTConfig, {"r": 5, "oft_block_size": 0, "target_modules": ["conv2d"], "coft": True}),
    (
        "Conv2d 4 OFT",
        "Conv2d",
        OFTConfig,
        {"r": 5, "oft_block_size": 0, "target_modules": ["conv2d"], "block_share": True},
    ),
    (
        "Conv2d 5 OFT",
        "Conv2d",
        OFTConfig,
        {"r": 5, "oft_block_size": 0, "target_modules": ["conv2d"], "coft": True, "block_share": True},
    ),
    #########
    # DEFT #
    #########
    ("Vanilla MLP 1 DEFT", "MLP", DeftConfig, {"target_modules": "lin0"}),
    ("Vanilla MLP 2 DEFT", "MLP", DeftConfig, {"target_modules": ["lin0"]}),
    ("Vanilla MLP 3 DEFT", "MLP", DeftConfig, {"target_modules": ["lin0", "lin1"]}),
    ("Vanilla MLP 4 DEFT qr", "MLP", DeftConfig, {"target_modules": ["lin0"], "decomposition_method": "qr"}),
    ("Vanilla MLP 5 DEFT", "MLP", DeftConfig, {"target_modules": ["lin0"], "modules_to_save": ["lin1"]}),
    (
        "Vanilla MLP 7 DEFT alpha",
        "MLP",
        DeftConfig,
        {"target_modules": ["lin0"], "decomposition_method": "qr", "alpha": 16},
    ),
    (
        "Vanilla MLP 8 DEFT PaRa relu",
        "MLP",
        DeftConfig,
        {"target_modules": ["lin0"], "decomposition_method": "relu", "para": True},
    ),
    (
        "Vanilla MLP 9 DEFT PaRa qr",
        "MLP",
        DeftConfig,
        {"target_modules": ["lin0"], "decomposition_method": "qr", "para": True},
    ),
    ("Embedding + transformers Conv1D 1 DEFT", "EmbConv1D", DeftConfig, {"target_modules": ["conv1d"]}),
    ########
    # HRA #
    ########
    ("Vanilla MLP 1 HRA", "MLP", HRAConfig, {"target_modules": "lin0"}),
    ("Vanilla MLP 2 HRA", "MLP", HRAConfig, {"target_modules": ["lin0"]}),
    ("Vanilla MLP 3 HRA", "MLP", HRAConfig, {"target_modules": ["lin0", "lin1"]}),
    ("Vanilla MLP 5 HRA", "MLP", HRAConfig, {"target_modules": ["lin0"], "modules_to_save": ["lin1"]}),
    ("Conv2d 1 HRA", "Conv2d", HRAConfig, {"target_modules": ["conv2d"]}),
    ########
    # MiSS #
    ########
    ("Vanilla MLP 1 MiSS", "MLP", MissConfig, {"target_modules": "lin0", "r": 2}),
    ("Vanilla MLP 2 MiSS", "MLP", MissConfig, {"target_modules": ["lin0"], "r": 2}),
    ("Vanilla MLP 3 MiSS", "MLP", MissConfig, {"target_modules": ["lin0", "lin1"], "r": 2}),
    ("Vanilla MLP 5 MiSS", "MLP", MissConfig, {"target_modules": ["lin0"], "modules_to_save": ["lin1"], "r": 2}),
    ("Vanilla MLP 1 MiSS", "MLP", MissConfig, {"target_modules": "lin0", "r": 2, "init_weights": "bat"}),
    ("Vanilla MLP 2 MiSS", "MLP", MissConfig, {"target_modules": ["lin0"], "r": 2, "init_weights": "bat"}),
    (
        "Vanilla MLP 3 MiSS with bat",
        "MLP",
        MissConfig,
        {"target_modules": ["lin0", "lin1"], "r": 2, "init_weights": "bat"},
    ),
    (
        "Vanilla MLP 5 MiSS",
        "MLP",
        MissConfig,
        {"target_modules": ["lin0"], "modules_to_save": ["lin1"], "r": 2, "init_weights": "bat"},
    ),
    #############
    # LN Tuning #
    #############
    ("LayerNorm 1 LNTuning", "MLP_LayerNorm", LNTuningConfig, {"target_modules": "layernorm0"}),
    ("LayerNorm 2 LNTuning", "MLP_LayerNorm", LNTuningConfig, {"target_modules": ["layernorm0"]}),
    (
        "LayerNorm 3 LNTuning",
        "MLP_LayerNorm",
        LNTuningConfig,
        {"target_modules": ["layernorm0"], "modules_to_save": ["layernorm1"]},
    ),
    ("Linear 4 LNTuning", "MLP_LayerNorm", LNTuningConfig, {"target_modules": "lin0"}),
    ("Linear 5 LNTuning", "MLP_LayerNorm", LNTuningConfig, {"target_modules": ["lin0"]}),
    ########
    # BOFT #
    ########
    ("Vanilla MLP 1 BOFT", "MLP", BOFTConfig, {"target_modules": ["lin1"], "boft_block_size": 2}),
    (
        "Vanilla MLP 2 BOFT",
        "MLP",
        BOFTConfig,
        {"target_modules": ["lin1"], "modules_to_save": ["lin0"], "boft_block_size": 2},
    ),
    (
        "Vanilla MLP 3 BOFT",
        "MLP",
        BOFTConfig,
        {
            "target_modules": ["lin1"],
            "boft_block_size": 2,
            "boft_dropout": 0.1,
        },
    ),
    (
        "Vanilla MLP 4 BOFT",
        "MLP",
        BOFTConfig,
        {"target_modules": ["lin1"], "boft_block_size": 2, "boft_block_num": 0, "boft_n_butterfly_factor": 1},
    ),
    (
        "Vanilla MLP 5 BOFT",
        "MLP",
        BOFTConfig,
        {"target_modules": ["lin1"], "boft_block_size": 0, "boft_block_num": 2, "boft_n_butterfly_factor": 1},
    ),
    (
        "Vanilla MLP 6 BOFT",
        "MLP",
        BOFTConfig,
        {"target_modules": ["lin1"], "boft_block_size": 10, "boft_block_num": 0, "boft_n_butterfly_factor": 2},
    ),
    (
        "Conv2d 1 BOFT",
        "Conv2d",
        BOFTConfig,
        {"target_modules": ["conv2d"], "boft_block_size": 45, "boft_block_num": 0, "boft_n_butterfly_factor": 1},
    ),
    (
        "Conv2d 2 BOFT",
        "Conv2d",
        BOFTConfig,
        {"target_modules": ["conv2d"], "boft_block_size": 0, "boft_block_num": 1, "boft_n_butterfly_factor": 1},
    ),
    (
        "MLP2 1 BOFT",
        "MLP2",
        BOFTConfig,
        {"target_modules": ["lin1"], "boft_block_size": 2, "boft_block_num": 0, "boft_n_butterfly_factor": 3},
    ),
    (
        "MLP2 2 BOFT",
        "MLP2",
        BOFTConfig,
        {"target_modules": ["lin1"], "boft_block_size": 0, "boft_block_num": 8, "boft_n_butterfly_factor": 3},
    ),
    (
        "Conv2d2 1 BOFT",
        "Conv2d2",
        BOFTConfig,
        {"target_modules": ["conv2d"], "boft_block_size": 2, "boft_block_num": 0, "boft_n_butterfly_factor": 2},
    ),
    (
        "Conv2d2 1 BOFT",
        "Conv2d2",
        BOFTConfig,
        {"target_modules": ["conv2d"], "boft_block_size": 2, "boft_block_num": 0, "boft_n_butterfly_factor": 3},
    ),
    #########
    # SHiRA #
    #########
    ("Vanilla MLP 1 SHiRA", "MLP", ShiraConfig, {"r": 1, "target_modules": "lin0"}),
    ("Vanilla MLP 2 SHiRA", "MLP", ShiraConfig, {"r": 1, "target_modules": ["lin0"]}),
    ("Vanilla MLP 3 SHiRA", "MLP", ShiraConfig, {"r": 1, "target_modules": ["lin1"]}),
    (
        "Vanilla MLP 4 SHiRA",
        "MLP",
        ShiraConfig,
        {"r": 1, "target_modules": ["lin0", "lin1"], "random_seed": 56},
    ),
    (
        "Vanilla MLP 5 SHiRA",
        "MLP",
        ShiraConfig,
        {"r": 1, "target_modules": ["lin0"]},
    ),
    ########
    # PaCA #
    ########
    ("Vanilla MLP 1 PaCA", "MLP", PacaConfig, {"r": 2, "target_modules": "lin0"}),
    ("Vanilla MLP 2 PaCA", "MLP", PacaConfig, {"r": 2, "target_modules": ["lin0"]}),
    ("Vanilla MLP 3 PaCA", "MLP", PacaConfig, {"r": 2, "target_modules": ["lin1"]}),
    # PaCA only trains the selected input columns: with random_seed=0, lin1 selects two hidden units that the ReLU sets to
    # zero for the whole test batch, so their columns receive no gradient. Seed 1 selects active units.
    ("Vanilla MLP 4 PaCA", "MLP", PacaConfig, {"r": 2, "target_modules": ["lin0", "lin1"], "random_seed": 1}),
    ("Vanilla MLP 5 PaCA", "MLP", PacaConfig, {"r": 2, "target_modules": ["lin0"], "modules_to_save": ["lin1"]}),
    ("Vanilla MLP 6 PaCA", "MLP", PacaConfig, {"r": 4, "paca_alpha": 8, "target_modules": ["lin0", "lin1"]}),
    # lin0 fine-tunes the 3 given columns, lin1 2 random ones (selected as in Vanilla MLP 4 PaCA)
    (
        "Vanilla MLP 7 PaCA",
        "MLP",
        PacaConfig,
        {"r": 2, "target_modules": ["lin0", "lin1"], "random_seed": 1, "paca_indices_pattern": {"lin0": [0, 3, 7]}},
    ),
    ###############
    # Supertuning #
    ###############
    ("Vanilla MLP 1 Supertuning", "MLP", SupertuningConfig, {"sparsity": 0.5, "target_modules": "lin0"}),
    ("Vanilla MLP 2 Supertuning", "MLP", SupertuningConfig, {"sparsity": 0.5, "target_modules": ["lin0"]}),
    ("Vanilla MLP 3 Supertuning", "MLP", SupertuningConfig, {"sparsity": 0.5, "target_modules": ["lin1"]}),
    (
        "Vanilla MLP 4 Supertuning bottom-k",
        "MLP",
        SupertuningConfig,
        {"sparsity": 0.5, "target_modules": ["lin0", "lin1"], "select_top": False},
    ),
    (
        "Vanilla MLP 5 Supertuning Supra (r=2)",
        "MLP",
        SupertuningConfig,
        {"sparsity": 0.5, "target_modules": ["lin0"], "r": 2},
    ),
    ########
    # VeRA #
    ########
    ("Vanilla MLP 1 VeRA", "MLP", VeraConfig, {"target_modules": "lin0"}),
    ("Vanilla MLP 2 VeRA", "MLP", VeraConfig, {"target_modules": ["lin0"]}),
    ("Vanilla MLP 3 VeRA", "MLP", VeraConfig, {"target_modules": ["lin1"]}),
    ("Vanilla MLP 4 VeRA", "MLP", VeraConfig, {"target_modules": ["lin0", "lin1"]}),
    (
        "Vanilla MLP 5 VeRA",
        "MLP",
        VeraConfig,
        {"target_modules": ["lin0"], "modules_to_save": ["lin1"]},
    ),
    (
        "Embedding + transformers Conv1D 1 VeRA",
        "EmbConv1D",
        VeraConfig,
        {"target_modules": ["conv1d"]},
    ),
    ############
    # TinyLoRA #
    ############
    ("Vanilla MLP 1 TinyLoRA", "MLP", TinyLoraConfig, {"target_modules": "lin0", "r": 2, "u": 16}),
    ("Vanilla MLP 2 TinyLoRA", "MLP", TinyLoraConfig, {"target_modules": ["lin0"], "r": 2, "u": 16}),
    ("Vanilla MLP 3 TinyLoRA", "MLP", TinyLoraConfig, {"target_modules": ["lin1"], "r": 2, "u": 16}),
    ("Vanilla MLP 4 TinyLoRA", "MLP", TinyLoraConfig, {"target_modules": ["lin0", "lin1"], "r": 2, "u": 32}),
    (
        "Vanilla MLP 5 TinyLoRA",
        "MLP",
        TinyLoraConfig,
        {"target_modules": ["lin0"], "modules_to_save": ["lin1"], "r": 2, "u": 16},
    ),
    (
        "Vanilla MLP TinyLoRA weight_tying",
        "MLP",
        TinyLoraConfig,
        {"target_modules": ["lin0", "lin1"], "r": 2, "u": 8, "weight_tying": 1.0},
    ),
    (
        "Embedding + transformers Conv1D 1 TinyLoRA",
        "EmbConv1D",
        TinyLoraConfig,
        {"target_modules": ["conv1d"], "r": 2, "u": 16, "init_v_bound": 0.5},
    ),
    (
        "Embedding + transformers Conv1D 2 TinyLoRA",
        "EmbConv1D",
        TinyLoraConfig,
        {"target_modules": ["emb"], "r": 2, "u": 16},
    ),
    #############
    #########
    # PVERA #
    #########
    ("Vanilla MLP 1 PVeRA", "MLP", PveraConfig, {"target_modules": "lin0"}),
    ("Vanilla MLP 2 PVeRA", "MLP", PveraConfig, {"target_modules": ["lin0"]}),
    ("Vanilla MLP 3 PVeRA", "MLP", PveraConfig, {"target_modules": ["lin1"]}),
    ("Vanilla MLP 4 PVeRA", "MLP", PveraConfig, {"target_modules": ["lin0", "lin1"]}),
    (
        "Vanilla MLP 5 PVeRA",
        "MLP",
        PveraConfig,
        {"target_modules": ["lin0"], "modules_to_save": ["lin1"]},
    ),
    (
        "Embedding + transformers Conv1D 1 PVeRA",
        "EmbConv1D",
        PveraConfig,
        {"target_modules": ["conv1d"]},
    ),
    ############
    # FourierFT #
    #############
    # FourierFT is not initialized as an identity transform by default, hence set init_weights=True
    (
        "Vanilla MLP 1 FourierFT",
        "MLP",
        FourierFTConfig,
        {"n_frequency": 10, "target_modules": "lin0", "init_weights": True},
    ),
    (
        "Vanilla MLP 2 FourierFT",
        "MLP",
        FourierFTConfig,
        {"n_frequency": 10, "target_modules": ["lin0"], "init_weights": True},
    ),
    (
        "Vanilla MLP 3 FourierFT",
        "MLP",
        FourierFTConfig,
        {"n_frequency": 10, "target_modules": ["lin1"], "init_weights": True},
    ),
    (
        "Vanilla MLP 5 FourierFT",
        "MLP",
        FourierFTConfig,
        {"n_frequency": 10, "target_modules": ["lin0"], "modules_to_save": ["lin1"], "init_weights": True},
    ),
    (
        "Vanilla MLP 6 FourierFT",
        "MLP",
        FourierFTConfig,
        {"n_frequency": 10, "target_modules": ["lin0", "lin1"], "modules_to_save": ["lin1"], "init_weights": True},
    ),
    (
        "Vanilla MLP 7 FourierFT",
        "MLP",
        FourierFTConfig,
        {
            "n_frequency_pattern": {"lin0": 5, "lin1": 10},
            "target_modules": ["lin0", "lin1"],
            "modules_to_save": ["lin1"],
            "init_weights": True,
        },
    ),
    ###########
    # GraLoRA #
    ###########
    ("Vanilla MLP 1 GraLoRA", "MLP", GraloraConfig, {"target_modules": "lin0"}),
    ("Vanilla MLP 2 GraLoRA", "MLP", GraloraConfig, {"target_modules": ["lin0"]}),
    ("Vanilla MLP 3 GraLoRA", "MLP", GraloraConfig, {"target_modules": ["lin1"]}),
    ("Vanilla MLP 4 GraLoRA", "MLP", GraloraConfig, {"target_modules": ["lin0", "lin1"]}),
    (
        "Vanilla MLP 5 GraLoRA",
        "MLP",
        GraloraConfig,
        {"target_modules": ["lin0"], "modules_to_save": ["lin1"]},
    ),
    (
        "Vanilla MLP 6 GraLoRA",
        "MLP",
        GraloraConfig,
        {"target_modules": ["lin0", "lin1"], "modules_to_save": ["lin1"]},
    ),
    (
        "Vanilla MLP 7 Hybrid GraLoRA",
        "MLP",
        GraloraConfig,
        {"target_modules": ["lin0", "lin1"], "modules_to_save": ["lin1"], "hybrid_r": 4},
    ),
    (
        "Embedding + transformers Conv1D 1 GraLoRA",
        "EmbConv1D",
        GraloraConfig,
        {"target_modules": ["conv1d"], "gralora_k": 1},
    ),
    ##########
    # VBLoRA #
    ##########
    ("Vanilla MLP 1 VBLoRA", "MLP", VBLoRAConfig, {"target_modules": "lin0", "vector_length": 1, "num_vectors": 5}),
    ("Vanilla MLP 2 VBLoRA", "MLP", VBLoRAConfig, {"target_modules": ["lin0"], "vector_length": 1, "num_vectors": 5}),
    ("Vanilla MLP 3 VBLoRA", "MLP", VBLoRAConfig, {"target_modules": ["lin1"], "vector_length": 2, "num_vectors": 5}),
    (
        "Vanilla MLP 4 VBLoRA",
        "MLP",
        VBLoRAConfig,
        {"target_modules": ["lin0", "lin1"], "vector_length": 1, "num_vectors": 5},
    ),
    (
        "Vanilla MLP 5 VBLoRA",
        "MLP",
        VBLoRAConfig,
        {"target_modules": ["lin0"], "modules_to_save": ["lin1"], "vector_length": 1, "num_vectors": 5},
    ),
    (
        "Embedding + transformers Conv1D 1 VBLoRA",
        "EmbConv1D",
        VBLoRAConfig,
        {"target_modules": ["conv1d"], "vector_length": 1, "num_vectors": 2},
    ),
    ###################
    # TrainableTokens #
    ###################
    (
        "Embedding + transformers Conv1D 1 trainable_tokens",
        "EmbConv1D",
        TrainableTokensConfig,
        {"target_modules": ["emb"], "token_indices": [0, 1, 3], "init_weights": False},
    ),
    ################################
    # Orthogonal Subspace Learning #
    ################################
    ("Vanilla MLP 1 OSF", "MLP", OSFConfig, {}),
    ("Vanilla MLP 2 OSF", "MLP", OSFConfig, {"target_svd_config": {"lin0.weight": 5, "lin1.weight": 1}}),
    ("Vanilla MLP 3 OSF", "MLP", OSFConfig, {"target_modules": ["lin0", "lin1"]}),
    ############
    # RandLora #
    ############
    # We have to reduce the default scaling parameter to avoid nans when using large learning rates
    ("Vanilla MLP 1 RandLora", "MLP", RandLoraConfig, {"target_modules": "lin0", "randlora_alpha": 1}),
    ("Vanilla MLP 2 RandLora", "MLP", RandLoraConfig, {"target_modules": ["lin0"], "randlora_alpha": 1}),
    ("Vanilla MLP 3 RandLora", "MLP", RandLoraConfig, {"target_modules": ["lin1"], "randlora_alpha": 1}),
    ("Vanilla MLP 4 RandLora", "MLP", RandLoraConfig, {"target_modules": ["lin0", "lin1"], "randlora_alpha": 1}),
    (
        "Vanilla MLP 5 RandLora",
        "MLP",
        RandLoraConfig,
        {"target_modules": ["lin0", "lin1"], "sparse": True, "randlora_alpha": 1},
    ),
    (
        "Vanilla MLP 6 RandLora",
        "MLP",
        RandLoraConfig,
        {"target_modules": ["lin0", "lin1"], "very_sparse": True, "randlora_alpha": 1},
    ),
    (
        "Vanilla MLP 7 RandLora",
        "MLP",
        RandLoraConfig,
        {"target_modules": ["lin0"], "modules_to_save": ["lin1"], "randlora_alpha": 1},
    ),
    ########
    # FRoD #
    ########
    ("Vanilla MLP 1 FRoD", "MLP", FrodConfig, {"target_modules": "lin0"}),
    ("Vanilla MLP 2 FRoD", "MLP", FrodConfig, {"target_modules": ["lin0"]}),
    ("Vanilla MLP 3 FRoD", "MLP", FrodConfig, {"target_modules": ["lin1"]}),
    ("Vanilla MLP 4 FRoD", "MLP", FrodConfig, {"target_modules": ["lin0", "lin1"]}),
    ("Vanilla MLP 5 FRoD", "MLP", FrodConfig, {"target_modules": ["lin0"], "modules_to_save": ["lin1"]}),
    ###########
    # UniLora #
    ###########
    ("Vanilla MLP 1 UniLora", "MLP", UniLoraConfig, {"target_modules": "lin0", "theta_d_length": 101}),
    ("Vanilla MLP 2 UniLora", "MLP", UniLoraConfig, {"target_modules": ["lin0"], "theta_d_length": 101}),
    ("Vanilla MLP 3 UniLora", "MLP", UniLoraConfig, {"target_modules": ["lin1"], "theta_d_length": 101}),
    (
        "Vanilla MLP 4 UniLora",
        "MLP",
        UniLoraConfig,
        {"target_modules": ["lin0", "lin1"], "theta_d_length": 101},
    ),
    (
        "Vanilla MLP 5 UniLora",
        "MLP",
        UniLoraConfig,
        {"target_modules": ["lin0"], "modules_to_save": ["lin1"], "theta_d_length": 101},
    ),
    (
        "Embedding + transformers Conv1D 1 UniLora",
        "EmbConv1D",
        UniLoraConfig,
        {"target_modules": ["conv1d"], "theta_d_length": 101},
    ),
    #######
    # C3A #
    #######
    # note: C3A is not initialized as an identity transform by default, hence set init_weights=True
    ("Vanilla MLP 1 C3A", "MLP", C3AConfig, {"block_size": 2, "target_modules": "lin0", "init_weights": True}),
    ("Vanilla MLP 2 C3A", "MLP", C3AConfig, {"block_size": 2, "target_modules": ["lin0"], "init_weights": True}),
    ("Vanilla MLP 3 C3A", "MLP", C3AConfig, {"block_size": 2, "target_modules": ["lin1"], "init_weights": True}),
    (
        "Vanilla MLP 5 C3A",
        "MLP",
        C3AConfig,
        {"block_size": 10, "target_modules": ["lin0"], "modules_to_save": ["lin1"], "init_weights": True},
    ),
    (
        "Vanilla MLP 6 C3A",
        "MLP",
        C3AConfig,
        {"block_size": 10, "target_modules": ["lin0", "lin1"], "modules_to_save": ["lin1"], "init_weights": True},
    ),
    (
        "Vanilla MLP 7 C3A",
        "MLP",
        C3AConfig,
        {
            "block_size_pattern": {"lin0": 5, "lin1": 10},
            "target_modules": ["lin0", "lin1"],
            "modules_to_save": ["lin1"],
            "init_weights": True,
        },
    ),
    ##########
    # WaveFT #
    ##########
    ("Vanilla MLP 1 WaveFT", "MLP", WaveFTConfig, {"target_modules": "lin0", "n_frequency": 8}),
    ("Vanilla MLP 2 WaveFT", "MLP", WaveFTConfig, {"target_modules": ["lin0"], "n_frequency": 8}),
    ("Vanilla MLP 3 WaveFT", "MLP", WaveFTConfig, {"target_modules": ["lin1"], "n_frequency": 8}),
    ("Vanilla MLP 4 WaveFT", "MLP", WaveFTConfig, {"target_modules": ["lin0", "lin1"], "n_frequency": 8}),
    (
        "Vanilla MLP 5 WaveFT",
        "MLP",
        WaveFTConfig,
        {"target_modules": ["lin0"], "modules_to_save": ["lin1"], "n_frequency": 8},
    ),
    (
        "Vanilla MLP 6 WaveFT",
        "MLP",
        WaveFTConfig,
        {
            "target_modules": ["lin0"],
            "n_frequency": 8,
            "scaling": 25.0,
            "wavelet_family": "db1",
        },
    ),
    ("Vanilla MLP 7 WaveFT", "MLP", WaveFTConfig, {"target_modules": "lin1", "n_frequency": 8, "use_idwt": False}),
    (
        "Vanilla MLP 8 WaveFT",
        "MLP",
        WaveFTConfig,
        {"target_modules": "lin0", "n_frequency": 16, "wavelet_family": "sym2"},
    ),
    (
        "Vanilla MLP 9 WaveFT",
        "MLP",
        WaveFTConfig,
        {"target_modules": "lin0", "n_frequency": 16, "wavelet_family": "sym2", "use_idwt": False},
    ),
    (
        "Vanilla MLP 10 WaveFT",
        "MLP",
        WaveFTConfig,
        {"target_modules": "lin0", "n_frequency": 16, "wavelet_family": "db1", "proportional_parameters": True},
    ),
    ########
    # RoAd #
    ########
    ("Vanilla MLP 1 RoAd", "MLP", RoadConfig, {"target_modules": "lin0", "group_size": 2}),
    ("Vanilla MLP 2 RoAd", "MLP", RoadConfig, {"target_modules": ["lin0"], "group_size": 2}),
    ("Vanilla MLP 3 RoAd", "MLP", RoadConfig, {"target_modules": ["lin1"], "group_size": 2}),
    ("Vanilla MLP 4 RoAd", "MLP", RoadConfig, {"target_modules": ["lin0", "lin1"], "group_size": 2}),
    ("Vanilla MLP 5 RoAd", "MLP", RoadConfig, {"target_modules": ["lin0"], "variant": "road_2", "group_size": 2}),
    ("Vanilla MLP 6 RoAd", "MLP", RoadConfig, {"target_modules": ["lin0"], "variant": "road_4", "group_size": 2}),
    ##########
    # WaveFT #
    ##########
    ("Vanilla MLP 1 WaveFT", "MLP", WaveFTConfig, {"target_modules": "lin0", "n_frequency": 8}),
    ("Vanilla MLP 2 WaveFT", "MLP", WaveFTConfig, {"target_modules": ["lin0"], "n_frequency": 8}),
    ("Vanilla MLP 3 WaveFT", "MLP", WaveFTConfig, {"target_modules": ["lin1"], "n_frequency": 8}),
    ("Vanilla MLP 4 WaveFT", "MLP", WaveFTConfig, {"target_modules": ["lin0", "lin1"], "n_frequency": 8}),
    (
        "Vanilla MLP 5 WaveFT",
        "MLP",
        WaveFTConfig,
        {"target_modules": ["lin0"], "modules_to_save": ["lin1"], "n_frequency": 8},
    ),
    (
        "Vanilla MLP 6 WaveFT",
        "MLP",
        WaveFTConfig,
        {
            "target_modules": ["lin0"],
            "n_frequency": 8,
            "scaling": 25.0,
            "wavelet_family": "db1",
        },
    ),
    ("Vanilla MLP 7 WaveFT", "MLP", WaveFTConfig, {"target_modules": "lin1", "n_frequency": 8, "use_idwt": False}),
    (
        "Vanilla MLP 8 WaveFT",
        "MLP",
        WaveFTConfig,
        {"target_modules": "lin0", "n_frequency": 16, "wavelet_family": "sym2"},
    ),
    (
        "Vanilla MLP 9 WaveFT",
        "MLP",
        WaveFTConfig,
        {"target_modules": "lin0", "n_frequency": 16, "wavelet_family": "sym2", "use_idwt": False},
    ),
    (
        "Vanilla MLP 10 WaveFT",
        "MLP",
        WaveFTConfig,
        {"target_modules": "lin0", "n_frequency": 16, "wavelet_family": "db1", "proportional_parameters": True},
    ),
    ##########
    # DeLoRA #
    ##########
    ("Vanilla MLP 1 DeLoRA", "MLP", DeloraConfig, {"target_modules": "lin0"}),
    ("Vanilla MLP 2 DeLoRA", "MLP", DeloraConfig, {"target_modules": ["lin0"]}),
    ("Vanilla MLP 3 DeLoRA", "MLP", DeloraConfig, {"target_modules": ["lin1"]}),
    ("Vanilla MLP 4 DeLoRA", "MLP", DeloraConfig, {"target_modules": ["lin0", "lin1"]}),
    (
        "Vanilla MLP 5 DeLoRA",
        "MLP",
        DeloraConfig,
        {"target_modules": ["lin0"], "module_dropout": 0.1},
    ),
    ###########
    # BD-LoRA #
    ###########
    (
        "BD-LoRA A only",
        "MLP",
        LoraConfig,
        {
            "target_modules": ["lin0", "lin1"],
            # No `nblocks` here on purpose: exercise the default so the config default is covered.
            "use_bdlora": BdLoraConfig(target_modules_bd_a=["lin0"], match_strict=False),
        },
    ),
    (
        "BD-LoRA B only",
        "MLP",
        LoraConfig,
        {
            "target_modules": ["lin0", "lin1"],
            "use_bdlora": BdLoraConfig(target_modules_bd_b=["lin1"], nblocks=2, match_strict=False),
        },
    ),
    (
        "BD-LoRA both A and B",
        "MLP",
        LoraConfig,
        {
            "target_modules": ["lin0", "lin1"],
            "use_bdlora": BdLoraConfig(target_modules_bd_a=["lin0"], target_modules_bd_b=["lin1"], nblocks=2),
        },
    ),
    #########
    # PSOFT #
    #########
    ("Vanilla MLP 1 PSOFT", "MLP", PsoftConfig, {"target_modules": "lin0", "r": 4, "psoft_alpha": 4}),
    ("Vanilla MLP 2 PSOFT", "MLP", PsoftConfig, {"target_modules": ["lin0"], "r": 4, "psoft_alpha": 4}),
    ("Vanilla MLP 3 PSOFT", "MLP", PsoftConfig, {"target_modules": ["lin1"], "r": 2, "psoft_alpha": 2}),
    ("Vanilla MLP 4 PSOFT", "MLP", PsoftConfig, {"target_modules": ["lin0", "lin1"], "r": 2, "psoft_alpha": 2}),
    (
        "Vanilla MLP 5 PSOFT (modules_to_save)",
        "MLP",
        PsoftConfig,
        {"target_modules": ["lin0"], "modules_to_save": ["lin1"], "r": 4, "psoft_alpha": 4},
    ),
    (
        "Vanilla MLP PSOFT-SO (PSOFT with strict orthogonality)",
        "MLP",
        PsoftConfig,
        {"target_modules": ["lin0"], "r": 4, "psoft_alpha": 4, "psoft_mag_a": False, "psoft_mag_b": False},
    ),
    (
        "Vanilla MLP PSOFT lowrank SVD niter 10",
        "MLP",
        PsoftConfig,
        {"target_modules": ["lin0"], "r": 4, "psoft_alpha": 4, "psoft_svd": "lowrank", "psoft_svd_lowrank_niter": 10},
    ),
    (
        "Vanilla MLP PSOFT Cayley-Neumann approximation term 5",
        "MLP",
        PsoftConfig,
        {
            "target_modules": ["lin0"],
            "r": 4,
            "psoft_alpha": 4,
            "use_cayley_neumann": True,
            "num_cayley_neumann_terms": 5,
            "cayley_neumann_eps": 0.9,
        },
    ),
    (
        "Vanilla MLP PSOFT non-orthogonal R",
        "MLP",
        PsoftConfig,
        {
            "target_modules": ["lin0"],
            "r": 4,
            "psoft_alpha": 4,
            "psoft_orth": False,
            "psoft_mag_a": False,
            "psoft_mag_b": False,
        },
    ),
    (
        "Vanilla MLP PSOFT PiSSA init",
        "MLP",
        PsoftConfig,
        {"target_modules": ["lin0"], "r": 4, "psoft_alpha": 4, "ab_svd_init": "pissa_init"},
    ),
    (
        # fan_in_fan_out=True is not correct for nn.Linear and should be set to False when the layer is created
        "Vanilla MLP PSOFT fan_in_fan_out",
        "MLP",
        PsoftConfig,
        {"target_modules": ["lin0"], "r": 2, "psoft_alpha": 2, "fan_in_fan_out": True},
    ),
    ########
    # Lily  #
    ########
    ("Vanilla MLP 1 Lily", "MLP", LilyConfig, {"target_modules": "lin0", "r": 2, "stride_A": 1, "num_B": 2}),
    ("Vanilla MLP 2 Lily", "MLP", LilyConfig, {"target_modules": ["lin0"], "r": 2, "stride_A": 1, "num_B": 2}),
    ("Vanilla MLP 3 Lily", "MLP", LilyConfig, {"target_modules": ["lin1"], "r": 2, "stride_A": 1, "num_B": 2}),
    ("Vanilla MLP 4 Lily", "MLP", LilyConfig, {"target_modules": ["lin0", "lin1"], "r": 2, "stride_A": 1, "num_B": 2}),
    (
        "Vanilla MLP 5 Lily",
        "MLP",
        LilyConfig,
        {"target_modules": ["lin0"], "r": 4, "stride_A": 1, "num_B": 2},
    ),
    ##########
    # Peanut #
    ##########
    ("Vanilla MLP 1 Peanut", "MLP", PeanutConfig, {"target_modules": "lin0", "r": 2, "depth": 0, "act_fn": "relu"}),
    ("Vanilla MLP 2 Peanut", "MLP", PeanutConfig, {"target_modules": ["lin0"], "r": 2, "depth": 0, "act_fn": "relu"}),
    ("Vanilla MLP 3 Peanut", "MLP", PeanutConfig, {"target_modules": ["lin1"], "r": 2, "depth": 0, "act_fn": "relu"}),
    (
        "Vanilla MLP 4 Peanut",
        "MLP",
        PeanutConfig,
        {"target_modules": ["lin0", "lin1"], "r": 2, "depth": 0, "act_fn": "relu"},
    ),
    ("Vanilla MLP 5 Peanut", "MLP", PeanutConfig, {"target_modules": "lin0", "r": 2, "depth": 1, "act_fn": "gelu"}),
    #######
    # HIRA #
    #######
    ("Vanilla MLP 1 HiRA", "MLP", HiraConfig, {"target_modules": "lin0"}),
    ("Vanilla MLP 2 HiRA", "MLP", HiraConfig, {"target_modules": ["lin0"]}),
    ("Vanilla MLP 3 HiRA", "MLP", HiraConfig, {"target_modules": ["lin1"]}),
    ("Vanilla MLP 4 HiRA", "MLP", HiraConfig, {"target_modules": ["lin0", "lin1"]}),
    ("Vanilla MLP 5 HiRA", "MLP", HiraConfig, {"target_modules": ["lin0"], "modules_to_save": ["lin1"]}),
    (
        "Vanilla MLP 6 HiRA",
        "MLP",
        HiraConfig,
        {
            "target_modules": ["lin0"],
            "hira_dropout": 0.1,
        },
    ),
    ("Embedding + transformers Conv1D 1 HiRA", "EmbConv1D", HiraConfig, {"target_modules": ["conv1d"]}),
    ("Embedding + transformers Conv1D 2 HiRA", "EmbConv1D", HiraConfig, {"target_modules": ["emb"]}),
    ("Embedding + transformers Conv1D 3 HiRA", "EmbConv1D", HiraConfig, {"target_modules": ["emb", "conv1d"]}),
    ("Conv1d HiRA", "Conv1d", HiraConfig, {"target_modules": ["conv1d"]}),
    ("Conv2d 1 HiRA", "Conv2d", HiraConfig, {"target_modules": ["conv2d"]}),
    ("Conv2d 2 HiRA", "Conv2d", HiraConfig, {"target_modules": ["conv2d", "lin0"]}),
    ("Conv3d 1 HiRA", "Conv3d", HiraConfig, {"target_modules": ["conv3d"]}),
    ("Conv3d 2 HiRA", "Conv3d", HiraConfig, {"target_modules": ["conv3d", "lin0"]}),
    ("Conv3d 1x1 HiRA", "Conv3d1x1", HiraConfig, {"target_modules": ["conv3d"]}),
    ##########
    # Adamss #
    ##########
    ("Vanilla MLP 1 Adamss", "MLP", AdamssConfig, {"target_modules": "lin0", "r": 8}),
    ("Vanilla MLP 2 Adamss", "MLP", AdamssConfig, {"target_modules": ["lin0"], "r": 8}),
    ("Vanilla MLP 3 Adamss", "MLP", AdamssConfig, {"target_modules": ["lin1"], "r": 2}),
    ("Vanilla MLP 4 Adamss", "MLP", AdamssConfig, {"target_modules": ["lin0", "lin1"], "r": 8}),
    (
        "Vanilla MLP 5 Adamss with custom params",
        "MLP",
        AdamssConfig,
        {
            "target_modules": ["lin0", "lin1"],
            "r": 8,
            "num_subspaces": 3,
            "subspace_rank": 2,
        },
    ),
    (
        "Vanilla MLP 6 Adamss with ASA",
        "MLP",
        AdamssConfig,
        {
            "target_modules": ["lin0", "lin1"],
            "r": 8,
            "num_subspaces": 6,
            "use_asa": True,
            "asa_target_subspaces": 3,
        },
    ),
    (
        "Vanilla MLP 7 Adamss with dynamic rank",
        "MLP",
        AdamssConfig,
        {
            "target_modules": ["lin0"],
            "r": 8,
            "num_subspaces": 3,
            "use_dynamic_rank": True,
            "svd_threshold": 0.1,
        },
    ),
    ###########
    # AdaLoRA #
    ###########
    (
        "Vanilla MLP 1 AdaLoRA",
        "MLP",
        AdaLoraConfig,
        {"target_modules": ["lin0"], "init_lora_weights": False, "total_step": 1, "orth_reg_weight": 0},
    ),
    (
        "Vanilla MLP 2 AdaLoRA",
        "MLP",
        AdaLoraConfig,
        {"target_modules": ["lin0", "lin1"], "init_lora_weights": False, "total_step": 1},
    ),
    (
        "Conv2d 1 AdaLoRA",
        "Conv2d",
        AdaLoraConfig,
        {"target_modules": ["conv2d"], "init_lora_weights": False, "total_step": 1},
    ),
    (
        "Conv2d 2 AdaLoRA",
        "Conv2d",
        AdaLoraConfig,
        {"target_modules": ["conv2d", "lin0"], "init_lora_weights": False, "total_step": 1},
    ),
]
ALL_PEFT_CONFIG_CLASSES = sorted({row[2] for row in TEST_CASES}, key=lambda cls: cls.__name__)
ALL_PEFT_CONFIG_CASES = [
    next(row for row in TEST_CASES if row[2] is config_cls) for config_cls in ALL_PEFT_CONFIG_CLASSES
]

MODULES_TO_SAVE_TEST_CASES = []
for config_cls in ALL_PEFT_CONFIG_CLASSES:
    for case in TEST_CASES:
        if case[1] == "MLP" and case[2] is config_cls and case[3].get("modules_to_save"):
            MODULES_TO_SAVE_TEST_CASES.append(case)
            break

# For this test matrix, each tuple consists of:
# - test name
# - tuner method
# - config_cls
# - 1st config kwargs
# - 2nd config kwargs
# The model used for this test is `MLP`, which uses linear layers `lin0` and `lin1`
MULTIPLE_ACTIVE_ADAPTERS_TEST_CASES = [
    (
        "LoRA Same",
        "lora",
        LoraConfig,
        {"target_modules": ["lin0"], "init_lora_weights": False},
        {"target_modules": ["lin0"], "init_lora_weights": False},
    ),
    (
        "LoRA Different",
        "lora",
        LoraConfig,
        {"target_modules": ["lin0"], "init_lora_weights": False},
        {"target_modules": ["lin1"], "init_lora_weights": False},
    ),
    (
        "LoRA + trainable tokens Same",
        "lora+trainable_tokens",
        LoraConfig,
        {"target_modules": ["lin0"], "init_lora_weights": False, "trainable_token_indices": {"emb": [0, 1, 2]}},
        {"target_modules": ["lin0"], "init_lora_weights": False, "trainable_token_indices": {"emb": [3, 4, 5, 6]}},
    ),
    (
        "LoRA + trainable tokens Different",
        "lora+trainable_tokens",
        LoraConfig,
        {"target_modules": ["lin0"], "init_lora_weights": False, "trainable_token_indices": {"emb": [0, 1, 2]}},
        {"target_modules": ["conv1d"], "init_lora_weights": False, "trainable_token_indices": {"emb": [3, 4, 5, 6]}},
    ),
    (
        "LoRA targeting nn.Parameter Same",
        "lora",
        LoraConfig,
        {"target_parameters": ["lin0.weight"], "init_lora_weights": False},
        {"target_parameters": ["lin0.weight"], "init_lora_weights": False},
    ),
    (
        "LoRA targeting nn.Parameter Different",
        "lora",
        LoraConfig,
        {"target_parameters": ["lin0.weight"], "init_lora_weights": False},
        {"target_parameters": ["lin1.weight"], "init_lora_weights": False},
    ),
    (
        "IA3 Same",
        "ia3",
        IA3Config,
        {
            "target_modules": ["lin0"],
            "feedforward_modules": ["lin0"],
            "init_ia3_weights": False,
        },
        {
            "target_modules": ["lin0"],
            "feedforward_modules": ["lin0"],
            "init_ia3_weights": False,
        },
    ),
    (
        "IA3 Different",
        "ia3",
        IA3Config,
        {
            "target_modules": ["lin0"],
            "feedforward_modules": ["lin0"],
            "init_ia3_weights": False,
        },
        {
            "target_modules": ["lin1"],
            "feedforward_modules": ["lin1"],
            "init_ia3_weights": False,
        },
    ),
    (
        "BEFT Same",
        "beft",
        BeftConfig,
        {
            "target_modules": ["lin0"],
            "init_weights": False,
        },
        {
            "target_modules": ["lin0"],
            "init_weights": False,
        },
    ),
    (
        "BEFT Different",
        "beft",
        BeftConfig,
        {
            "target_modules": ["lin0"],
            "init_weights": False,
        },
        {
            "target_modules": ["lin1"],
            "init_weights": False,
        },
    ),
    (
        "AdaLora Same",
        "adalora",
        AdaLoraConfig,
        {"target_modules": ["lin0"], "init_lora_weights": False, "inference_mode": True, "total_step": 1},
        {"target_modules": ["lin0"], "init_lora_weights": False, "inference_mode": True, "total_step": 1},
    ),
    (
        "AdaLora Different",
        "adalora",
        AdaLoraConfig,
        {"target_modules": ["lin0"], "init_lora_weights": False, "inference_mode": True, "total_step": 1},
        {"target_modules": ["lin1"], "init_lora_weights": False, "inference_mode": True, "total_step": 1},
    ),
    (
        "FourierFT Same",
        "fourierft",
        FourierFTConfig,
        {"n_frequency": 10, "target_modules": ["lin0"]},
        {"n_frequency": 10, "target_modules": ["lin0"]},
    ),
    (
        "FourierFT Different",
        "fourierft",
        FourierFTConfig,
        {"n_frequency": 10, "target_modules": ["lin0"]},
        {"n_frequency": 10, "target_modules": ["lin1"]},
    ),
    (
        "GraLoRA Same",
        "gralora",
        GraloraConfig,
        {"target_modules": ["lin0"], "init_weights": False},
        {"target_modules": ["lin0"], "init_weights": False},
    ),
    (
        "GraLoRA Different",
        "gralora",
        GraloraConfig,
        {"target_modules": ["lin0"], "init_weights": False},
        {"target_modules": ["lin1"], "init_weights": False},
    ),
    (
        "GLoRA Same",
        "glora",
        GloraConfig,
        {"target_modules": ["lin0"], "init_weights": False},
        {"target_modules": ["lin0"], "init_weights": False},
    ),
    (
        "GLoRA Different",
        "glora",
        GloraConfig,
        {"target_modules": ["lin0"], "init_weights": False},
        {"target_modules": ["lin1"], "init_weights": False},
    ),
    (
        "SHiRA Same",
        "shira",
        ShiraConfig,
        {"r": 1, "target_modules": ["lin0"], "init_weights": False},
        {"r": 1, "target_modules": ["lin0"], "init_weights": False},
    ),
    (
        "SHiRA Different",
        "shira",
        ShiraConfig,
        {"r": 1, "target_modules": ["lin0"], "init_weights": False},
        {"r": 1, "target_modules": ["lin1"], "init_weights": False},
    ),
    (
        "PaCA Same",
        "paca",
        PacaConfig,
        {"r": 2, "target_modules": ["lin0"], "init_weights": False},
        {"r": 2, "target_modules": ["lin0"], "init_weights": False},
    ),
    (
        "PaCA Different",
        "paca",
        PacaConfig,
        {"r": 2, "target_modules": ["lin0"], "init_weights": False},
        {"r": 2, "target_modules": ["lin1"], "init_weights": False},
    ),
    # the selected columns of the two adapters overlap (2 and 4), the updates of both are added there
    (
        "PaCA Overlapping",
        "paca",
        PacaConfig,
        {"r": 4, "target_modules": ["lin0"], "init_weights": False, "paca_indices_pattern": {"lin0": [0, 2, 4, 6]}},
        {
            "r": 4,
            "paca_alpha": 2,
            "target_modules": ["lin0"],
            "init_weights": False,
            "paca_indices_pattern": {"lin0": [2, 4, 7, 9]},
        },
    ),
    # Check Supra (r set) here: if the hybrid works with multiple adapters, pure Super does too.
    (
        "Supertuning Same",
        "supertuning",
        SupertuningConfig,
        {"sparsity": 0.5, "target_modules": ["lin0"], "r": 2, "init_weights": False},
        {"sparsity": 0.5, "target_modules": ["lin0"], "r": 2, "init_weights": False},
    ),
    (
        "Supertuning Different",
        "supertuning",
        SupertuningConfig,
        {"sparsity": 0.5, "target_modules": ["lin0"], "r": 2, "init_weights": False},
        {"sparsity": 0.5, "target_modules": ["lin1"], "r": 2, "init_weights": False},
    ),
    # Note: Currently, we cannot target lin0 and lin1 with different adapters when using VeRA. The reason is that the
    # first adapter being created will result in a vera_A or vera_B shape that is too small for the next adapter
    # (remember that VeRA shares these parameters across all layers), which results in an error.
    (
        "VeRA Same",
        "vera",
        VeraConfig,
        {"target_modules": ["lin0"], "init_weights": False},
        {"target_modules": ["lin0"], "init_weights": False},
    ),
    (
        "FRoD Same",
        "frod",
        FrodConfig,
        {"target_modules": ["lin0"], "init_weights": False},
        {"target_modules": ["lin0"], "init_weights": False},
    ),
    # Note: PVeRA presents the same problem mentioned above for VeRA.
    (
        "PVeRA Same",
        "pvera",
        PveraConfig,
        {"target_modules": ["lin0"], "init_weights": False},
        {"target_modules": ["lin0"], "init_weights": False},
    ),
    # Note: RandLora may present the same problem mentioned above for Vera.
    (
        "RandLora Same",
        "randlora",
        RandLoraConfig,
        {"target_modules": ["lin0"], "init_weights": False},
        {"target_modules": ["lin0"], "init_weights": False},
    ),
    (
        "UniLora Same",
        "unilora",
        UniLoraConfig,
        {"target_modules": ["lin0"], "theta_d_length": 101, "init_weights": False},
        {"target_modules": ["lin0"], "theta_d_length": 101, "init_weights": False},
    ),
    (
        "HRA Same",
        "hra",
        HRAConfig,
        {"target_modules": ["lin0"], "init_weights": False},
        {"target_modules": ["lin0"], "init_weights": False},
    ),
    (
        "HRA Different",
        "hra",
        HRAConfig,
        {"target_modules": ["lin0"], "init_weights": False},
        {"target_modules": ["lin1"], "init_weights": False},
    ),
    (
        # qr gives scale-independent (O(1)) updates at random init; the default relu update is ~|P|^2 and too small
        # here for the adapters' outputs to differ beyond tolerance.
        "DEFT Same",
        "deft",
        DeftConfig,
        {"target_modules": ["lin0"], "init_weights": False, "decomposition_method": "qr"},
        {"target_modules": ["lin0"], "init_weights": False, "decomposition_method": "qr"},
    ),
    (
        "DEFT Different",
        "deft",
        DeftConfig,
        {"target_modules": ["lin0"], "init_weights": False, "decomposition_method": "qr"},
        {"target_modules": ["lin1"], "init_weights": False, "decomposition_method": "qr"},
    ),
    (
        "MiSS Same",
        "miss",
        MissConfig,
        {"target_modules": ["lin0"], "init_weights": False, "r": 2},
        {"target_modules": ["lin0"], "init_weights": False, "r": 2},
    ),
    (
        "MiSS Different",
        "miss",
        MissConfig,
        {"target_modules": ["lin0"], "init_weights": False, "r": 2},
        {"target_modules": ["lin1"], "init_weights": False, "r": 2},
    ),
    # Not testing "mini" initialization targeting the same layer, because The matrix is initialized to all zeros in MiSS-mini mode.
    (
        "VBLoRA Same",
        "vblora",
        VBLoRAConfig,
        {"target_modules": ["lin0"], "vector_length": 2, "init_vector_bank_bound": 0.1},
        {"target_modules": ["lin0"], "vector_length": 2, "init_vector_bank_bound": 0.1},
    ),
    (
        "VBLoRA Different",
        "vblora",
        VBLoRAConfig,
        {"target_modules": ["lin0"], "vector_length": 2, "init_vector_bank_bound": 0.1},
        {"target_modules": ["lin1"], "vector_length": 2, "init_vector_bank_bound": 0.1},
    ),
    (
        "BOFT Same",
        "boft",
        BOFTConfig,
        {"target_modules": ["lin0"], "init_weights": False, "boft_block_size": 2},
        {"target_modules": ["lin0"], "init_weights": False, "boft_block_size": 2},
    ),
    (
        "BOFT Different",
        "boft",
        BOFTConfig,
        {"target_modules": ["lin0"], "init_weights": False, "boft_block_size": 2},
        {"target_modules": ["lin1"], "init_weights": False, "boft_block_size": 2},
    ),
    (
        "WaveFT Same",
        "waveft",
        WaveFTConfig,
        {"target_modules": ["lin0"], "init_weights": False, "n_frequency": 8},
        {"target_modules": ["lin0"], "init_weights": False, "n_frequency": 8},
    ),
    (
        "WaveFT Different",
        "waveft",
        WaveFTConfig,
        {"target_modules": ["lin0"], "init_weights": False, "n_frequency": 8},
        {"target_modules": ["lin1"], "init_weights": False, "n_frequency": 8},
    ),
    (
        "RoAd Same",
        "road",
        RoadConfig,
        {"target_modules": ["lin0"], "init_weights": False, "group_size": 2},
        {"target_modules": ["lin0"], "init_weights": False, "group_size": 2},
    ),
    (
        "RoAd Different",
        "road",
        RoadConfig,
        {"target_modules": ["lin0"], "init_weights": False, "group_size": 2},
        {"target_modules": ["lin1"], "init_weights": False, "group_size": 2},
    ),
    (
        "RoAd 2 Different",
        "road",
        RoadConfig,
        {"target_modules": ["lin0"], "init_weights": False, "variant": "road_1", "group_size": 2},
        {"target_modules": ["lin1"], "init_weights": False, "variant": "road_2", "group_size": 2},
    ),
    (
        "RoAd 4 Different",
        "road",
        RoadConfig,
        {"target_modules": ["lin0"], "init_weights": False, "variant": "road_1", "group_size": 2},
        {"target_modules": ["lin1"], "init_weights": False, "variant": "road_4", "group_size": 2},
    ),
    (
        "WaveFT Same",
        "waveft",
        WaveFTConfig,
        {"target_modules": ["lin0"], "init_weights": False, "n_frequency": 8},
        {"target_modules": ["lin0"], "init_weights": False, "n_frequency": 8},
    ),
    (
        "WaveFT Different",
        "waveft",
        WaveFTConfig,
        {"target_modules": ["lin0"], "init_weights": False, "n_frequency": 8},
        {"target_modules": ["lin1"], "init_weights": False, "n_frequency": 8},
    ),
    (
        "DeLoRA Same",
        "delora",
        DeloraConfig,
        {"target_modules": ["lin0"], "init_weights": False},
        {"target_modules": ["lin0"], "init_weights": False},
    ),
    (
        "DeLoRA Different",
        "delora",
        DeloraConfig,
        {"target_modules": ["lin0"], "init_weights": False},
        {"target_modules": ["lin1"], "init_weights": False},
    ),
    (
        "PSOFT Same",
        "psoft",
        PsoftConfig,
        {"target_modules": ["lin0"], "r": 4, "psoft_alpha": 4, "init_weights": False},
        {"target_modules": ["lin0"], "r": 4, "psoft_alpha": 4, "init_weights": False},
    ),
    (
        "PSOFT Different",
        "psoft",
        PsoftConfig,
        {"target_modules": ["lin0"], "r": 2, "psoft_alpha": 2, "init_weights": False},
        {"target_modules": ["lin1"], "r": 2, "psoft_alpha": 2, "init_weights": False},
    ),
    (
        "Lily Same",
        "lily",
        LilyConfig,
        {"target_modules": ["lin0"], "r": 2, "stride_A": 1, "num_B": 2, "init_weights": False},
        {"target_modules": ["lin0"], "r": 2, "stride_A": 1, "num_B": 2, "init_weights": False},
    ),
    (
        "Lily Different",
        "lily",
        LilyConfig,
        {"target_modules": ["lin0"], "r": 2, "stride_A": 1, "num_B": 2, "init_weights": False},
        {"target_modules": ["lin1"], "r": 2, "stride_A": 1, "num_B": 2, "init_weights": False},
    ),
    (
        "Peanut Same",
        "peanut",
        PeanutConfig,
        {"target_modules": ["lin0"], "r": 2, "depth": 1, "act_fn": "relu", "init_weights": False},
        {"target_modules": ["lin0"], "r": 2, "depth": 1, "act_fn": "relu", "init_weights": False},
    ),
    (
        "Peanut Different",
        "peanut",
        PeanutConfig,
        {"target_modules": ["lin0"], "r": 2, "depth": 1, "act_fn": "relu", "init_weights": False},
        {"target_modules": ["lin1"], "r": 2, "depth": 1, "act_fn": "relu", "init_weights": False},
    ),
    (
        "HiRA Same",
        "hira",
        HiraConfig,
        {"target_modules": ["lin0"], "init_weights": False},
        {"target_modules": ["lin0"], "init_weights": False},
    ),
    (
        "HiRA Different",
        "hira",
        HiraConfig,
        {"target_modules": ["lin0"], "init_weights": False},
        {"target_modules": ["lin1"], "init_weights": False},
    ),
    # BD-LoRA different encounters issues as the adapter weights have different shapes then
    # for TinyLoRA, use uniform init, which allows the different adapters to be sufficiently different that they don't
    # produce identical results within allowed tolerance
    (
        "TinyLoRA Same",
        "tinylora",
        TinyLoraConfig,
        {"target_modules": ["lin0"], "init_weights": "uniform"},
        {"target_modules": ["lin0"], "init_weights": "uniform"},
    ),
    (
        "TinyLoRA Different",
        "tinylora",
        TinyLoraConfig,
        {"target_modules": ["lin0"], "init_weights": "uniform"},
        {"target_modules": ["lin1"], "init_weights": "uniform"},
    ),
    (
        "LoHa Same",
        "loha",
        LoHaConfig,
        {"target_modules": ["lin0"], "init_weights": False},
        {"target_modules": ["lin0"], "init_weights": False},
    ),
    (
        "LoHa Different",
        "loha",
        LoHaConfig,
        {"target_modules": ["lin0"], "init_weights": False},
        {"target_modules": ["lin1"], "init_weights": False},
    ),
    (
        "LoKr Same",
        "lokr",
        LoKrConfig,
        {"target_modules": ["lin0"], "init_weights": False},
        {"target_modules": ["lin0"], "init_weights": False},
    ),
    (
        "LoKr Different",
        "lokr",
        LoKrConfig,
        {"target_modules": ["lin0"], "init_weights": False},
        {"target_modules": ["lin1"], "init_weights": False},
    ),
    (
        "OFT Same",
        "oft",
        OFTConfig,
        {"target_modules": ["lin0"], "init_weights": False, "oft_block_size": 2},
        {"target_modules": ["lin0"], "init_weights": False, "oft_block_size": 2},
    ),
    (
        "OFT Different",
        "oft",
        OFTConfig,
        {"target_modules": ["lin0"], "init_weights": False, "oft_block_size": 2},
        {"target_modules": ["lin1"], "init_weights": False, "oft_block_size": 2},
    ),
    # Note: Multiple C3A adapters applied to the same layer fails with shape mismatch
    (
        "C3A Different",
        "c3a",
        C3AConfig,
        {"target_modules": ["lin0"], "init_weights": False, "block_size": 2},
        {"target_modules": ["lin1"], "init_weights": False, "block_size": 2},
    ),
    (
        "AdaMSS Same",
        "adamss",
        AdamssConfig,
        {"target_modules": ["lin0"], "r": 8, "num_subspaces": 2, "init_weights": False},
        {"target_modules": ["lin0"], "r": 8, "num_subspaces": 2, "init_weights": False},
    ),
    (
        "AdaMSS Different",
        "adamss",
        AdamssConfig,
        {"target_modules": ["lin0"], "r": 8, "num_subspaces": 2, "init_weights": False},
        {"target_modules": ["lin1"], "r": 2, "num_subspaces": 2, "init_weights": False},
    ),
]


def _skip_tests_with_multiple_adapters_with_target_parameters(config_cls, config_kwargs):
    if (config_cls == LoraConfig) and config_kwargs.get("target_parameters"):
        pytest.skip("LoRA with multiple adapters with target_parameters is not supported")
    if config_cls is AdaLoraConfig:
        pytest.skip("AdaLoRA only supports a single trainable adapter")


class MLP(nn.Module):
    def __init__(self, bias=True):
        super().__init__()
        self.lin0 = nn.Linear(10, 20, bias=bias)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(0.5)
        self.lin1 = nn.Linear(20, 2, bias=bias)
        self.sm = nn.LogSoftmax(dim=-1)
        self.dtype = torch.float

    def forward(self, X):
        X = X.to(self.dtype)
        X = self.lin0(X)
        X = self.relu(X)
        X = self.drop(X)
        X = self.lin1(X)
        X = self.sm(X)
        return X


class MLPWithGRU(nn.Module):
    def __init__(self, bias=True):
        super().__init__()
        self.lin0 = nn.Linear(10, 20, bias=bias)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(0.5)
        self.gru = nn.GRU(input_size=20, hidden_size=20, num_layers=1, batch_first=True, bias=bias)
        self.fc = nn.Linear(20, 2, bias=bias)
        self.sm = nn.LogSoftmax(dim=-1)
        self.dtype = torch.float

    def forward(self, X):
        X = X.to(self.dtype)
        X = self.lin0(X)
        X = self.relu(X)
        X = self.drop(X)
        X = X.unsqueeze(1)
        X, _ = self.gru(X)
        X = X.squeeze(1)
        X = self.fc(X)
        X = self.sm(X)
        return X


class MLP_LayerNorm(nn.Module):
    def __init__(self, bias=True):
        super().__init__()
        self.layernorm0 = nn.LayerNorm(10, 10)
        self.lin0 = nn.Linear(10, 20, bias=bias)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(0.5)
        self.layernorm1 = nn.LayerNorm(20, 20)
        self.lin1 = nn.Linear(20, 2, bias=bias)
        self.sm = nn.LogSoftmax(dim=-1)
        self.dtype = torch.float

    def forward(self, X):
        X = X.to(self.dtype)
        X = self.layernorm0(X)
        X = self.lin0(X)
        X = self.relu(X)
        X = self.drop(X)
        X = self.layernorm1(X)
        X = self.lin1(X)
        X = self.sm(X)
        return X


class MLP2(nn.Module):
    def __init__(self, bias=True):
        super().__init__()
        self.lin0 = nn.Linear(10, 32, bias=bias)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(0.5)
        self.lin1 = nn.Linear(32, 2, bias=bias)
        self.sm = nn.LogSoftmax(dim=-1)
        self.dtype = torch.float

    def forward(self, X):
        X = X.to(self.dtype)
        X = self.lin0(X)
        X = self.relu(X)
        X = self.drop(X)
        X = self.lin1(X)
        X = self.sm(X)
        return X


class Block(nn.Module):
    def __init__(self, bias=True, size=10):
        super().__init__()
        self.lin0 = nn.Linear(size, size, bias=bias)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(0.5)
        self.lin1 = nn.Linear(size, size, bias=bias)

    def forward(self, X):
        X = X.float()
        X = self.lin0(X)
        X = self.relu(X)
        X = self.drop(X)
        X = self.lin1(X)
        return X


class DeepMLP(nn.Module):
    def __init__(self, bias=True, num_hidden_layers=12, size=10):
        super().__init__()
        self.layers = nn.ModuleList([Block(bias=bias, size=size) for _ in range(num_hidden_layers)])
        self.out = nn.Linear(10, 2, bias=bias)
        self.sm = nn.LogSoftmax(dim=-1)

    def forward(self, X):
        X = X.float(X)
        for layer in self.layers:
            X = layer(X)
        X = self.out(X)
        X = self.sm(X)
        return X


class ModelEmbConv1D(nn.Module):
    def __init__(self, emb_size=100):
        super().__init__()
        self.emb = nn.Embedding(emb_size, 5)
        self.conv1d = Conv1D(1, 5)
        self.relu = nn.ReLU()
        self.flat = nn.Flatten()
        self.lin0 = nn.Linear(10, 2)
        self.sm = nn.LogSoftmax(dim=-1)

    def forward(self, X):
        X = self.emb(X)
        X = self.conv1d(X)
        X = self.relu(X)
        X = self.flat(X)
        X = self.lin0(X)
        X = self.sm(X)
        return X


class ModelEmbWithEmbeddingUtils(nn.Module):
    # Adds `get_input_embeddings` and `get_output_embeddings` methods to mimic 🤗 transformers models
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(100, 5)
        self.conv1d = Conv1D(1, 5)
        self.relu = nn.ReLU()
        self.flat = nn.Flatten()
        self.lin0 = nn.Linear(10, 2)
        self.sm = nn.LogSoftmax(dim=-1)

    def forward(self, X):
        X = self.embed_tokens(X)
        X = self.conv1d(X)
        X = self.relu(X)
        X = self.flat(X)
        X = self.lin0(X)
        X = self.sm(X)
        return X

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return None


class ModelEmbWithSibling(nn.Module):
    # Like ModelEmbWithEmbeddingUtils, but with a frozen module whose name has the embedding module name as a prefix,
    # i.e. "embed_tokens_extra" next to "embed_tokens".
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(100, 5)
        # same shape, same prefix
        self.embed_tokens_extra = nn.Embedding(100, 5)
        self.lin0 = nn.Linear(5, 2)

    def forward(self, X):
        return self.lin0(self.embed_tokens(X) + self.embed_tokens_extra(X))

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return None


class ModelConv1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1d = nn.Conv1d(1, 1, 2)
        self.relu = nn.ReLU()
        self.flat = nn.Flatten()
        self.lin0 = nn.Linear(9, 2)
        self.sm = nn.LogSoftmax(dim=-1)
        self.dtype = torch.float

    def forward(self, X):
        X = X.to(self.dtype)
        X = X.reshape(-1, 1, 10)
        X = self.conv1d(X)
        X = self.relu(X)
        X = self.flat(X)
        X = self.lin0(X)
        X = self.sm(X)
        return X


class ModelConv1DBigger(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1d = nn.Conv1d(64, 16, 2)
        self.relu = nn.ReLU()
        self.flat = nn.Flatten()
        self.lin0 = nn.Linear(144, 2)
        self.sm = nn.LogSoftmax(dim=-1)
        self.dtype = torch.float

    def forward(self, X):
        X = X.to(self.dtype)
        X = X.reshape(-1, 1, 10)
        X = torch.concat([X] * 64, dim=1)
        X = self.conv1d(X)
        X = self.relu(X)
        X = self.flat(X)
        X = self.lin0(X)
        X = self.sm(X)
        return X


class ModelConv1DGroups(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1d = nn.Conv1d(8, 8, 3, groups=2)
        self.relu = nn.ReLU()
        self.flat = nn.Flatten()
        self.lin0 = nn.Linear(64, 2)
        self.sm = nn.LogSoftmax(dim=-1)
        self.dtype = torch.float

    def forward(self, X):
        X = X.to(self.dtype).reshape(-1, 1, 10)
        X = torch.concat([X] * 8, dim=1)
        X = self.conv1d(X)
        X = self.relu(X)
        X = self.flat(X)
        X = self.lin0(X)
        return self.sm(X)


class ModelConv2D(nn.Module):
    def __init__(self, bias=True, kernel_size=3, **conv_kwargs):
        super().__init__()
        self.conv2d = nn.Conv2d(5, 10, kernel_size, bias=bias, **conv_kwargs)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flat = nn.Flatten()
        self.lin0 = nn.Linear(10, 2)
        self.sm = nn.LogSoftmax(dim=-1)
        self.dtype = torch.float

    def forward(self, X):
        X = X.to(self.dtype)
        # Preserve existing flattened 2D inputs while allowing direct 4D inputs for padding tests.
        if X.ndim == 2:
            X = X.reshape(-1, 5, 3, 3)
        X = self.conv2d(X)
        X = self.relu(X)
        X = self.pool(X)
        X = self.flat(X)
        X = self.lin0(X)
        X = self.sm(X)
        return X


class ModelConv2D2(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin0 = nn.Linear(10, 40)
        self.conv2d = nn.Conv2d(8, 32, 3)
        self.relu = nn.ReLU()
        self.flat = nn.Flatten()
        self.lin1 = nn.Linear(32, 2)
        self.sm = nn.LogSoftmax(dim=-1)
        self.dtype = torch.float

    def forward(self, X):
        X = X.to(self.dtype)
        X = self.lin0(X)
        X = self.relu(X)
        X = X.reshape(-1, 8, 3, 3)
        X = self.conv2d(X)
        X = self.relu(X)
        X = self.flat(X)
        X = self.lin1(X)
        X = self.sm(X)
        return X


class ModelConv2D1x1(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv2d = nn.Conv2d(1, 10, kernel_size=(1, 1), padding=0)
        self.relu = nn.ReLU()
        self.flat = nn.Flatten()
        self.lin0 = nn.Linear(10 * 3 * 3, 2)
        self.sm = nn.LogSoftmax(dim=-1)
        self.dtype = torch.float

    def forward(self, X):
        X = X.to(self.dtype)
        X = X.reshape(-1, 1, 3, 3)
        X = self.conv2d(X)
        X = self.relu(X)
        X = self.flat(X)
        X = self.lin0(X)
        X = self.sm(X)
        return X


class ModelConv2DGroups(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin0 = nn.Linear(90, 288)
        # groups is set as 8 since default r=8
        # hence to make r divisible by groups
        self.conv2d = nn.Conv2d(16, 16, 3, groups=8)
        self.relu = nn.ReLU()
        self.flat = nn.Flatten()
        self.lin1 = nn.Linear(16, 2)
        self.sm = nn.LogSoftmax(dim=-1)
        self.dtype = torch.float

    def forward(self, X):
        X = X.to(self.dtype)
        X = X.flatten()
        X = self.lin0(X)
        X = X.reshape(2, 16, 3, 3)
        X = self.conv2d(X)
        X = self.relu(X)
        X = self.flat(X)
        X = self.lin1(X)
        X = self.sm(X)
        return X


class ModelConv2DGroups2(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv2d = nn.Conv2d(16, 32, 3, padding=1, groups=2)
        self.relu = nn.ReLU()
        self.flat = nn.Flatten()
        self.lin0 = nn.Linear(12800, 2)
        self.sm = nn.LogSoftmax(dim=-1)
        self.dtype = torch.float

    def forward(self, X):
        # Note: needs a different input shape, thus ignore original input
        X = torch.arange(9 * 16 * 20 * 20).view([9, 16, 20, 20]).to(self.conv2d.weight.device)
        X = X.to(self.dtype)
        X = self.conv2d(X)
        X = self.relu(X)
        X = self.flat(X)
        X = self.lin0(X)
        X = self.sm(X)
        return X


class ModelConv1DKernel1(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels=3, out_channels=10, kernel_size=1)
        self.relu = nn.ReLU()
        self.flat = nn.Flatten()
        self.lin0 = nn.Linear(10 * 10, 2)
        self.dtype = torch.float

    def forward(self, x):
        x = x.to(self.dtype)
        x = x.reshape(-1, 3, 10)  # batch, channels, seq_len
        x = self.conv1d(x)
        x = self.relu(x)
        x = self.flat(x)
        x = self.lin0(x)
        return x


class ModelConv3D(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv3d = nn.Conv3d(5, 10, 3)
        self.relu = nn.ReLU()
        self.flat = nn.Flatten()
        self.lin0 = nn.Linear(10, 2)
        self.sm = nn.LogSoftmax(dim=-1)
        self.dtype = torch.float

    def forward(self, X):
        X = X.to(self.dtype)
        # If necessary, convert from 2D image to 3D volume
        if X.dim() == 2:
            X = torch.stack([X] * 3, dim=-1)
        X = X.reshape(-1, 5, 3, 3, 3)
        X = self.conv3d(X)
        X = self.relu(X)
        X = self.flat(X)
        X = self.lin0(X)
        X = self.sm(X)
        return X


class ModelConv3D1x1(nn.Module):
    def __init__(self):
        super().__init__()
        # pointwise 3d convolution, as used e.g. in the downsample shortcuts of 3d resnets, see #3768
        self.conv3d = nn.Conv3d(5, 10, kernel_size=1)
        self.relu = nn.ReLU()
        self.flat = nn.Flatten()
        self.lin0 = nn.Linear(10 * 3 * 3 * 3, 2)
        self.sm = nn.LogSoftmax(dim=-1)
        self.dtype = torch.float

    def forward(self, X):
        X = X.to(self.dtype)
        # If necessary, convert from 2D image to 3D volume
        if X.dim() == 2:
            X = torch.stack([X] * 3, dim=-1)
        X = X.reshape(-1, 5, 3, 3, 3)
        X = self.conv3d(X)
        X = self.relu(X)
        X = self.flat(X)
        X = self.lin0(X)
        X = self.sm(X)
        return X


class ModelMha(nn.Module):
    def __init__(self):
        super().__init__()
        self.mha = nn.MultiheadAttention(10, 2)
        self.lin0 = nn.Linear(10, 2)
        self.sm = nn.LogSoftmax(dim=-1)
        self.dtype = torch.float

    def forward(self, X):
        X = X.to(self.dtype)
        X, _ = self.mha(X, X, X)
        X = self.lin0(X)
        X = self.sm(X)
        return X


class _LinearUsingParameter(nn.Module):
    # Linear layer equivalent
    def __init__(self, in_features, out_features, bias=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.ones(out_features))

    def forward(self, x):
        return x @ self.weight + self.bias


class MlpUsingParameters(nn.Module):
    # MLP that uses layers whose parameters need to be targeted with target_parameters
    def __init__(self, bias=True):
        super().__init__()

        self.lin0 = _LinearUsingParameter(10, 20, bias=bias)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(0.5)
        self.lin1 = _LinearUsingParameter(20, 2, bias=bias)
        self.sm = nn.LogSoftmax(dim=-1)
        self.dtype = torch.float

    def forward(self, X):
        X = X.to(self.dtype)
        X = self.lin0(X)
        X = self.relu(X)
        X = self.drop(X)
        X = self.lin1(X)
        X = self.sm(X)
        return X


class MockTransformerWrapper:
    """Mock class to behave like a transformers model.

    This is needed because the tests initialize the model by calling transformers_class.from_pretrained.

    """

    @classmethod
    def from_pretrained(cls, model_id, dtype=None):
        # set the seed so that from_pretrained always returns the same model
        torch.manual_seed(0)

        if dtype is None:
            dtype = torch.float32

        if model_id == "MLP":
            return MLP().to(dtype)

        if model_id == "EmbConv1D":
            return ModelEmbConv1D().to(dtype)

        if model_id == "Conv1d":
            return ModelConv1D().to(dtype)

        if model_id == "Conv1dBigger":
            return ModelConv1DBigger().to(dtype)

        if model_id == "Conv1dGroups":
            return ModelConv1DGroups().to(dtype)

        if model_id == "Conv2d":
            return ModelConv2D().to(dtype)

        if model_id == "Conv2d1x1":
            return ModelConv2D1x1().to(dtype)

        if model_id == "Conv1dKernel1":
            return ModelConv1DKernel1().to(dtype)

        if model_id == "Conv2dGroups":
            return ModelConv2DGroups().to(dtype)

        if model_id == "Conv2dGroups2":
            return ModelConv2DGroups2().to(dtype)

        if model_id == "Conv3d":
            return ModelConv3D().to(dtype)

        if model_id == "Conv3d1x1":
            return ModelConv3D1x1().to(dtype)

        if model_id == "MLP_LayerNorm":
            return MLP_LayerNorm().to(dtype)

        if model_id == "MLP2":
            return MLP2().to(dtype)

        if model_id == "Conv2d2":
            return ModelConv2D2().to(dtype)

        if model_id == "MHA":
            return ModelMha().to(dtype)

        if model_id == "MlpUsingParameters":
            return MlpUsingParameters().to(dtype)

        raise ValueError(f"model_id {model_id} not implemented")


class TestPeftCustomModel(PeftCommonTester):
    """
    Implements the tests for custom models.

    Most tests should just call the parent class, e.g. test_save_pretrained calls self._test_save_pretrained. Override
    this if custom models don't work with the parent test method.

    """

    transformers_class = MockTransformerWrapper

    @pytest.fixture(autouse=True)
    def allow_custom_models(self, monkeypatch):
        # hub_online_once skips non-tiny models on MacOS CI runners unless is_custom_model=True is set. We want the
        # tests in this test class to run, but the custom models are not recognized as tiny. Therefore, set
        # is_custom_model explicitly to True. Note that this fixture is only active inside testing_common.py, so any
        # test in this class that doesn't go through testing_common.py still must set this argument explicitly.
        monkeypatch.setattr(testing_common, "hub_online_once", partial(hub_online_once, is_custom_model=True))

    def prepare_inputs_for_testing(self):
        X = torch.arange(90).view(9, 10).to(self.torch_device)
        return {"X": X}

    @pytest.mark.parametrize(
        ("conv_cls", "input_shape"),
        [
            pytest.param(nn.Conv1d, (2, 1, 8), id="conv1d"),
            pytest.param(nn.Conv2d, (2, 1, 8, 8), id="conv2d"),
            pytest.param(nn.Conv3d, (2, 1, 8, 8, 8), id="conv3d"),
        ],
    )
    def test_lora_conv_preserves_dilation_and_padding_mode(self, conv_cls, input_shape):
        # Regression test for https://github.com/huggingface/peft/issues/3697
        class DilatedConvModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = conv_cls(1, 2, kernel_size=3, padding=2, dilation=2, padding_mode="reflect")

            def forward(self, X):
                return self.conv(X)

        torch.manual_seed(0)
        inputs = torch.randn(input_shape)
        model = DilatedConvModel()
        base_output_shape = model(inputs).shape
        model = get_peft_model(
            model,
            LoraConfig(target_modules=["conv"], r=2, init_lora_weights=False),
        )
        layer = model.base_model.model.conv

        assert layer.lora_A["default"].dilation == layer.base_layer.dilation
        assert layer.lora_A["default"].padding_mode == layer.base_layer.padding_mode

        output_unmerged = model(inputs)
        assert output_unmerged.shape == base_output_shape

        model.merge_adapter()
        output_merged = model(inputs)
        assert torch.allclose(output_unmerged, output_merged, atol=1e-6, rtol=1e-5)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_attributes_parametrized(self, test_name, model_id, config_cls, config_kwargs):
        self._test_model_attr(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_adapter_name(self, test_name, model_id, config_cls, config_kwargs):
        self._test_adapter_name(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_targeting_unknown_layer_type_raises(self, test_name, model_id, config_cls, config_kwargs):
        # See #3986
        if (model_id.lower() != "mlp") or ("target_modules" not in config_kwargs):
            pytest.skip("This test is only for PEFT methods targeting MLP.")

        class UnknownModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(10, 10))

        class MLPWithUnknownModules(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin0 = UnknownModule()
                self.lin1 = UnknownModule()

        config = config_cls(**config_kwargs)
        # Some methods check all target modules before they create the first layer, so they report that no target
        # module is compatible.
        msg = r"Target module .* not supported|No layers? types compatible with"
        with pytest.raises((TypeError, ValueError), match=msg):
            get_peft_model(MLPWithUnknownModules(), config)

    # Note: skipping _test_prepare_for_training: test does not work with custom models because it assumes that there is
    # always a method get_input_embeddings that returns a layer which does not need updates. Instead, a new test is
    # added below that checks that LoRA works as expected.

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_save_pretrained(self, test_name, model_id, config_cls, config_kwargs):
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_save_pretrained(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_load_adapter_no_warning(self, test_name, model_id, config_cls, config_kwargs, recwarn, tmp_path):
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_load_no_warning(model_id, config_cls, config_kwargs, recwarn, tmp_path)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_save_pretrained_failure(self, test_name, model_id, config_cls, config_kwargs, tmp_path):
        self._test_save_pretrained_failure(model_id, config_cls, config_kwargs, tmp_path)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_save_load_roundtrip_direct_injection(self, test_name, model_id, config_cls, config_kwargs):
        X = self.prepare_inputs_for_testing()
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        # Don't set base_model_name_or_path: model_id is not a Hub repo id here, so get_peft_model_state_dict would
        # send a lookup for it to the Hub on each call, which only results in 404/429 errors.
        config = config_cls(**config_kwargs)

        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        torch.manual_seed(0)
        try:
            model = inject_adapter_in_model(config, model)
        except ValueError as error:
            # Shared-state tuners must reject direct injection, so there is no round-trip to run for them. Match the
            # specific error to avoid masking unrelated failures.
            if "shared state" not in str(error) or "get_peft_model" not in str(error):
                raise
            return
        model.eval()
        with torch.inference_mode():
            output_before = model(**X)

        # See the note at the top of this file about `save_embedding_layers`.
        state_dict = get_peft_model_state_dict(model, save_embedding_layers=False)
        del model

        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        torch.manual_seed(54321)
        model = inject_adapter_in_model(config_cls(**config_kwargs), model)
        model.eval()
        load_result = set_peft_model_state_dict(model, state_dict)
        assert not load_result.unexpected_keys

        with torch.inference_mode():
            output_after = model(**X)
        assert torch.allclose(output_before, output_after)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_save_pretrained_pickle(self, test_name, model_id, config_cls, config_kwargs):
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_save_pretrained(model_id, config_cls, config_kwargs, safe_serialization=False)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_save_pretrained_adapter_name_substring(self, test_name, model_id, config_cls, config_kwargs):
        _skip_tests_with_multiple_adapters_with_target_parameters(config_cls, config_kwargs)
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_save_pretrained_adapter_name_substring(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_load_model_low_cpu_mem_usage(self, test_name, model_id, config_cls, config_kwargs):
        _skip_tests_with_multiple_adapters_with_target_parameters(config_cls, config_kwargs)
        self._test_load_model_low_cpu_mem_usage(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_from_pretrained_config_construction(self, test_name, model_id, config_cls, config_kwargs):
        self._test_from_pretrained_config_construction(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_load_multiple_adapters(self, test_name, model_id, config_cls, config_kwargs):
        _skip_tests_with_multiple_adapters_with_target_parameters(config_cls, config_kwargs)
        self._test_load_multiple_adapters(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_merge_layers(self, test_name, model_id, config_cls, config_kwargs):
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)

        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_merge_layers(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize(
        "test_name, model_id, config_cls, config_kwargs",
        MODULES_TO_SAVE_TEST_CASES,
    )
    def test_merge_layers_modules_to_save_selection(self, test_name, model_id, config_cls, config_kwargs):
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_merge_layers_multi(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize(
        "test_name, model_id, config_cls, config_kwargs", [case for case in TEST_CASES if case[1] == "Conv2d"]
    )
    @pytest.mark.parametrize(
        "conv_kwargs",
        [
            pytest.param({"padding": "same"}, id="same-odd"),
            pytest.param({"padding": "same", "kernel_size": 2, "padding_mode": "reflect"}, id="same-even-reflect"),
            pytest.param(
                {"padding": "same", "kernel_size": (2, 4), "dilation": (1, 2)},
                id="same-rectangular-dilated",
            ),
            pytest.param({"padding": "valid", "stride": (2, 1)}, id="valid-strided"),
            pytest.param({"padding": (2, 1), "stride": (1, 2), "dilation": (2, 1)}, id="numeric-strided"),
            pytest.param({"padding": "valid", "kernel_size": 1, "stride": 2}, id="valid-pointwise"),
        ],
    )
    @pytest.mark.parametrize("init_weights", [True, False])
    @torch.no_grad()
    def test_conv2d_padding(self, test_name, model_id, config_cls, config_kwargs, conv_kwargs, init_weights, request):
        # Exercise different Conv2d padding configurations, including "same" and "valid" strings, previously broken
        # for HRA (#4151). Check raw convolution outputs so pooling or the classifier cannot hide incorrect shapes
        # or boundary values.
        torch.manual_seed(0)
        base = ModelConv2D(**conv_kwargs).to(self.torch_device).eval()
        inputs = torch.randn(2, 5, 7, 8, device=self.torch_device)
        expected = base(inputs)
        expected_conv = base.conv2d(inputs)
        config_kwargs = config_kwargs.copy()
        config_kwargs.pop("init_lora_weights", None)
        if not init_weights:
            config_kwargs = set_init_weights_false(config_cls, config_kwargs)

        if config_cls is BOFTConfig and config_kwargs.get("boft_block_size"):
            # Match each flattened filter's size so varying kernels retain valid block divisibility.
            config_kwargs["boft_block_size"] = base.conv2d.weight[0].numel()
        if config_cls is OFTConfig:
            # One block fits every filter size and avoids trivial 1x1 blocks for pointwise kernels.
            config_kwargs["r"] = 1
            # Use exact Cayley so approximation error cannot affect the padding assertions.
            config_kwargs["use_cayley_neumann"] = False

        model = get_peft_model(base, config_cls(**config_kwargs)).eval()
        output = model(inputs)
        conv_output = model.get_base_model().conv2d(inputs)
        assert conv_output.shape == expected_conv.shape
        if init_weights:
            torch.testing.assert_close(output, expected, atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(conv_output, expected_conv, atol=1e-5, rtol=1e-4)
        else:
            assert not torch.equal(conv_output, expected_conv)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_merge_layers_after_adding_adapter(self, test_name, model_id, config_cls, config_kwargs):
        _skip_tests_with_multiple_adapters_with_target_parameters(config_cls, config_kwargs)

        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_merge_layers_after_adding_adapter(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_merge_layers_fp16(self, test_name, model_id, config_cls, config_kwargs):
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)

        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_merge_layers_fp16(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    @pytest.mark.parametrize(
        "conversion_kwargs",
        [{"dtype": torch.float64}, {"device": "meta"}],
        ids=["dtype", "device"],
    )
    def test_merge_layers_dtype_device_conversion(
        self, test_name, model_id, config_cls, config_kwargs, conversion_kwargs
    ):
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_merge_layers_dtype_device_conversion(model_id, config_cls, config_kwargs, conversion_kwargs)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_merge_layers_load_state_dict(self, test_name, model_id, config_cls, config_kwargs):
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_merge_layers_load_state_dict(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_merge_layers_is_idempotent(self, test_name, model_id, config_cls, config_kwargs):
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)

        # calling merge twice with the same arguments should not change the output
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_merge_layers_is_idempotent(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_merge_layers_is_deterministic_in_train_mode(self, test_name, model_id, config_cls, config_kwargs):
        # Regression test for https://github.com/huggingface/peft/issues/3586: merging the same model twice in
        # train mode must produce identical weights. The bug only matters for LoHa/LoKr (the only methods that
        # use rank_dropout), but the contract is general and we parametrize over all mergeable configs for
        # consistency with the other merge tests.
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)
        if config_kwargs.get("target_parameters") is not None:
            pytest.skip("Merging with target_parameters is not supported for all PEFT methods.")
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)

        # Explicitly set is_custom_model=True because the test would otherwise be skipped on MacOS CI (the model id is
        # not detected to be 'tiny' and big models are skipped on MacOS). There is a monkey-patch fixture,
        # allow_custom_models, which enables this. But the patch is only working inside of testing_common.py, so we need
        # to set it explicitly here.
        with hub_online_once(model_id, is_custom_model=True):
            base = self.transformers_class.from_pretrained(model_id)
            config = config_cls(base_model_name_or_path=model_id, **config_kwargs)
            # Best-effort enable dropout for the various PEFT methods to check for deterministic merging.
            # The dropout argument names are not uniform across PEFT methods (e.g. `lora_dropout`,
            # `rank_dropout`, `module_dropout`, `miss_dropout`), so we introspect every config attr ending
            # in `dropout` and set it to 0.5.
            for attr in dir(config):
                if attr.endswith("dropout"):
                    try:
                        setattr(config, attr, 0.5)
                    except (AttributeError, TypeError, ValueError):
                        pass
            model = get_peft_model(base, config).to(self.torch_device)
            model.train()  # the bug only manifests in train mode

            model_a = copy.deepcopy(model)
            model_b = copy.deepcopy(model)
            model_a.merge_adapter()
            model_b.merge_adapter()

            merged_a = {n: p.detach().clone() for n, p in model_a.base_model.named_parameters()}
            merged_b = {n: p.detach().clone() for n, p in model_b.base_model.named_parameters()}
            assert merged_a.keys() == merged_b.keys()
            for name in merged_a:
                if not merged_a[name].is_floating_point():
                    continue
                assert torch.equal(merged_a[name], merged_b[name]), (
                    f"Two merges in train mode diverged at {name} for {test_name} -- rank_dropout leaked into merge"
                )

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_dropout_is_applied_in_train_mode(self, test_name, model_id, config_cls, config_kwargs):
        # Test for https://github.com/huggingface/peft/issues/3830: the dropout arguments of a PEFT config must
        # change the output in train mode and must have no effect in eval mode. The dropout arguments are not named
        # uniformly (`lora_dropout`, `rank_dropout`, `module_dropout`, ...), so all fields of the config class ending in
        # "dropout" are set to 0.5, also in test cases that don't set them. At 0.5, the block-wise multiplicative dropout
        # of OFT and BOFT replaces at least one block of every layer that has more than one block.
        dropout_kwargs = [field.name for field in fields(config_cls) if field.name.endswith("dropout")]
        if not dropout_kwargs:
            pytest.skip(f"{config_cls.__name__} has no dropout argument.")
        # test cases in which the dropout cannot change the output
        if config_kwargs.get("target_parameters"):
            pytest.skip("Dropout is not supported with target_parameters.")
        if config_kwargs.get("target_modules") == ["emb"]:
            pytest.skip("Dropout is not applied to nn.Embedding layers.")
        if config_kwargs.get("target_modules") == ["mha"]:
            # TODO: LoRA ignores lora_dropout for nn.MultiheadAttention, which is a bug, see
            # https://github.com/huggingface/peft/issues/4293
            pytest.skip("Dropout is not applied to nn.MultiheadAttention layers.")
        if config_kwargs.get("block_share") or (test_name in ("Conv2d 1 BOFT", "Conv2d 2 BOFT")):
            pytest.skip("OFT and BOFT don't drop the only block of a layer.")
        if config_kwargs.get("para"):
            pytest.skip("DeFT applies the dropout to the injection term, which PaRa doesn't have.")
        if config_kwargs.get("init_weights") == "bat":
            pytest.skip("MiSS with init_weights='bat' is an identity transform at initialization.")
        if (config_cls is SupertuningConfig) and (config_kwargs.get("r") is None):
            pytest.skip("Supertuning ignores lora_dropout when r is None.")
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        config_kwargs = {**config_kwargs, **dict.fromkeys(dropout_kwargs, 0.5)}

        with hub_online_once(model_id, is_custom_model=True):
            base = self.transformers_class.from_pretrained(model_id)
            # disable the dropout of the base model (e.g. MLP.drop), so that only the PEFT dropout can be the source of
            # randomness
            for module in base.modules():
                if isinstance(module, nn.Dropout):
                    module.p = 0.0
            config = config_cls(base_model_name_or_path=model_id, **config_kwargs)
            model = get_peft_model(base, config).to(self.torch_device)
            inputs = self.prepare_inputs_for_testing()

            model.eval()
            with torch.no_grad():
                output_eval = model(**inputs)
                assert torch.allclose(output_eval, model(**inputs))

            # Compare with the eval output rather than between the train outputs: some dropouts have only two outcomes
            # (e.g. module_dropout on a layer with a single output channel), so a few train outputs can all be equal
            model.train()
            torch.manual_seed(0)
            with torch.no_grad():
                outputs = [model(**inputs) for _ in range(5)]
            assert any(not torch.allclose(output_eval, output) for output in outputs), (
                f"{', '.join(dropout_kwargs)} had no effect in train mode for {test_name}"
            )

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
    def test_oft_module_dropout_keeps_adapter_dtype(self, dtype):
        # The module_dropout of OFT replaces blocks of the rotation with identity blocks, which must have the dtype of
        # the rotation, otherwise the forward pass fails in train mode with adapter weights in float16 or bfloat16.
        dropout = MultiplicativeDropoutLayer(p=0.5).train()
        rotation_blocks = torch.rand(4, 3, 3, dtype=dtype, device=self.torch_device)
        assert dropout(rotation_blocks).dtype == dtype

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_safe_merge(self, test_name, model_id, config_cls, config_kwargs):
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)

        # calling merge twice with the same arguments should not change the output
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_safe_merge(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16], ids=["fp32", "bf16", "fp16"])
    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_get_additive_delta_corresponds_to_merged_weight(
        self, test_name, model_id, config_cls, config_kwargs, dtype
    ):
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)
        if (config_cls == LoraConfig) and config_kwargs.get("use_bdlora"):
            # BD-LoRA: get_delta_weight does not unpack the block-diagonal factors, so the delta does not correspond
            # to the merged weight
            pytest.skip("BD-LoRA delta weight computation does not handle block-diagonal factors")

        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_get_additive_delta_corresponds_to_merged_weight(model_id, config_cls, config_kwargs, dtype=dtype)

    @pytest.mark.parametrize("config_cls", ALL_PEFT_CONFIG_CLASSES)
    def test_get_additive_delta_uses_adapter_dtype(self, config_cls):
        # The additive delta should have the dtype of the adapter weights, not the dtype of the base weight. E.g. if
        # the base model is in bf16 but the adapter is in fp32 (the default when autocasting the adapter dtype is
        # enabled), the additive delta should be fp32. This is relevant e.g. for quantized base weights, whose dtype
        # is not a floating point type.
        # Use a representative test case for this config class.
        _, model_id, _, config_kwargs = next(row for row in TEST_CASES if row[2] is config_cls)
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)
        with hub_online_once(model_id):
            model = self.transformers_class.from_pretrained(model_id, dtype=torch.bfloat16)
            config = config_cls(base_model_name_or_path=model_id, **config_kwargs)
            model = get_peft_model(model, config)  # default autocast_adapter_dtype=True -> adapter in fp32
        if not model.supports_lora_conversion():
            pytest.skip(f"{config_cls.__name__} does not support LoRA conversion")
        for name, module in model.named_modules():
            if isinstance(module, BaseTunerLayer):
                delta = module.get_additive_delta()
                assert delta.dtype == torch.float32, f"{name}: expected fp32 additive delta, got {delta.dtype}"

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_safe_merge_broken_adapter_leaves_base_layer_unchanged(
        self, test_name, model_id, config_cls, config_kwargs
    ):
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)
        self._test_safe_merge_broken_adapter_leaves_base_layer_unchanged(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_merge_into_parametrized_base_layer_raises(self, test_name, model_id, config_cls, config_kwargs):
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)
        if model_id == "MHA" and config_kwargs["target_modules"] == ["mha"]:
            # here, a weight of the MHA layer gets parametrized, which LoRA on MultiheadAttention cannot handle, see
            # test_merge_lora_mha_with_parametrized_weight_raises
            pytest.skip("LoRA on MultiheadAttention cannot handle parametrized weights")
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_merge_into_parametrized_base_layer_raises(model_id, config_cls, config_kwargs)

    @pytest.mark.xfail(
        reason="LoRA on MultiheadAttention deletes and re-registers its weights, which fails if they are parametrized",
        raises=AttributeError,
        strict=True,
    )
    @pytest.mark.parametrize("weight_name", ["in_proj_weight", "out_proj.base_layer.weight"])
    def test_merge_lora_mha_with_parametrized_weight_raises(self, weight_name):
        # Merging should raise because the weight is parametrized, but LoRA on MultiheadAttention fails before that.
        model = get_peft_model(ModelMha(), LoraConfig(target_modules=["mha"], init_lora_weights=False))
        mha = model.base_model.model.mha.get_base_layer()
        module_name, _, tensor_name = weight_name.rpartition(".")
        torch.nn.utils.parametrizations.weight_norm(mha.get_submodule(module_name), name=tensor_name)

        with pytest.raises(ValueError, match="parametrized"):
            model.merge_adapter()

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_merge_with_other_parametrized_tensor_works(self, test_name, model_id, config_cls, config_kwargs):
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_merge_with_other_parametrized_tensor_works(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_get_merge_targets_returns_merged_tensors(self, test_name, model_id, config_cls, config_kwargs):
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_get_merge_targets_returns_merged_tensors(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("config_kwargs", [{"config_C": "none", "config_D_E": "none"}, {"config_A_B": "none"}])
    def test_glora_get_merge_targets_follow_paths(self, config_kwargs):
        # GLoRA only changes the weight or the bias if the corresponding paths are used
        config_kwargs = {"target_modules": ["lin0"], **config_kwargs}
        self._test_get_merge_targets_returns_merged_tensors("MLP", GloraConfig, config_kwargs)

    @pytest.mark.parametrize(
        "config_cls, config_kwargs, expected",
        [
            (LoraConfig, {"lora_bias": True}, ["weight"]),
            (IA3Config, {"feedforward_modules": []}, ["weight"]),
            (RoadConfig, {"group_size": 2}, ["weight"]),
            (AdamssConfig, {"r": 8}, ["weight"]),
            (GloraConfig, {}, ["weight"]),
            (BeftConfig, {}, []),
        ],
        ids=["LoRA", "IA3", "RoAd", "AdaMSS", "GLoRA", "BEFT"],
    )
    def test_get_merge_targets_without_bias(self, config_cls, config_kwargs, expected):
        # get_merge_targets must not return the bias if the base layer has none
        model = get_peft_model(MLP(bias=False), config_cls(target_modules=["lin0"], **config_kwargs))
        layer = model.base_model.model.lin0
        assert layer.get_merge_targets(layer.active_adapters) == expected

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_safe_merge_non_finite_bias_leaves_base_layer_unchanged(
        self, test_name, model_id, config_cls, config_kwargs
    ):
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)
        # a non-identity adapter, so that a bias merged without validation is visible as a changed bias
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        self._test_safe_merge_non_finite_bias_leaves_base_layer_unchanged(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("target_module,token_indices", [("emb", [0, 1, 3]), ("lin0", [0, 1])])
    def test_trainable_tokens_random_init_unmerge_restores_base_weights(self, target_module, token_indices):
        # A merge/unmerge cycle must preserve the base weights even when the adapter starts with random weights; see #3650.
        torch.manual_seed(0)
        model = ModelEmbConv1D()
        X = torch.arange(90).view(9, 10)
        output_base = model(X).detach().clone()
        config = TrainableTokensConfig(target_modules=[target_module], token_indices=token_indices, init_weights=False)
        model = get_peft_model(model, config)

        with model.disable_adapter():
            output_disabled_before = model(X)
        model.merge_adapter()
        model.unmerge_adapter()
        with model.disable_adapter():
            output_disabled_after = model(X)

        assert torch.allclose(output_disabled_before, output_base)
        assert torch.allclose(output_disabled_after, output_base)

    @pytest.mark.parametrize("conv_cls", [nn.Conv2d, nn.Conv3d])
    @pytest.mark.parametrize("safe_merge", [False, True])
    def test_ia3_grouped_conv_feedforward_merge(self, conv_cls, safe_merge):
        # Regression test for #3511: feedforward IA3 scales all input channels, while grouped
        # convolution weights store only the input channels belonging to each group.
        class GroupedConvModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = conv_cls(4, 6, kernel_size=3, groups=2)

            def forward(self, x):
                return self.conv(x)

        torch.manual_seed(0)
        input_shape = (2, 4, 5, 5) if conv_cls is nn.Conv2d else (2, 4, 5, 5, 5)
        inputs = torch.randn(input_shape)
        config = IA3Config(target_modules=["conv"], feedforward_modules=["conv"], init_ia3_weights=False)
        model = get_peft_model(GroupedConvModel(), config).eval()
        original_weight = model.base_model.model.conv.base_layer.weight.data.clone()

        with torch.inference_mode():
            output_unmerged = model(inputs)
            model.merge_adapter(safe_merge=safe_merge)
            output_merged = model(inputs)
            model.unmerge_adapter()
            output_unmerged_again = model(inputs)

        assert torch.allclose(output_unmerged, output_merged, atol=1e-6, rtol=1e-6)
        assert torch.allclose(output_unmerged, output_unmerged_again, atol=1e-6, rtol=1e-6)
        assert torch.allclose(model.base_model.model.conv.base_layer.weight.data, original_weight)

    @pytest.mark.parametrize("module_type", ["linear", "conv2d"])
    def test_ia3_safe_merge_does_not_mutate_base_layer_on_non_finite_bias(self, module_type):
        torch.manual_seed(0)
        if module_type == "linear":
            model = MLP()
            target_name = "lin0"
        elif module_type == "conv2d":
            model = ModelConv2D()
            target_name = "conv2d"
        else:
            raise ValueError(f"Wrong module_type passed, expected 'linear' or 'conv2d', got {module_type}")

        config = IA3Config(target_modules=[target_name], feedforward_modules=[])
        model = get_peft_model(model, config)
        layer = getattr(model.base_model.model, target_name)
        base_layer = layer.get_base_layer()

        base_layer.weight.data.fill_(1)
        base_layer.bias.data.fill_(torch.finfo(base_layer.bias.dtype).max)
        layer.ia3_l["default"].data.fill_(2)
        original_weight = base_layer.weight.data.clone()
        original_bias = base_layer.bias.data.clone()

        with pytest.raises(ValueError, match="NaNs detected in the merged bias"):
            layer.merge(safe_merge=True)

        assert torch.equal(base_layer.weight.data, original_weight)
        assert torch.equal(base_layer.bias.data, original_bias)
        assert layer.merged_adapters == []

    def test_glora_safe_merge_does_not_corrupt_base_layer_on_non_finite_adapter(self):
        # Regression test: GLoRA's merge() used to accumulate the merged weights directly onto
        # base_layer.weight.data/bias.data *before* the safe_merge isfinite check, so a broken
        # (non-finite) adapter would permanently corrupt the base layer even though safe_merge
        # raises -- defeating the whole point of safe_merge ("check for NaNs before merging").
        torch.manual_seed(0)
        model = MLP()
        orig_weight = model.lin0.weight.data.clone()
        orig_bias = model.lin0.bias.data.clone()

        config = GloraConfig(target_modules=["lin0"])
        model = get_peft_model(model, config)

        # Deliberately break the adapter (e.g. a corrupted checkpoint or an fp16 overflow) so that
        # the merged weights would contain non-finite values.
        glora_b = model.base_model.model.lin0.glora_B["default"]
        next(glora_b.parameters()).data.fill_(float("inf"))

        with pytest.raises(ValueError, match="NaNs detected in the merged weights"):
            model.base_model.model.lin0.merge(safe_merge=True)

        # The base layer must be untouched after the failed safe_merge.
        assert torch.equal(model.base_model.model.lin0.base_layer.weight.data, orig_weight)
        assert torch.equal(model.base_model.model.lin0.base_layer.bias.data, orig_bias)
        assert model.base_model.model.lin0.merged_adapters == []

    @pytest.mark.parametrize("module_type", ["linear", "conv2d"])
    def test_lora_safe_merge_does_not_mutate_base_layer_on_non_finite_bias(self, module_type):
        torch.manual_seed(0)
        if module_type == "linear":
            model = MLP()
            config = LoraConfig(target_modules=["lin0"], r=1, lora_alpha=1, lora_bias=True)
            target_name = "lin0"
        elif module_type == "conv2d":
            model = ModelConv2D()
            config = LoraConfig(target_modules=["conv2d"], r=1, lora_alpha=1, lora_bias=True)
            target_name = "conv2d"
        else:
            raise ValueError(f"Wrong module_type passed, expected 'linear' or 'conv2d', got {module_type}")

        model = get_peft_model(model, config)
        layer = getattr(model.base_model.model, target_name)
        original_weight = layer.base_layer.weight.data.clone()
        original_bias = layer.base_layer.bias.data.clone()

        layer.lora_A["default"].weight.data.fill_(1)
        layer.lora_B["default"].weight.data.fill_(1)
        layer.lora_B["default"].bias.data.fill_(float("inf"))

        with pytest.raises(ValueError, match="NaNs detected in the merged weights"):
            layer.merge(safe_merge=True)

        assert torch.equal(layer.base_layer.weight.data, original_weight)
        assert torch.equal(layer.base_layer.bias.data, original_bias)
        assert layer.merged_adapters == []

    @pytest.mark.parametrize("safe_merge", [False, True])
    @pytest.mark.parametrize("module_type", ["linear", "conv2d"])
    def test_merge_with_lora_bias_when_base_layer_has_no_bias_warns_and_raises(self, safe_merge, module_type):
        # It is not possible to merge the lora_B bias if the base layer doesn't have a bias itself.
        if module_type == "linear":
            model = MLP(bias=False)
            config = LoraConfig(target_modules=["lin0", "lin1"], lora_bias=True)
            target_name = "lin0"
            warn_msg = re.escape("`lora_bias=True` was passed but the targeted layer of type Linear has no bias")
        elif module_type == "conv2d":
            model = ModelConv2D(bias=False)
            config = LoraConfig(target_modules=["conv2d"], lora_bias=True)
            target_name = "conv2d"
            warn_msg = re.escape("`lora_bias=True` was passed but the targeted layer of type Conv2d has no bias")
        else:
            raise ValueError(f"Wrong module_type passed, expected 'linear' or 'conv2d', got {module_type}")

        with pytest.warns(PeftWarning, match=warn_msg):
            model = get_peft_model(model, config)

        layer = getattr(model.base_model.model, target_name)
        layer.lora_A["default"].weight.data.fill_(1)
        layer.lora_B["default"].weight.data.fill_(1)
        original_weight = layer.base_layer.weight.data.clone()

        err_msg = "Impossible to merge LoRA with `lora_bias=True` because the base layer has no bias"
        with pytest.raises(RuntimeError, match=err_msg):
            model.merge_adapter(safe_merge=safe_merge)

        if safe_merge:
            assert torch.equal(layer.base_layer.weight.data, original_weight)
            assert layer.merged_adapters == []

    # Note: Skipping _test_generate, _test_generate_pos_args, _test_generate_half_prec, as the custom models don't have
    # a generate method

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_training_custom_models(self, test_name, model_id, config_cls, config_kwargs):
        self._test_training(model_id, config_cls, config_kwargs)

    # Note: skipping _test_training_layer_indexing because layer indexing only works when layer names conform to a
    # specific pattern, which is not guaranteed here. Therefore, this test is not performed.

    # Note: skipping _test_training_gradient_checkpointing because the model explicitly needs to support it, which is
    # not the case for custom models

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_inference_safetensors(self, test_name, model_id, config_cls, config_kwargs):
        self._test_inference_safetensors(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_peft_model_device_map(self, test_name, model_id, config_cls, config_kwargs):
        self._test_peft_model_device_map(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_in_features_out_features_exposed(self, test_name, model_id, config_cls, config_kwargs):
        # the PEFT layer should expose the .in_features and .out_features attributes
        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )
        model = get_peft_model(model, config)
        for module in model.modules():
            if isinstance(module, BaseTunerLayer):
                assert hasattr(module, "in_features")
                assert hasattr(module, "out_features")

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_forward_output_finite(self, test_name, model_id, config_cls, config_kwargs):
        X = self.prepare_inputs_for_testing()
        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )
        model = get_peft_model(model, config)
        model.eval()
        with torch.no_grad():
            output = model(**X)
        assert torch.isfinite(output).all()

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_forward_input_with_more_dims(self, test_name, model_id, config_cls, config_kwargs):
        # Like nn.Linear, the adapted layers should accept inputs of shape (*, in_features), e.g. the channels-last
        # (batch, height, width, channels) inputs of ConvNeXt, see https://github.com/huggingface/peft/issues/3968.
        # These models process each row of the input independently, so adding leading dimensions to the input must
        # not change the output.
        if model_id not in ("MLP", "MLP2", "MLP_LayerNorm", "MlpUsingParameters"):
            pytest.skip("Only the MLP models process each row of the input independently")

        X = self.prepare_inputs_for_testing()["X"]
        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )
        model = get_peft_model(model, config)
        model.eval()
        with torch.no_grad():
            expected = model(X=X)
            for shape in [(9, 1, 10), (3, 3, 1, 10), (3, 1, 3, 1, 10)]:
                output = model(X=X.view(shape))
                assert torch.allclose(output.view(expected.shape), expected)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_forward_float16(self, test_name, model_id, config_cls, config_kwargs):
        # The user manually sets the dtype of the base model to fp16 precision. This should not cause an error for the
        # different PEFT methods.
        try:
            torch.zeros(1, dtype=torch.float16)
        except Exception:
            # skip this test if float16 is not supported on this machine
            pytest.skip(reason="Test requires float16 support")

        # skip on MacOS
        if platform.system() == "Darwin":
            pytest.skip(reason="MacOS does not support multiple ops in float16")

        X = self.prepare_inputs_for_testing()
        model = self.transformers_class.from_pretrained(model_id, dtype=torch.float16).to(self.torch_device)
        model.dtype = torch.float16
        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )
        model = get_peft_model(model, config)
        model.eval()

        # check that none of this raises an error
        model(**X)

        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)

        model.merge_adapter(safe_merge=False)
        model(**X)
        model.unmerge_adapter()
        model(**X)
        model.merge_adapter(safe_merge=True)
        model(**X)
        model.unmerge_adapter()
        model(**X)
        model = model.merge_and_unload()
        model(**X)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_forward_bfloat16(self, test_name, model_id, config_cls, config_kwargs):
        # The user manually sets the dtype of the base model to bf16 precision. This should not cause an error for the
        # different PEFT methods.
        try:
            torch.zeros(1, dtype=torch.bfloat16)
        except Exception:
            # skip this test if float16 is not supported on this machine
            pytest.skip(reason="Test requires bfloat16 support")

        # skip on MacOS
        if platform.system() == "Darwin":
            pytest.skip(reason="MacOS does not support multiple ops in bfloat16")

        X = self.prepare_inputs_for_testing()
        model = self.transformers_class.from_pretrained(model_id, dtype=torch.bfloat16).to(self.torch_device)
        model.dtype = torch.bfloat16
        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )
        model = get_peft_model(model, config)
        model.eval()

        # check that none of this raises an error
        model(**X)

        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)

        model.merge_adapter(safe_merge=False)
        model(**X)
        model.unmerge_adapter()
        model(**X)
        model.merge_adapter(safe_merge=True)
        model(**X)
        model.unmerge_adapter()
        model(**X)
        model = model.merge_and_unload()
        model(**X)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_forward_float16_no_autocast(self, test_name, model_id, config_cls, config_kwargs):
        # Same as above but don't autocast adapter weights to float32 automatically
        try:
            torch.zeros(1, dtype=torch.float16)
        except Exception:
            # skip this test if float16 is not supported on this machine
            pytest.skip(reason="Test requires float16 support")

        # skip on MacOS
        if platform.system() == "Darwin":
            pytest.skip(reason="MacOS does not support multiple ops in float16")

        X = self.prepare_inputs_for_testing()
        model = self.transformers_class.from_pretrained(model_id, dtype=torch.float16).to(self.torch_device)
        model.dtype = torch.float16
        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )
        model = get_peft_model(model, config, autocast_adapter_dtype=False)
        model.eval()

        # check that none of this raises an error
        model(**X)

        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)

        model.merge_adapter(safe_merge=False)
        model(**X)
        model.unmerge_adapter()
        model(**X)
        model.merge_adapter(safe_merge=True)
        model(**X)
        model.unmerge_adapter()
        model(**X)
        model = model.merge_and_unload()
        model(**X)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_forward_bfloat16_no_autocast(self, test_name, model_id, config_cls, config_kwargs):
        # Same as above but don't autocast adapter weights to float32 automatically
        try:
            torch.zeros(1, dtype=torch.bfloat16)
        except Exception:
            # skip this test if float16 is not supported on this machine
            pytest.skip(reason="Test requires bfloat16 support")

        # skip on MacOS
        if platform.system() == "Darwin":
            pytest.skip(reason="MacOS does not support multiple ops in bfloat16")

        X = self.prepare_inputs_for_testing()
        model = self.transformers_class.from_pretrained(model_id, dtype=torch.bfloat16).to(self.torch_device)
        model.dtype = torch.bfloat16
        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )
        model = get_peft_model(model, config, autocast_adapter_dtype=False)
        model.eval()

        # check that none of this raises an error
        model(**X)

        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)

        model.merge_adapter(safe_merge=False)
        model(**X)
        model.unmerge_adapter()
        model(**X)
        model.merge_adapter(safe_merge=True)
        model(**X)
        model.unmerge_adapter()
        model(**X)
        model = model.merge_and_unload()
        model(**X)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("autocast_adapter_dtype", [True, False])
    def test_adapter_dtype_autocast(
        self,
        test_name,
        model_id,
        config_cls,
        config_kwargs,
        dtype,
        autocast_adapter_dtype,
        tmp_path,
    ):
        """checks that the dtype of the PEFT adapter corresponds to the expected dtype.

        Checks:
        - get_peft_model
        - add_adapter
        - PeftModel.from_pretrained
        - load_adapter
        - with and without autocasting adapter dtype
        - with and without low_cpu_mem_usage (which only makes sense for loading adapters)
        """
        if autocast_adapter_dtype and (config_cls == LNTuningConfig):
            # LN Tuning basically copies the base weight and makes it trainable, hence it makes sense to keep the dtype
            # of the base model weight.
            pytest.skip("LNTuning is exempted from casting the adapter weights to float32")

        if autocast_adapter_dtype:
            expected_dtype = torch.float32
        else:
            expected_dtype = dtype

        # AdaLoRA enforces a single trainable adapter, so the multi-adapter portion of this test
        # is not applicable. target_parameters likewise disallows multiple adapters on the same
        # parameter.
        supports_multi_adapter = (
            config_kwargs.get("target_parameters", None) is None and config_cls is not AdaLoraConfig
        )

        model = self.transformers_class.from_pretrained(model_id, dtype=dtype).to(self.torch_device)
        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )
        model = get_peft_model(model, config, autocast_adapter_dtype=autocast_adapter_dtype)
        if supports_multi_adapter:
            model.add_adapter("other", config, autocast_adapter_dtype=autocast_adapter_dtype)
        peft_params = [p for n, p in model.named_parameters() if model.prefix in n]
        assert all(p.dtype == expected_dtype for p in peft_params)

        model.save_pretrained(tmp_path, save_embedding_layers=False)
        del model

        # note: don't parametrize over low_cpu_mem_usage because the common part above is relatively slow, so running it
        # twice would impact CI runtime
        for low_cpu_mem_usage in (False, True):
            model = self.transformers_class.from_pretrained(model_id, dtype=dtype).to(self.torch_device)
            model = PeftModel.from_pretrained(
                model, tmp_path, autocast_adapter_dtype=autocast_adapter_dtype, low_cpu_mem_usage=low_cpu_mem_usage
            )
            if supports_multi_adapter:
                model.load_adapter(
                    tmp_path / "other",
                    adapter_name="other",
                    autocast_adapter_dtype=autocast_adapter_dtype,
                    low_cpu_mem_usage=low_cpu_mem_usage,
                )
            peft_params = [p for n, p in model.named_parameters() if model.prefix in n]
            assert all(p.dtype == expected_dtype for p in peft_params), f"{low_cpu_mem_usage=}"
            del model

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_only_params_are_updated(self, test_name, model_id, config_cls, config_kwargs):
        # An explicit test that when using an adapter on a custom model, only the adapter parameters are updated during
        # training
        if issubclass(config_cls, AdamssConfig):
            # AdaMSS initializes B=0 which blocks gradient flow to A parameters.
            config_kwargs = set_init_weights_false(config_cls, config_kwargs)
            # Use random float inputs to avoid ReLU dead zones that block gradient to specific subspaces.
            X = {"X": torch.randn(9, 10, device=self.torch_device)}
        elif issubclass(config_cls, UniLoraConfig):
            config_kwargs = set_init_weights_false(config_cls, config_kwargs)
            X = self.prepare_inputs_for_testing()
        else:
            X = self.prepare_inputs_for_testing()

        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )
        model = get_peft_model(model, config)
        model_before = copy.deepcopy(model)

        is_monteclora = config_kwargs.get("monteclora_config", None) is not None

        model.train()
        lr = 0.5
        if (
            (config_kwargs.get("use_dora") and model_id == "EmbConv1D")
            or issubclass(config_cls, VBLoRAConfig)
            or issubclass(config_cls, HiraConfig)
            or issubclass(config_cls, LilyConfig)
            or issubclass(config_cls, AdamssConfig)
        ):
            # this high learning rate was found through testing to be necessary to avoid flakiness
            lr = 100
        elif "mha" in model_id.lower():
            # we get exploding gradients with MHA when learning rate is too high
            lr = 1e-3
        elif issubclass(config_cls, GloraConfig):
            # GLoRA keeps some factors at zero at init; a higher LR helps all adapter tensors move within a few steps.
            lr = 50.0
        elif is_monteclora:
            lr = 1e-3
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)

        # train at least 3 steps for all parameters to be updated (probably this is required because of symmetry
        # breaking of some LoRA layers that are initialized with constants)
        n_train_steps = 10 if issubclass(config_cls, GloraConfig) else 3
        for _ in range(n_train_steps):
            optimizer.zero_grad()
            y_pred = model(**X)
            loss = y_pred.sum()
            if is_monteclora:
                loss = loss + model._get_monteclora_loss()
            loss.backward()
            optimizer.step()

        tol = 1e-4
        params_before = dict(model_before.named_parameters())
        params_after = dict(model.named_parameters())
        assert params_before.keys() == params_after.keys()

        for name, param_before in params_before.items():
            param_after = params_after[name]
            if "monteclora" in name.lower():
                # MonteCLoRA's variational parameters are stochastic by construction (they get optimized
                # via Monte Carlo sampling), so we don't include them in the strict allclose check below.
                continue
            if (model.prefix in name) or ("modules_to_save" in name) or ("token_adapter.trainable_tokens" in name):
                # target_modules, modules_to_save and modules of `NewTokensWrapper` _are_ updated, except for adapter
                # parameters that the variant intentionally freezes (e.g. MiCA freezes lora_B).
                if not param_after.requires_grad:
                    assert torch.equal(param_before, param_after)
                else:
                    assert not torch.allclose(param_before, param_after, atol=tol, rtol=tol)
            else:
                assert torch.allclose(param_before, param_after, atol=tol, rtol=tol)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_save_load_roundtrip(self, test_name, model_id, config_cls, config_kwargs, tmp_path):
        # An explicit test that when loading a trained model, the outputs from the forward pass remain the same
        X = self.prepare_inputs_for_testing()
        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        with torch.inference_mode():
            output_base = model(**X)

        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )
        torch.manual_seed(0)
        model = get_peft_model(model, config)
        model.eval()
        with torch.inference_mode():
            output_before = model(**X)

        # COFT constrains the rotation to stay close to the identity, so its effect on the output is small and the
        # sanity check below needs tighter tolerances to detect it reliably across platforms
        if (config_cls == OFTConfig) and config_kwargs.get("coft", False):
            atol, rtol = 1e-6, 1e-6
        else:
            atol, rtol = 1e-5, 1e-5

        # sanity check
        assert not torch.allclose(output_base, output_before, atol=atol, rtol=rtol)

        model.save_pretrained(tmp_path, save_embedding_layers=False)
        del model

        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        torch.manual_seed(54321)  # ensure that the seed is different from what was used when get_peft_model was called
        model = PeftModel.from_pretrained(model, tmp_path)
        with torch.inference_mode():
            output_after = model(**X)

        assert torch.allclose(output_before, output_after, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_parameters_after_loading_model(self, test_name, model_id, config_cls, config_kwargs):
        # An explicit test that when loading a trained model, the parameters are loaded correctly
        # see issue #808
        if issubclass(config_cls, UniLoraConfig):
            config_kwargs = set_init_weights_false(config_cls, config_kwargs)

        X = self.prepare_inputs_for_testing()
        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )
        is_monteclora = config_kwargs.get("monteclora_config", None) is not None
        model = get_peft_model(model, config)
        model.train()

        lr = 0.5
        if config_kwargs.get("use_dora") or (config_cls == HiraConfig):
            lr = 0.1  # otherwise we get nan
        elif "mha" in model_id.lower():
            lr = 1e-3  # we get exploding gradients with MHA when learning rate is too high
        elif issubclass(config_cls, (VBLoRAConfig, RandLoraConfig, UniLoraConfig, OSFConfig)):
            lr = 0.01  # otherwise we get nan
        elif issubclass(config_cls, AdaLoraConfig):
            lr = 1e-4  # AdaLoRA + init_lora_weights=False can blow up with multi-target SGD
        elif issubclass(
            config_cls, PveraConfig
        ):  # needs a very small lr to not get nan in pvera_lambda_b due to high input values in this test (up to 90)
            lr = 1e-6
        elif is_monteclora:
            lr = 1e-3
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)

        # train at least 3 steps for all parameters to be updated (probably this is required because of symmetry
        # breaking of some LoRA layers that are initialized with constants)
        for _ in range(3):
            optimizer.zero_grad()
            y_pred = model(**X)
            loss = y_pred.sum()
            if is_monteclora:
                loss = loss + model._get_monteclora_loss()
            loss.backward()
            optimizer.step()

        tol = 1e-4
        params_before = get_state_dict(model)
        # note: no need to sanity check if parameters were updated at all, this
        # is already covered in the previous test

        with tempfile.TemporaryDirectory() as tmp_dirname:
            model.save_pretrained(tmp_dirname, save_embedding_layers=False)
            model_from_pretrained = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
            model_from_pretrained = PeftModel.from_pretrained(model_from_pretrained, tmp_dirname)
            params_after = get_state_dict(model_from_pretrained)

            assert params_before.keys() == params_after.keys()
            for name, param_before in params_before.items():
                param_after = params_after[name]
                assert torch.allclose(param_before, param_after, atol=tol, rtol=tol)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_disable_adapters(self, test_name, model_id, config_cls, config_kwargs):
        # Test that it's possible to disable the adapter, in which case the model output should be identical to that of
        # the base model.
        if config_kwargs.get("kasa_config", None) is not None:
            pytest.skip(
                "KaSA destructively truncates the base weight at adapter init, so the output with disabled adapters "
                "intentionally differs from the base model"
            )
        X = self.prepare_inputs_for_testing()
        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device).eval()
        outputs_base = model(**X)

        if issubclass(config_cls, (TrainableTokensConfig,)):
            config_kwargs = config_kwargs.copy()
            # override the default value and make PEFT operation a no-op
            config_kwargs["init_weights"] = True
        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )
        model = get_peft_model(model, config)
        if issubclass(config_cls, VBLoRAConfig):
            # Manually set the `vblora_vector_bank` to zero so that VB-LoRA functions as an identity operation.
            torch.nn.init.zeros_(model.vblora_vector_bank["default"])
        if issubclass(config_cls, AdaLoraConfig):
            # AdaLoRA test entries use init_lora_weights=False (needed for gradient flow tests),
            # so reset_lora_parameters did not zero `lora_E`. Zero it here so the SVD product
            # is an identity at init.
            for module in model.modules():
                if hasattr(module, "lora_E") and "default" in module.lora_E:
                    torch.nn.init.zeros_(module.lora_E["default"])
        if issubclass(config_cls, UniLoraConfig):
            # UniLora cannot use zero initialization by default because the adapter update is quadratic in theta_d.
            # Zero it only for this identity check, then restore a trainable initialization before optimization.
            _zero_unilora_theta_d(model)
        model.eval()
        outputs_before = model(**X)
        # OSF uses SVD reconstruction which introduces small numerical differences
        if issubclass(config_cls, OSFConfig):
            assert torch.allclose(outputs_base, outputs_before, rtol=1e-4, atol=1e-4)
        elif isinstance(config, DeftConfig) and config.para:
            # PaRa (DEFT with para=True) is a removal-only method and is intentionally not identity-at-init, so a
            # fresh adapter already changes the output; skip this precondition (the disable/enable checks below apply).
            pass
        else:
            assert torch.allclose(outputs_base, outputs_before)

        if issubclass(config_cls, VBLoRAConfig):
            # initialize `vblora_vector_bank` so it can be trained
            model._init_vblora_vector_bank(config, "default")
        if issubclass(config_cls, AdaLoraConfig):
            # Re-randomize `lora_E` so the adapter can be trained.
            for module in model.modules():
                if hasattr(module, "lora_E") and "default" in module.lora_E:
                    torch.nn.init.normal_(module.lora_E["default"])
        if issubclass(config_cls, UniLoraConfig):
            _reset_unilora_theta_d(model, config)
        if issubclass(config_cls, TinyLoraConfig):
            # Re-initialize tinylora_v so it can be trained
            model.base_model._init_tinylora_v(config, "default")
        model.train()
        # EmbConv1D is slow to learn for some reason
        lr = 0.01 if model_id != "EmbConv1D" else 1.0
        if isinstance(config, TrainableTokensConfig):
            # TrainableTokens is only changing a small subset, so we need a higher lr to see the difference
            lr = 2.0
        if isinstance(config, PveraConfig):
            lr = 1e-4  # needs smaller lr to not get nan
        if isinstance(config, AdaLoraConfig):
            lr = 1e-4  # AdaLoRA can blow up with multi-target SGD; use a smaller lr to avoid nan
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)

        # train at least 3 steps for all parameters to be updated (probably this is required because of symmetry
        # breaking of some LoRA layers that are initialized with constants)
        for _ in range(3):
            optimizer.zero_grad()
            y_pred = model(**X)
            y = torch.arange(len(y_pred)).to(self.torch_device) % 2
            loss = nn.functional.nll_loss(y_pred, y)
            loss.backward()
            optimizer.step()

        model.eval()
        outputs_after = model(**X)

        with model.disable_adapter():
            outputs_disabled = model(**X)

        # check that after leaving the disable_adapter context, everything is enabled again
        outputs_enabled_after_disable = model(**X)

        if self.torch_device == "cpu":
            # LayerNorm is running float32 on cpu, so difference in outputs are smaller
            rtol, atol = 1e-8, 1e-8
        else:
            rtol, atol = 1e-5, 1e-8
        assert not torch.allclose(outputs_before, outputs_after, rtol=rtol, atol=atol)
        # OSF uses SVD reconstruction which introduces small numerical differences
        if issubclass(config_cls, OSFConfig):
            assert torch.allclose(outputs_before, outputs_disabled, rtol=1e-4, atol=1e-4)
        elif isinstance(config, DeftConfig) and config.para:
            # PaRa is not identity-at-init, so disabling returns the base output (not `outputs_before`)
            assert torch.allclose(outputs_base, outputs_disabled)
        else:
            assert torch.allclose(outputs_before, outputs_disabled)
        assert torch.allclose(outputs_after, outputs_enabled_after_disable)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_disable_adapters_with_merging(self, test_name, model_id, config_cls, config_kwargs):
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)

        # same as test_disable_adapters, but with merging
        X = self.prepare_inputs_for_testing()
        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)

        if isinstance(model, ModelEmbConv1D) and (self.torch_device != "cpu"):
            # Make sure that we have a good signal-to-noise ratio
            # since apparently CUDA ReLU clips the gradient at a
            # certain point. On CPU, avoid this.
            model.conv1d.weight.data += 10

        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )
        if issubclass(config_cls, TrainableTokensConfig):
            config.init_weights = True
        model = get_peft_model(model, config)
        if issubclass(config_cls, VBLoRAConfig):
            # Manually set the `vblora_vector_bank` to zero so that VB-LoRA functions as an identity operation.
            torch.nn.init.zeros_(model.vblora_vector_bank["default"])
        if issubclass(config_cls, AdaLoraConfig):
            # See note in test_disable_adapters: zero `lora_E` to make AdaLoRA an identity at init.
            for module in model.modules():
                if hasattr(module, "lora_E") and "default" in module.lora_E:
                    torch.nn.init.zeros_(module.lora_E["default"])
        if issubclass(config_cls, UniLoraConfig):
            _zero_unilora_theta_d(model)
        model.eval()
        outputs_before = model(**X)

        if issubclass(config_cls, VBLoRAConfig):
            # initialize `vblora_vector_bank` so it can be trained
            model._init_vblora_vector_bank(config, "default")
        if issubclass(config_cls, AdaLoraConfig):
            # Re-randomize `lora_E` so the adapter can be trained.
            for module in model.modules():
                if hasattr(module, "lora_E") and "default" in module.lora_E:
                    torch.nn.init.normal_(module.lora_E["default"])
        if issubclass(config_cls, UniLoraConfig):
            _reset_unilora_theta_d(model, config)
        if issubclass(config_cls, TinyLoraConfig):
            # Re-initialize tinylora_v so it can be trained
            model.base_model._init_tinylora_v(config, "default")
        model.train()
        if isinstance(config_cls, LNTuningConfig):
            # LayerNorm tuning is slow to learn
            lr = 1.0
            optimizer = torch.optim.SGD(model.parameters(), lr=lr)
        else:
            # Adam optimizer since SGD isn't great for small models with IA3 + Conv1D
            lr = 0.01
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        # train at least 3 steps for all parameters to be updated (probably this is required because of symmetry
        # breaking of some LoRA layers that are initialized with constants)
        for _ in range(3):
            optimizer.zero_grad()
            y_pred = model(**X)
            y = torch.arange(len(y_pred)).to(self.torch_device) % 2
            loss = nn.functional.nll_loss(y_pred, y)
            loss.backward()
            optimizer.step()

        model.eval()
        outputs_unmerged = model(**X)
        model.merge_adapter()
        outputs_after = model(**X)

        with model.disable_adapter():
            outputs_disabled = model(**X)

        # check that after leaving the disable_adapter context, everything is enabled again
        outputs_enabled_after_disable = model(**X)

        atol, rtol = 1e-5, 1e-5  # tolerances higher than defaults since merging introduces some numerical instability

        conv_ids = ["Conv2d", "Conv3d", "Conv2d2"]
        if issubclass(config_cls, (IA3Config, LoraConfig)) and model_id in conv_ids:  # more instability with Conv
            atol, rtol = 1e-3, 1e-3

        if issubclass(config_cls, (LoHaConfig, LoKrConfig)) and model_id in (
            "Conv1dGroups",
            "Conv2dGroups",
            "Conv2dGroups2",
        ):
            # Grouped LoHa/LoKr merges need a wider tolerance than a LoRA `B @ A` merge.
            atol, rtol = 1e-3, 1e-3

        if issubclass(config_cls, OFTConfig):
            atol, rtol = 1e-4, 1e-4

        if config_kwargs.get("use_dora") and model_id == "EmbConv1D":
            atol, rtol = 1e-4, 1e-4

        # check that there is a difference in results after training
        assert not torch.allclose(outputs_before, outputs_after, atol=atol, rtol=rtol)

        if self.torch_device in ["mlu"] and model_id in conv_ids:
            atol, rtol = 1e-3, 1e-2  # MLU

        # unmerged or merged should make no difference
        assert torch.allclose(outputs_after, outputs_unmerged, atol=atol, rtol=rtol)

        # check that disabling adapters gives the same results as before training
        # (skipped for PaRa: DEFT with para=True is not identity-at-init, so `outputs_before` already differs from the
        # disabled/base output; the disable -> base behavior is covered by test_disable_adapters)
        if not (isinstance(config, DeftConfig) and config.para):
            assert torch.allclose(outputs_before, outputs_disabled, atol=atol, rtol=rtol)

        # check that enabling + disabling adapters does not change the results
        assert torch.allclose(outputs_after, outputs_enabled_after_disable, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_disable_adapter_with_bias_warns(self, test_name, model_id, config_cls, config_kwargs):
        # When training biases in lora, disabling adapters does not reset the biases, so the output is not what users
        # might expect. Therefore, a warning should be given.

        # Note: We test only with custom models since they run really fast. There is really no point in testing the same
        # thing with decoder, encoder_decoder, etc.
        if config_cls != LoraConfig or config_cls != BOFTConfig:
            # skip this test for other configs as bias is specific to Lora
            pytest.skip("Testing bias warnings only for LoraConfig or BOFTConfig")
        if not issubclass(config_cls, (LoraConfig, BOFTConfig)):
            pytest.skip("Bias argument is only supported for LoRA or BOFT models")

        def run_with_disable(config_kwargs, bias):
            config_kwargs = config_kwargs.copy()
            config_kwargs["bias"] = bias
            model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
            config = config_cls(
                base_model_name_or_path=model_id,
                **config_kwargs,
            )
            peft_model = get_peft_model(model, config)
            with peft_model.disable_adapter():
                pass  # there is nothing to be done

        if config_cls == LoraConfig:
            # check that bias=all and bias=lora_only give a warning with the correct message
            msg_start = "Careful, disabling adapter layers with bias configured to be"
            with pytest.warns(UserWarning, match=msg_start):
                run_with_disable(config_kwargs, bias="lora_only")
            with pytest.warns(UserWarning, match=msg_start):
                run_with_disable(config_kwargs, bias="all")

        if config_cls == BOFTConfig:
            # check that bias=all and bias=boft_only give a warning with the correct message
            msg_start = "Careful, disabling adapter layers with bias configured to be"
            with pytest.warns(UserWarning, match=msg_start):
                run_with_disable(config_kwargs, bias="boft_only")
            with pytest.warns(UserWarning, match=msg_start):
                run_with_disable(config_kwargs, bias="all")

        # For bias=none, there is no warning. Unfortunately, AFAIK unittest has no option to assert that no warning is
        # given, therefore, we check that the unittest gives us an AssertionError if we check for a warning
        bias_warning_was_given = False
        try:
            with pytest.warns(UserWarning) as cm:
                run_with_disable(config_kwargs, bias="none")
            # if we get here, it means there was no AssertionError, i.e. there are warnings -- let's check that they
            # are not related to the bias setting
            if any(warning.message.args[0].startswith(msg_start) for warning in cm.warnings):
                bias_warning_was_given = True
        except AssertionError:
            # This is good, there was an AssertionError, i.e. there was no warning
            pass
        if bias_warning_was_given:
            # This is bad, there was a warning about the bias when there should not have been any.
            self.fail("There should be no warning when bias is set to 'none'")

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_active_adapter(self, test_name, model_id, config_cls, config_kwargs):
        _skip_tests_with_multiple_adapters_with_target_parameters(config_cls, config_kwargs)
        if config_kwargs.get("modules_to_save", []) or config_kwargs.get("trainable_token_indices", []):
            pytest.skip("Multiple active adapters with modules_to_save/trainable_token_indices is not supported.")

        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )
        model = get_peft_model(model, config)
        assert model.active_adapters == ["default"]
        assert model.active_adapter == "default"

        # at this stage, "default" is still the activate adapter, "other" is disabled
        model.add_adapter("other", config)
        assert model.active_adapters == ["default"]
        assert model.active_adapter == "default"

        # set "other" as the active adapter
        model.set_adapter("other")
        assert model.active_adapters == ["other"]
        assert model.active_adapter == "other"

        # set both adapters as active
        # Note: On the PeftModel, there cannot be multiple active adapters, so we have to go through model.base_model
        # instead.
        model.base_model.set_adapter(["default", "other"])
        # model.active_adapters works, as it delegates to the base_model
        assert model.active_adapters == ["default", "other"]
        # model.active_adapter would not work, thus we have to check the base_model directly
        assert model.base_model.active_adapter == ["default", "other"]

    @pytest.mark.parametrize("mixed", [False, True])
    def test_add_adapter_rejects_duplicate_name_without_mutation(self, mixed):
        # A duplicate name must fail before replacing the existing config or reinitializing its weights.
        # LoRA is sufficient here because all PEFT methods go through the same add_adapter code path.
        config = LoraConfig(target_modules=["lin0"], r=2, init_lora_weights=False)
        model = get_peft_model(MLP(), config, adapter_name="existing", mixed=mixed)

        config_before = model.peft_config["existing"]
        state_dict_before = copy.deepcopy(model.state_dict())
        replacement_config = LoraConfig(target_modules=["lin0"], r=4, init_lora_weights=False)

        with pytest.raises(ValueError, match="Adapter with name 'existing' already exists"):
            model.add_adapter("existing", replacement_config)

        assert model.peft_config["existing"] is config_before
        state_dict_after = model.state_dict()
        assert state_dict_after.keys() == state_dict_before.keys()
        for key, value in state_dict_before.items():
            assert torch.equal(state_dict_after[key], value)

    def test_set_adapter_on_merged_model_warns_and_unmerges(self, recwarn):
        # Switching the active adapter on a model with a merged layer has to unmerge that layer first, a merge
        # and a newly active adapter can't coexist, and it should warn about doing so, since the caller may not
        # expect their merge to be undone as a side effect of switching adapters.
        model = get_peft_model(MLP(), LoraConfig(target_modules=["lin0", "lin1"], init_lora_weights=False))
        model.add_adapter("other", LoraConfig(target_modules=["lin0", "lin1"], init_lora_weights=False))
        msg = "Adapter cannot be set when the model is merged. Unmerging the model first."

        # sanity check: nothing is merged yet, so switching the adapter should not warn about a merge
        model.set_adapter("default")
        assert not any(msg in str(warning.message) for warning in recwarn.list)

        model.merge_adapter()
        assert model.base_model.model.lin0.merged

        with pytest.warns(UserWarning, match=msg):
            model.set_adapter("other")

        assert not model.base_model.model.lin0.merged
        assert model.active_adapter == "other"

    @pytest.mark.parametrize("config_cls", ALL_PEFT_CONFIG_CLASSES)
    def test_set_adapter_non_overlapping_modules(self, config_cls):
        # Ensure that when setting multiple adapters, the active adapters are correctly being set, even if
        # target_modules that only overlap partially. Apart from checking model.set_adapter, also check
        # model.base_model.set_adapter. Normally, users wouldn't call this, but there are situations where this is
        # required, e.g. activating multiple adapters at once cannot be done on the PeftModel but works on LoraModel
        # etc.
        if config_cls == TrainableTokensConfig:
            pytest.skip(reason="Model has no embedding layer, skipping TrainableTokensConfig.")
        if config_cls is AdaLoraConfig:
            pytest.skip(reason="AdaLoRA supports only a single trainable adapter")
        model = DeepMLP(size=256)  # a size that works with all adapters
        extra_kwargs = {}
        if config_cls == IA3Config:
            extra_kwargs["feedforward_modules"] = []
        # target_modules overlap partially
        config0 = config_cls(target_modules=["layers.0.lin0", "layers.1.lin0"], **extra_kwargs)
        config1 = config_cls(target_modules=["layers.1.lin0", "layers.2.lin0"], **extra_kwargs)
        model = get_peft_model(model, config0, adapter_name="default")
        model.add_adapter("other", config1)

        # at this point, 'default' is active
        assert model.base_model.active_adapters == ["default"]
        # general note: for adapter layers like LoRA, the active_adapters can be "default" even if that layer has no
        # adapter called "default", it will be simply ignored in that case
        assert model.base_model.layers[0].lin0.active_adapters == ["default"]
        assert model.base_model.layers[1].lin0.active_adapters == ["default"]
        assert model.base_model.layers[2].lin0.active_adapters == ["default"]

        # activate 'other'
        model.set_adapter("other")
        assert model.base_model.active_adapters == ["other"]
        assert model.base_model.layers[0].lin0.active_adapters == ["other"]
        assert model.base_model.layers[1].lin0.active_adapters == ["other"]
        assert model.base_model.layers[2].lin0.active_adapters == ["other"]

        # go back to 'default'
        model.set_adapter("default")
        assert model.base_model.active_adapters == ["default"]
        assert model.base_model.layers[0].lin0.active_adapters == ["default"]
        assert model.base_model.layers[1].lin0.active_adapters == ["default"]
        assert model.base_model.layers[2].lin0.active_adapters == ["default"]

        # also ensure that model.base_model.set_adapter works as expected
        # activate 'other'
        model.base_model.set_adapter(["other"])
        assert model.base_model.active_adapters == ["other"]
        assert model.base_model.layers[0].lin0.active_adapters == ["other"]
        assert model.base_model.layers[1].lin0.active_adapters == ["other"]
        assert model.base_model.layers[2].lin0.active_adapters == ["other"]

        # go back to 'default'
        model.base_model.set_adapter(["default"])
        assert model.base_model.active_adapters == ["default"]
        assert model.base_model.layers[0].lin0.active_adapters == ["default"]
        assert model.base_model.layers[1].lin0.active_adapters == ["default"]
        assert model.base_model.layers[2].lin0.active_adapters == ["default"]

    @pytest.mark.parametrize("config_cls", ALL_PEFT_CONFIG_CLASSES)
    def test_set_adapter_non_overlapping_modules_to_save(self, config_cls):
        # This is similar to the previous test, but includes modules_to_save. Specifically, there was a bug where adding
        # config1 would automatically activate the modules_to_save for 'other'
        if config_cls == TrainableTokensConfig:
            pytest.skip(reason="Trainable tokens does not support modules_to_save")
        if config_cls is AdaLoraConfig:
            pytest.skip(reason="AdaLoRA supports only a single trainable adapter")
        model = DeepMLP(size=256)  # a size that works with all adapters
        extra_kwargs = {}
        if config_cls == IA3Config:
            extra_kwargs["feedforward_modules"] = []
        # targeting the same modules with modules_to_save:
        config0 = config_cls(target_modules=["layers.0.lin0"], **extra_kwargs)
        config1 = config_cls(target_modules=["layers.0.lin0"], modules_to_save=["layers.0.lin1"], **extra_kwargs)
        model = get_peft_model(model, config0, adapter_name="default")
        model.add_adapter("other", config1)

        # at this point, 'default' is active
        assert model.base_model.active_adapters == ["default"]
        assert model.base_model.layers[0].lin0.active_adapters == ["default"]
        assert model.base_model.layers[0].lin1.active_adapters == []
        assert model.base_model.layers[0].lin1.modules_to_save.other.weight.requires_grad is False

        # activate 'other'
        model.set_adapter("other")
        assert model.base_model.active_adapters == ["other"]
        assert model.base_model.layers[0].lin0.active_adapters == ["other"]
        assert model.base_model.layers[0].lin1.active_adapters == ["other"]
        assert model.base_model.layers[0].lin1.modules_to_save.other.weight.requires_grad is True

        # go back to 'default'
        model.set_adapter("default")
        assert model.base_model.active_adapters == ["default"]
        assert model.base_model.layers[0].lin0.active_adapters == ["default"]
        assert model.base_model.layers[0].lin1.active_adapters == []
        assert model.base_model.layers[0].lin1.modules_to_save.other.weight.requires_grad is False

        # also ensure that model.base_model.set_adapter works as expected
        # activate 'other'
        model.base_model.set_adapter(["other"])
        assert model.base_model.active_adapters == ["other"]
        assert model.base_model.layers[0].lin0.active_adapters == ["other"]
        assert model.base_model.layers[0].lin1.active_adapters == ["other"]
        assert model.base_model.layers[0].lin1.modules_to_save.other.weight.requires_grad is True

        # go back to 'default'
        model.base_model.set_adapter(["default"])
        assert model.base_model.active_adapters == ["default"]
        assert model.base_model.layers[0].lin0.active_adapters == ["default"]
        assert model.base_model.layers[0].lin1.active_adapters == []
        assert model.base_model.layers[0].lin1.modules_to_save.other.weight.requires_grad is False

    def test_set_adapter_non_overlapping_trainable_token_indices(self):
        # Same test as the previous one, but using trainable_token_indices instead of modules_to_save
        model = ModelEmbConv1D()
        # targeting the same modules with modules_to_save:
        config0 = LoraConfig(target_modules=["lin0"])
        config1 = LoraConfig(target_modules=["lin0"], trainable_token_indices={"emb": [0]})

        model = get_peft_model(model, config0, adapter_name="default")
        model.add_adapter("other", config1)

        # at this point, 'default' is active
        assert model.base_model.active_adapters == ["default"]
        assert model.base_model.lin0.active_adapters == ["default"]
        assert model.base_model.emb.active_adapters == []
        assert model.base_model.model.emb.token_adapter.trainable_tokens_delta.other.requires_grad is False

        # activate 'other'
        model.set_adapter("other")
        assert model.base_model.active_adapters == ["other"]
        assert model.base_model.lin0.active_adapters == ["other"]
        assert model.base_model.emb.active_adapters == ["other"]
        assert model.base_model.model.emb.token_adapter.trainable_tokens_delta.other.requires_grad is True

        # go back to 'default'
        model.set_adapter("default")
        assert model.base_model.active_adapters == ["default"]
        assert model.base_model.lin0.active_adapters == ["default"]
        assert model.base_model.emb.active_adapters == []
        assert model.base_model.model.emb.token_adapter.trainable_tokens_delta.other.requires_grad is False

        # also ensure that model.base_model.set_adapter works as expected
        # activate 'other'
        model.base_model.set_adapter(["other"])
        assert model.base_model.active_adapters == ["other"]
        assert model.base_model.lin0.active_adapters == ["other"]
        assert model.base_model.emb.active_adapters == ["other"]
        assert model.base_model.model.emb.token_adapter.trainable_tokens_delta.other.requires_grad is True

        # go back to 'default'
        model.base_model.set_adapter(["default"])
        assert model.base_model.active_adapters == ["default"]
        assert model.base_model.lin0.active_adapters == ["default"]
        assert model.base_model.emb.active_adapters == []
        assert model.base_model.model.emb.token_adapter.trainable_tokens_delta.other.requires_grad is False

    @pytest.mark.parametrize("config_cls", ALL_PEFT_CONFIG_CLASSES)
    def test_multiple_active_adapters_with_same_modules_to_save_raises(self, config_cls):
        # When we have multiple adapters each with modules_to_save, we don't allow those to target the same layer, as
        # module_to_save (unlike LoRA etc) is not additive.
        if config_cls == TrainableTokensConfig:
            pytest.skip(reason="Trainable tokens does not support modules_to_save")
        if config_cls is AdaLoraConfig:
            pytest.skip(reason="AdaLoRA supports only a single trainable adapter")
        model = DeepMLP(size=256)  # a size that works with all adapters
        extra_kwargs = {}
        if config_cls == IA3Config:
            extra_kwargs["feedforward_modules"] = []
        # targeting the same modules with modules_to_save:
        config0 = config_cls(target_modules=["layers.0.lin0"], modules_to_save=["layers.0.lin1"], **extra_kwargs)
        config1 = config_cls(target_modules=["layers.0.lin0"], modules_to_save=["layers.0.lin1"], **extra_kwargs)
        model = get_peft_model(model, config0, adapter_name="default")
        # adding the adapter is fine
        model.add_adapter("other", config1)

        msg = "Only one adapter can be set at a time for ModulesToSaveWrapper"
        with pytest.raises(ValueError, match=msg):
            model.base_model.set_adapter(["default", "other"])

    @pytest.mark.parametrize("config_cls", ALL_PEFT_CONFIG_CLASSES)
    def test_multiple_active_adapters_with_overlapping_modules_to_save_raises(self, config_cls):
        # same test as the previous one, but targeting multiple modules_to_save, some of which overlap
        if config_cls == TrainableTokensConfig:
            pytest.skip(reason="Trainable tokens does not support modules_to_save")
        if config_cls is AdaLoraConfig:
            pytest.skip(reason="AdaLoRA supports only a single trainable adapter")
        model = DeepMLP(size=256)  # a size that works with all adapters
        extra_kwargs = {}
        if config_cls == IA3Config:
            extra_kwargs["feedforward_modules"] = []
        # targeting the overlapping modules with modules_to_save:
        config0 = config_cls(
            target_modules=["layers.0.lin0"], modules_to_save=["layers.0.lin1", "layers.1.lin1"], **extra_kwargs
        )
        config1 = config_cls(
            target_modules=["layers.0.lin0"], modules_to_save=["layers.2.lin1", "layers.1.lin1"], **extra_kwargs
        )
        model = get_peft_model(model, config0, adapter_name="default")
        # adding the adapter is fine
        model.add_adapter("other", config1)

        msg = "Only one adapter can be set at a time for ModulesToSaveWrapper"
        with pytest.raises(ValueError, match=msg):
            model.base_model.set_adapter(["default", "other"])

    @pytest.mark.parametrize("config_cls", ALL_PEFT_CONFIG_CLASSES)
    def test_multiple_active_adapters_with_different_modules_to_save_works(self, config_cls):
        # same test as the previous one but targeting distinct modules_to_save; this is fine
        if config_cls == TrainableTokensConfig:
            pytest.skip(reason="Trainable tokens does not support modules_to_save")
        if config_cls is AdaLoraConfig:
            pytest.skip(reason="AdaLoRA supports only a single trainable adapter")
        model = DeepMLP(size=256)  # a size that works with all adapters
        extra_kwargs = {}
        if config_cls == IA3Config:
            extra_kwargs["feedforward_modules"] = []
        # targeting the different modules with modules_to_save:
        config0 = config_cls(target_modules=["layers.0.lin0"], modules_to_save=["layers.0.lin1"], **extra_kwargs)
        config1 = config_cls(target_modules=["layers.0.lin0"], modules_to_save=["layers.1.lin1"], **extra_kwargs)
        model = get_peft_model(model, config0, adapter_name="default")
        # adding the adapter is fine
        model.add_adapter("other", config1)
        model.base_model.set_adapter(["default", "other"])  # does not raise

        assert model.base_model.model.layers[0].lin1.active_adapters == ["default"]
        assert model.base_model.model.layers[1].lin1.active_adapters == ["other"]

    def test_multiple_active_adapters_with_same_trainable_token_indices_raises(self):
        # Same test as test_multiple_active_adapters_with_same_modules_to_save_raises but with trainable_token_indices
        # instead of modules_to_save.
        model = ModelEmbConv1D()
        # targeting the same modules with modules_to_save:
        config0 = LoraConfig(target_modules=["lin0"], trainable_token_indices={"emb": [0]})
        config1 = LoraConfig(target_modules=["lin0"], trainable_token_indices={"emb": [0]})
        model = get_peft_model(model, config0, adapter_name="default")
        # adding the adapter is fine
        model.add_adapter("other", config1)

        msg = "Only one adapter can be set at a time for TrainableTokensWrapper"
        with pytest.raises(ValueError, match=msg):
            model.base_model.set_adapter(["default", "other"])

    def test_multiple_active_adapters_with_different_trainable_token_indices_works(self):
        # Same test as the previous one but targeting different embedding layers should work
        class MyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb0 = nn.Embedding(10, 10)
                self.emb1 = nn.Embedding(10, 10)
                self.lin0 = nn.Linear(10, 10)

        model = MyModel()
        # targeting the same modules with modules_to_save:
        config0 = LoraConfig(target_modules=["lin0"], trainable_token_indices={"emb0": [0]})
        config1 = LoraConfig(target_modules=["lin0"], trainable_token_indices={"emb1": [0]})
        model = get_peft_model(model, config0, adapter_name="default")
        # adding the adapter is fine
        model.add_adapter("other", config1)
        model.base_model.set_adapter(["default", "other"])  # does not raise

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_disable_adapters_exiting_context_restores_previous_state(
        self, test_name, model_id, config_cls, config_kwargs
    ):
        # Test that when we exit the disable_adapter context, we correctly restore the enabled state of the modules as
        # they were before the context.
        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )
        model = get_peft_model(model, config)
        tuner_modules = [module for module in model.modules() if isinstance(module, BaseTunerLayer)]

        # all layers should be enabled
        assert all(not module.disable_adapters for module in tuner_modules)
        with model.disable_adapter():
            pass
        # this should not change after exiting the context
        assert all(not module.disable_adapters for module in tuner_modules)

        # now disable all layers
        model.disable_adapter_layers()
        assert all(module.disable_adapters for module in tuner_modules)
        with model.disable_adapter():
            pass
        assert all(module.disable_adapters for module in tuner_modules)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_disable_adapter_is_reentrant(self, test_name, model_id, config_cls, config_kwargs):
        # Nested disable_adapter() contexts should keep adapters disabled until the outer context exits.
        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )
        model = get_peft_model(model, config)
        tuner_modules = [module for module in model.modules() if isinstance(module, BaseTunerLayer)]

        assert all(not module.disable_adapters for module in tuner_modules)
        assert model.has_active_enabled_adapter
        with model.disable_adapter():
            assert all(module.disable_adapters for module in tuner_modules)
            assert not model.has_active_enabled_adapter
            with model.disable_adapter():
                assert all(module.disable_adapters for module in tuner_modules)
                assert not model.has_active_enabled_adapter
            # exiting the inner context must not re-enable adapters
            assert all(module.disable_adapters for module in tuner_modules)
            assert not model.has_active_enabled_adapter
        assert all(not module.disable_adapters for module in tuner_modules)
        assert model.has_active_enabled_adapter

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_disable_adapters_exiting_context_irregular_state(self, test_name, model_id, config_cls, config_kwargs):
        # When we have a model where some adapters are enabled and others are disabled, we should get a warning when
        # entering the disable_adapter context because we cannot correctly restore the state of the adapters from
        # before the context. After exiting the context, all adapters will be enabled, which is the status quo of how
        # we deal with this.
        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        config = config_cls(
            base_model_name_or_path=model_id,
            **config_kwargs,
        )
        model = get_peft_model(model, config)
        tuner_modules = [module for module in model.modules() if isinstance(module, BaseTunerLayer)]

        # now we mix the states, some enabled some not
        if len(tuner_modules) < 2:
            # next check only works with more than 1 tuner module
            return

        # disable a single layer
        tuner_modules[0].enable_adapters(False)
        # sanity check that we have both enabled and disabled layers
        assert {module.disable_adapters for module in tuner_modules} == {True, False}
        # check that we get a warning with irregular states
        msg = "The model contains some adapter layers that are enabled and others that are disabled"
        with pytest.warns(UserWarning, match=msg), model.disable_adapter():
            pass

        # when encountering irregular adapters, we enable all adapters at the end of the context
        assert all(not module.disable_adapters for module in tuner_modules)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_delete_adapter(self, test_name, model_id, config_cls, config_kwargs):
        _skip_tests_with_multiple_adapters_with_target_parameters(config_cls, config_kwargs)
        self._test_delete_adapter(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_delete_merged_adapter_raises_without_mutation(self, test_name, model_id, config_cls, config_kwargs):
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)

        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        model = get_peft_model(model, config_cls(**config_kwargs))
        tuner_layers = [module for module in model.modules() if isinstance(module, BaseTunerLayer)]
        model.merge_adapter()

        merged_before = [layer.merged_adapters[:] for layer in tuner_layers]
        available_before = [set(layer._all_available_adapter_names()) for layer in tuner_layers]

        msg = "Cannot delete adapter(s) ['default'] while they are merged. Please unmerge them first."
        with pytest.raises(ValueError, match=re.escape(msg)):
            model.delete_adapter("default")

        # the rejected deletion must leave the adapter and the merged state untouched
        assert "default" in model.peft_config
        assert [layer.merged_adapters[:] for layer in tuner_layers] == merged_before
        assert [set(layer._all_available_adapter_names()) for layer in tuner_layers] == available_before

        # after unmerging, the same deletion goes through
        model.unmerge_adapter()
        assert not any(layer.merged for layer in tuner_layers)
        model.delete_adapter("default")
        assert "default" not in model.peft_config

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_delete_merged_adapter_only_rejects_the_merged_one(self, test_name, model_id, config_cls, config_kwargs):
        # with two adapters and only one of them merged, the merged one cannot be deleted while the other still can
        _skip_if_merging_not_supported(model_id, config_cls, config_kwargs)
        _skip_tests_with_multiple_adapters_with_target_parameters(config_cls, config_kwargs)

        config_kwargs = set_init_weights_false(config_cls, config_kwargs)
        config = config_cls(**config_kwargs)
        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        model = get_peft_model(model, config, adapter_name="adapter0")
        model.add_adapter("adapter1", config)
        model.set_adapter("adapter1")
        tuner_layers = [module for module in model.modules() if isinstance(module, BaseTunerLayer)]
        model.merge_adapter()
        merged_after_merge = [layer.merged_adapters[:] for layer in tuner_layers]

        msg = "Cannot delete adapter(s) ['adapter1'] while they are merged. Please unmerge them first."
        with pytest.raises(ValueError, match=re.escape(msg)):
            model.delete_adapter("adapter1")
        assert set(model.peft_config) == {"adapter0", "adapter1"}

        # deleting the unmerged adapter is allowed and keeps the merge in place
        model.delete_adapter("adapter0")
        assert set(model.peft_config) == {"adapter1"}
        assert [layer.merged_adapters[:] for layer in tuner_layers] == merged_after_merge

        model.unmerge_adapter()
        model.delete_adapter("adapter1")
        assert not model.peft_config

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_delete_adapter_properly_cleans_up_after_itself(self, test_name, model_id, config_cls, config_kwargs):
        # Generic guard against dangling per-adapter state: after `delete_adapter`, no adapter-specific attributes
        # should remain on the model or its tuner layers. This test discovers every dict-like per-adapter container
        # automatically, so a newly added PEFT method that forgets to register one is still caught here.
        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        config = config_cls(**config_kwargs)
        model = get_peft_model(model, config, adapter_name="foobar")

        def get_dict_like_attrs(obj):
            for attr_name in dir(obj):
                if attr_name.startswith("_"):
                    continue
                try:
                    attr = getattr(obj, attr_name)
                except AttributeError:
                    continue
                is_dict_like = (
                    callable(getattr(attr, "keys", None))
                    and hasattr(attr, "__getitem__")
                    and hasattr(attr, "__contains__")
                )
                if not is_dict_like:
                    continue
                if "foobar" in attr:
                    yield attr_name, attr

        # collect dict-like attributes holding the adapter before deletion
        dict_attrs = list(get_dict_like_attrs(model))
        for module in model.modules():
            if isinstance(module, BaseTunerLayer):
                dict_attrs.extend(list(get_dict_like_attrs(module)))

        # sanity check: there should be at least one such attribute
        assert dict_attrs, f"No dict-like attributes found on {config.peft_type}, please check the test"

        model.delete_adapter(adapter_name="foobar")
        dangling_attrs = [attr_name for attr_name, attr in dict_attrs if "foobar" in attr]
        assert not dangling_attrs, f"Found dangling attributes after adapter deletion: {sorted(dangling_attrs)}"

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_delete_inactive_adapter(self, test_name, model_id, config_cls, config_kwargs):
        _skip_tests_with_multiple_adapters_with_target_parameters(config_cls, config_kwargs)
        self._test_delete_inactive_adapter(model_id, config_cls, config_kwargs)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_delete_unknown_adapter_raises(self, test_name, model_id, config_cls, config_kwargs):
        self._test_delete_unknown_adapter_raises(model_id, config_cls, config_kwargs)

    def test_delete_adapter_with_multiple_adapters_works(self):
        # Add 3 adapters, delete the active one, the next one should be active, delete the inactive one, the active one
        # should stay the same.
        config0 = LoraConfig(target_modules=["lin0"])
        config1 = LoraConfig(target_modules=["lin0"])
        config2 = LoraConfig(target_modules=["lin0"])
        model = get_peft_model(MLP(), config0, adapter_name="adapter0").to(self.torch_device)
        model.add_adapter("adapter1", config1)
        model.add_adapter("adapter2", config2)

        inputs = self.prepare_inputs_for_testing()
        assert model.active_adapters == ["adapter0"]
        model(**inputs)  # does not raise

        # delete the active adapter, next one should become active
        model.delete_adapter("adapter0")
        assert model.active_adapters == ["adapter1"]
        model(**inputs)  # does not raise

        # delete an inactive adapter, should not affect the active adapter
        model.delete_adapter("adapter2")
        assert model.active_adapters == ["adapter1"]
        model(**inputs)  # does not raise

    def test_delete_adapter_multiple_adapters_with_modules_to_save(self):
        # There are 3 adapters. Adapter 0 has modules_to_save. Delete it, we should switch to adapter 1, which does not
        # have modules_to_save. Then, we delete it too, switching to adapter 2, which has modules_to_save. Finally, we
        # delete the last adapter (state is updated but forward is no longer possible).
        model = MLP()
        inputs = self.prepare_inputs_for_testing()

        config0 = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        config1 = LoraConfig(target_modules=["lin0"])
        config2 = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        model = get_peft_model(model, config0, adapter_name="adapter0").to(self.torch_device)
        model.add_adapter("adapter1", config1)
        model.add_adapter("adapter2", config2)

        assert model.active_adapters == ["adapter0"]
        assert model.modules_to_save == {"lin1"}
        assert set(model.base_model.model.lin1.modules_to_save) == {"adapter0", "adapter2"}
        model(**inputs)  # does not raise

        # delete active adapter, should switch to the next adapter (which does not have modules_to_save)
        model.delete_adapter("adapter0")
        assert model.active_adapters == ["adapter1"]
        assert model.modules_to_save == {"lin1"}
        assert set(model.base_model.model.lin1.modules_to_save) == {"adapter2"}
        model(**inputs)  # does not raise

        # delete active adapter, should switch to the next adapter (which *does* have modules_to_save)
        model.delete_adapter("adapter1")
        assert model.active_adapters == ["adapter2"]
        assert model.modules_to_save == {"lin1"}
        assert set(model.base_model.model.lin1.modules_to_save) == {"adapter2"}
        model(**inputs)  # does not raise

        # delete last adapter
        model.delete_adapter("adapter2")
        assert model.active_adapters == []
        assert model.modules_to_save is None
        assert set(model.base_model.model.lin1.modules_to_save) == set()

    def test_delete_adapter_multiple_adapters_with_trainable_token_indices(self):
        # Same as the previous test, just using trainable_token_indices instead of modules_to_save
        # Note that we need to use a transformers model for trainable_token_indices
        model = AutoModelForCausalLM.from_pretrained("peft-internal-testing/tiny-random-OPTForCausalLM")
        inputs = {"input_ids": torch.arange(10).view(-1, 1).to(self.torch_device)}

        config0 = LoraConfig(target_modules=["q_proj"], trainable_token_indices=[0, 1])
        config1 = LoraConfig(target_modules=["q_proj"])
        config2 = LoraConfig(target_modules=["q_proj"], trainable_token_indices=[1, 3])
        model = get_peft_model(model, config0, adapter_name="adapter0").to(self.torch_device)
        model.add_adapter("adapter1", config1)
        model.add_adapter("adapter2", config2)

        embed_tokens = model.base_model.model.model.decoder.embed_tokens
        lm_head = model.base_model.model.lm_head

        assert model.active_adapters == ["adapter0"]
        assert set(embed_tokens.token_adapter.trainable_tokens_delta) == {"adapter0", "adapter2"}
        assert set(embed_tokens.token_adapter.trainable_tokens_original) == {"adapter0", "adapter2"}
        assert set(lm_head.token_adapter.trainable_tokens_delta) == {"adapter0", "adapter2"}
        assert set(lm_head.token_adapter.trainable_tokens_original) == {"adapter0", "adapter2"}
        model(**inputs)  # does not raise

        # delete active adapter, should switch to the next adapter (which does not have modules_to_save)
        model.delete_adapter("adapter0")
        assert model.active_adapters == ["adapter1"]
        assert set(embed_tokens.token_adapter.trainable_tokens_delta) == {"adapter2"}
        assert set(embed_tokens.token_adapter.trainable_tokens_original) == {"adapter2"}
        assert set(lm_head.token_adapter.trainable_tokens_delta) == {"adapter2"}
        assert set(lm_head.token_adapter.trainable_tokens_original) == {"adapter2"}
        model(**inputs)  # does not raise

        # delete active adapter, should switch to the next adapter (which *does* have modules_to_save)
        model.delete_adapter("adapter1")
        assert model.active_adapters == ["adapter2"]
        assert set(embed_tokens.token_adapter.trainable_tokens_delta) == {"adapter2"}
        assert set(embed_tokens.token_adapter.trainable_tokens_original) == {"adapter2"}
        assert set(lm_head.token_adapter.trainable_tokens_delta) == {"adapter2"}
        assert set(lm_head.token_adapter.trainable_tokens_original) == {"adapter2"}
        model(**inputs)  # does not raise

        # delete last adapter
        model.delete_adapter("adapter2")
        assert model.active_adapters == []
        assert set(embed_tokens.token_adapter.trainable_tokens_delta) == set()
        assert set(embed_tokens.token_adapter.trainable_tokens_original) == set()
        assert set(lm_head.token_adapter.trainable_tokens_delta) == set()
        assert set(lm_head.token_adapter.trainable_tokens_original) == set()

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_adding_multiple_adapters_with_bias_raises(self, test_name, model_id, config_cls, config_kwargs):
        self._test_adding_multiple_adapters_with_bias_raises(model_id, config_cls, config_kwargs)

    def test_delete_adapter_fallback_with_modules_to_save_becomes_trainable(self):
        # Bug-fix for #3716: deleting the active adapter that has no modules_to_save copy must
        # make the fallback adapter's copy trainable (it was frozen while inactive). LoRA is
        # sufficient here, as the auxiliary-module logic is shared between PEFT methods.
        model = MLP()

        config_default = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        config_other = LoraConfig(target_modules=["lin0"])
        model = get_peft_model(model, config_default, adapter_name="default").to(self.torch_device)
        assert model.base_model.model.lin1.modules_to_save["default"].weight.requires_grad
        model.add_adapter("other", config_other)
        model.set_adapter("other")
        assert not model.base_model.model.lin1.modules_to_save["default"].weight.requires_grad
        model.delete_adapter("other")
        assert model.active_adapters == ["default"]
        assert model.base_model.model.lin1.modules_to_save["default"].weight.requires_grad

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_get_base_model_state_dict(self, test_name, model_id, config_cls, config_kwargs):
        if config_kwargs.get("kasa_config", None) is not None:
            pytest.skip(
                "KaSA destructively truncates the base weight at adapter init, so the extracted base state dict "
                "intentionally differs from the original base model"
            )
        self._test_get_base_model_state_dict(model_id, config_cls, config_kwargs.copy())

    @staticmethod
    def _check_requires_grad(module, adapter_name, requires_grad):
        # a bit of a clumsy way to test requires_grad on the PEFT parameters
        for name in module.adapter_layer_names:
            module_dict = getattr(module, name)
            if adapter_name not in module_dict:
                continue
            attr = module_dict[adapter_name]
            if isinstance(attr, nn.Module):
                for param in attr.parameters():
                    assert param.requires_grad == requires_grad
            else:  # it's an nn.Parameter
                assert attr.requires_grad == requires_grad

    @pytest.mark.parametrize("config_cls", ALL_PEFT_CONFIG_CLASSES)
    def test_set_requires_grad(self, config_cls):
        # checks that the model.set_requires_grad method works as expected
        if config_cls == TrainableTokensConfig:
            pytest.skip(
                "TrainableTokensConfig has a separate test for set_requires_grad, as it needs a different model."
            )
        if config_cls is AdaLoraConfig:
            pytest.skip("AdaLoRA supports only a single trainable adapter")
        config_kwargs = {"target_modules": ["layers.0.lin0"]}
        if config_cls == IA3Config:
            config_kwargs["feedforward_modules"] = []
        config0 = config_cls(**config_kwargs)
        model = DeepMLP(size=256)  # a size that works with all adapters
        model = get_peft_model(model, config0, adapter_name="adapter0").eval()

        # check that it works with a single adapter
        self._check_requires_grad(model.base_model.model.layers[0].lin0, adapter_name="adapter0", requires_grad=True)

        # add another adapter with two target modules and with modules_to_save
        config_kwargs["target_modules"] = ["layers.0.lin0", "layers.1.lin0"]
        config_kwargs["modules_to_save"] = ["layers.2.lin0"]
        config1 = config_cls(**config_kwargs)
        model.add_adapter("adapter1", config1)

        # adapter0 still has requires_grad=True, adapter1 has requires_grad=False
        self._check_requires_grad(model.base_model.model.layers[0].lin0, adapter_name="adapter0", requires_grad=True)
        self._check_requires_grad(model.base_model.model.layers[0].lin0, adapter_name="adapter1", requires_grad=False)
        self._check_requires_grad(model.base_model.model.layers[1].lin0, adapter_name="adapter1", requires_grad=False)
        self._check_requires_grad(model.base_model.model.layers[2].lin0, adapter_name="adapter1", requires_grad=False)

        # enable grad for adapter1; adapter0 is unaffected
        model.set_requires_grad(adapter_names="adapter1")
        self._check_requires_grad(model.base_model.model.layers[0].lin0, adapter_name="adapter0", requires_grad=True)
        self._check_requires_grad(model.base_model.model.layers[0].lin0, adapter_name="adapter1", requires_grad=True)
        self._check_requires_grad(model.base_model.model.layers[1].lin0, adapter_name="adapter1", requires_grad=True)
        self._check_requires_grad(model.base_model.model.layers[2].lin0, adapter_name="adapter1", requires_grad=True)

        # disable adapter for both
        model.set_requires_grad(adapter_names=["adapter0", "adapter1"], requires_grad=False)
        self._check_requires_grad(model.base_model.model.layers[0].lin0, adapter_name="adapter0", requires_grad=False)
        self._check_requires_grad(model.base_model.model.layers[0].lin0, adapter_name="adapter1", requires_grad=False)
        self._check_requires_grad(model.base_model.model.layers[1].lin0, adapter_name="adapter1", requires_grad=False)

    def test_set_requires_grad_trainable_tokens(self):
        # same as test_set_requires_grad for trainable tokens
        class EmbModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb0 = nn.Embedding(10, 10)
                self.emb1 = nn.Embedding(10, 10)

        config_kwargs = {"target_modules": ["emb0"], "token_indices": [0, 2, 4]}
        config0 = TrainableTokensConfig(**config_kwargs)
        model = EmbModel()
        model = get_peft_model(model, config0, adapter_name="adapter0").eval()

        # check that it works with a single adapter
        self._check_requires_grad(model.base_model.model.emb0, adapter_name="adapter0", requires_grad=True)

        # add another adapter which targets 2 embedding layers
        config_kwargs["target_modules"] = ["emb0", "emb1"]
        config1 = TrainableTokensConfig(**config_kwargs)
        model.add_adapter("adapter1", config1)

        # adapter0 still has requires_grad=True, adapter1 has requires_grad=False
        self._check_requires_grad(model.base_model.model.emb0, adapter_name="adapter0", requires_grad=True)
        self._check_requires_grad(model.base_model.model.emb0, adapter_name="adapter1", requires_grad=False)
        self._check_requires_grad(model.base_model.model.emb1, adapter_name="adapter1", requires_grad=False)

        # enable grad for adapter1; adapter0 is unaffected
        model.set_requires_grad(adapter_names="adapter1")
        self._check_requires_grad(model.base_model.model.emb0, adapter_name="adapter0", requires_grad=True)
        self._check_requires_grad(model.base_model.model.emb0, adapter_name="adapter1", requires_grad=True)
        self._check_requires_grad(model.base_model.model.emb1, adapter_name="adapter1", requires_grad=True)

        # disable adapter for both
        model.set_requires_grad(adapter_names=["adapter0", "adapter1"], requires_grad=False)
        self._check_requires_grad(model.base_model.model.emb0, adapter_name="adapter0", requires_grad=False)
        self._check_requires_grad(model.base_model.model.emb0, adapter_name="adapter1", requires_grad=False)
        self._check_requires_grad(model.base_model.model.emb1, adapter_name="adapter1", requires_grad=False)

    def test_weight_bias_attributes(self):
        model = MLP()
        config = LoraConfig(target_modules=["lin0"])
        model = get_peft_model(model, config)
        assert hasattr(model.base_model.model.lin0, "weight")
        assert hasattr(model.base_model.model.lin0, "bias")

    def test_multiple_adapters_automatic_modules_to_save(self):
        # See issue 1574
        # When we use certain task types, PeftModel.modules_to_save is automatically updated to include some extra
        # layers not specified in the PeftConfig. This attribute should be honored for all adapters, not just for
        # the default adapter.
        config0 = LoraConfig(task_type=TaskType.SEQ_CLS)
        config1 = LoraConfig(task_type=TaskType.SEQ_CLS)
        with hub_online_once("bert-base-uncased"):
            model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased")
        model = get_peft_model(model, config0)
        # sanity check
        assert model.modules_to_save

        model.add_adapter("other", config1)
        assert "default" in model.base_model.classifier.modules_to_save
        assert "other" in model.base_model.classifier.modules_to_save

    @pytest.mark.parametrize(
        "config_cls",
        [
            IA3Config,
            BeftConfig,
            FrodConfig,
            LoHaConfig,
            LoKrConfig,
            LoraConfig,
            HRAConfig,
            ShiraConfig,
            SupertuningConfig,
            MissConfig,
        ],
    )
    def test_multiple_adapters_mixed_modules_to_save(self, config_cls):
        # See issue 1574
        # Check that we can have a model where one adapter has modules_to_save and the other doesn't. It should be
        # possible to switch between those adapters and to use them.
        if hasattr(config_cls, "feedforward_modules"):  # IA³
            config_cls = partial(config_cls, feedforward_modules=["lin0"])

        if config_cls == MissConfig:
            config_cls = partial(config_cls, r=2)
        if config_cls == ShiraConfig:
            config_cls = partial(config_cls, r=1)
        if config_cls == SupertuningConfig:
            config_cls = partial(config_cls, sparsity=0.5)

        config0 = config_cls(target_modules=["lin0"], modules_to_save=["lin1"])
        config1 = config_cls(target_modules=["lin0"])
        model = MLP()
        model = get_peft_model(model, config0).to(self.torch_device)
        model.add_adapter("other", config1)

        assert "default" in model.base_model.lin1.modules_to_save
        assert "other" not in model.base_model.lin1.modules_to_save

        # check that switching adapters and predicting does not raise
        inputs = self.prepare_inputs_for_testing()
        # "default" adapter is active
        model(**inputs)
        # switch to "other" adapter
        model.set_adapter("other")
        model(**inputs)

    @pytest.mark.parametrize(
        "config_cls",
        [
            IA3Config,
            BeftConfig,
            FrodConfig,
            LoHaConfig,
            LoKrConfig,
            LoraConfig,
            HRAConfig,
            ShiraConfig,
            SupertuningConfig,
        ],
    )
    def test_multiple_adapters_mixed_modules_to_save_order_switched(self, config_cls):
        # See issue 1574
        # Same test as test_multiple_adapters_mixed_modules_to_save, but this time the 2nd adapter has modules_to_save.
        if hasattr(config_cls, "feedforward_modules"):  # IA³
            config_cls = partial(config_cls, feedforward_modules=["lin0"])

        if config_cls == MissConfig:
            config_cls = partial(config_cls, r=2)
        if config_cls == ShiraConfig:
            config_cls = partial(config_cls, r=1)
        if config_cls == SupertuningConfig:
            config_cls = partial(config_cls, sparsity=0.5)

        config0 = config_cls(target_modules=["lin0"])
        config1 = config_cls(target_modules=["lin0"], modules_to_save=["lin1"])
        model = MLP()
        model = get_peft_model(model, config0).to(self.torch_device)
        model.add_adapter("other", config1)

        assert "default" not in model.base_model.lin1.modules_to_save
        assert "other" in model.base_model.lin1.modules_to_save

        # check that switching adapters and predicting does not raise
        inputs = self.prepare_inputs_for_testing()
        # "default" adapter is active
        model(**inputs)
        # switch to "other" adapter
        model.set_adapter("other")
        model(**inputs)

    @pytest.mark.parametrize("config_cls", [IA3Config, LoraConfig])
    @pytest.mark.parametrize("source_first", [True, False])
    def test_multiple_adapters_mixed_modules_to_save_merging_adapters(self, config_cls, source_first):
        # See issue 1574
        # This test is similar to test_multiple_adapters_mixed_modules_to_save, but it also checks that merging adapter
        # weights works when one adapter has a modules_to_save and the other hasn't
        if config_cls == IA3Config:
            # IA³ scales the input of feedforward modules and the output of the others; which of the two is used
            # doesn't matter for modules_to_save, so only the feedforward case is tested
            config_cls = partial(config_cls, feedforward_modules=["lin0"])
        config0 = config_cls(target_modules=["lin0"], modules_to_save=["lin1"])
        config1 = config_cls(target_modules=["lin0"])
        model = MLP()
        model = get_peft_model(model, config0).to(self.torch_device)
        model.add_adapter("other", config1)
        lin1 = model.base_model.model.lin1
        # simulate training of the modules_to_save copy
        with torch.no_grad():
            lin1.modules_to_save["default"].weight.add_(1.0)

        # check that this does not raise
        adapters = ["default", "other"] if source_first else ["other", "default"]
        model.add_weighted_adapter(adapters, weights=[1.0, 1.0], adapter_name="merged")

        # since one of the adapters that was merged has a modules_to_save, that one should be used for the merged
        # adapter
        assert "default" in lin1.modules_to_save
        assert "other" not in lin1.modules_to_save
        assert "merged" in lin1.modules_to_save
        assert torch.equal(lin1.modules_to_save["merged"].weight, lin1.modules_to_save["default"].weight)
        assert lin1.modules_to_save["merged"].weight is not lin1.modules_to_save["default"].weight
        assert model.peft_config["merged"].modules_to_save == ["lin1"]

        # check that using the merged adapter does not raise
        model.set_adapter("merged")
        inputs = self.prepare_inputs_for_testing()
        model(**inputs)

    def test_multiple_adapters_same_modules_to_save_merging_adapters_raises(self):
        # See issue 1574
        # This test is similar to test_multiple_adapters_mixed_modules_to_save_merging_adapters but here the two
        # adapters target the same module with modules_to_save. In this case, trying to merge the adapter weights
        # should raise an error.
        config0 = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        config1 = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        model = MLP()
        model = get_peft_model(model, config0).to(self.torch_device)
        model.add_adapter("other", config1)

        msg = re.escape(
            "Cannot add weighted adapters if they target the same module with modules_to_save, but found 1 such "
            "instance(s)."
        )
        with pytest.raises(ValueError, match=msg):
            model.add_weighted_adapter(["default", "other"], weights=[1.0, 1.0], adapter_name="merged")

    @pytest.mark.parametrize("source_first", [True, False])
    def test_add_weighted_adapter_copies_trainable_token_indices(self, source_first):
        model = ModelEmbConv1D()
        config0 = LoraConfig(target_modules=["lin0"], trainable_token_indices={"emb": [0, 1]})
        config1 = LoraConfig(target_modules=["lin0"])
        model = get_peft_model(model, config0, adapter_name="source")
        model.add_adapter("other", config1)

        trainable_tokens = model.base_model.model.emb.token_adapter
        with torch.no_grad():
            trainable_tokens.trainable_tokens_delta["source"].add_(1.0)

        adapters = ["source", "other"] if source_first else ["other", "source"]
        model.add_weighted_adapter(adapters, weights=[1.0, 1.0], adapter_name="merged", combination_type="cat")

        assert model.peft_config["merged"].trainable_token_indices == {"emb": [0, 1]}
        assert trainable_tokens.token_indices["merged"] == trainable_tokens.token_indices["source"]
        assert torch.equal(
            trainable_tokens.trainable_tokens_delta["merged"], trainable_tokens.trainable_tokens_delta["source"]
        )
        assert (
            trainable_tokens.trainable_tokens_delta["merged"] is not trainable_tokens.trainable_tokens_delta["source"]
        )

    def test_add_weighted_adapter_with_multiple_trainable_token_indices_raises(self):
        model = ModelEmbConv1D()
        config0 = LoraConfig(target_modules=["lin0"], trainable_token_indices={"emb": [0]})
        config1 = LoraConfig(target_modules=["lin0"], trainable_token_indices={"emb": [1]})
        model = get_peft_model(model, config0, adapter_name="default")
        model.add_adapter("other", config1)

        msg = "Cannot add weighted adapters when more than one source adapter has trainable_token_indices"
        with pytest.raises(ValueError, match=msg):
            model.add_weighted_adapter(["default", "other"], weights=[1.0, 1.0], adapter_name="merged")

    def test_multiple_adapters_seq_cls_mixed_modules_to_save_merging_adapters(self):
        # See issue 1574
        # This test is similar to test_multiple_adapters_mixed_modules_to_save_merging_adapters but uses a SEQ_CLS
        # model like in test_multiple_adapters_automatic_modules_to_save. This should raise an error because the same
        # module is implicitly targeted by modules_to_save twice.
        config0 = LoraConfig(task_type=TaskType.SEQ_CLS)
        config1 = LoraConfig(task_type=TaskType.SEQ_CLS)
        with hub_online_once("bert-base-uncased"):
            model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased")
        model = get_peft_model(model, config0)
        model.add_adapter("other", config1)

        msg = re.escape(
            "Cannot add weighted adapters if they target the same module with modules_to_save, but found 1 such "
            "instance(s)."
        )
        with pytest.raises(ValueError, match=msg):
            model.add_weighted_adapter(["default", "other"], weights=[1.0, 1.0], adapter_name="merged")

    def test_add_weighted_adapter_cat_with_rank_pattern(self):
        # Tests against a bug described in #2512, which resulted from the rank_pattern not being taken into account.
        config0 = LoraConfig(target_modules=["lin0", "lin1"], r=8, rank_pattern={"lin0": 2})
        config1 = LoraConfig(target_modules=["lin0", "lin1"], r=8, rank_pattern={"lin0": 16})
        model = MLP()
        model = get_peft_model(model, config0).to(self.torch_device)
        model.add_adapter("other", config1)
        model.add_weighted_adapter(
            ["default", "other"], weights=[1.0, 1.0], adapter_name="merged", combination_type="cat"
        )

    def test_add_weighted_adapter_negative_weight_negates_adapter(self):
        # Test that weight=-1.0 properly negates an adapter
        torch.manual_seed(42)
        model = MLP()
        config = LoraConfig(target_modules=["lin0"], init_lora_weights=False)
        model = get_peft_model(model, config, adapter_name="adapter1")

        # Create merged adapter with weight=-1.0
        model.add_weighted_adapter(
            adapters=["adapter1"],
            weights=[-1.0],
            adapter_name="merged_negative",
            combination_type="linear",
        )

        for module in model.modules():
            if isinstance(module, lora.LoraLayer):
                dw_adapter1 = module.get_delta_weight("adapter1")
                dw_negative = module.get_delta_weight("merged_negative")
                assert torch.allclose(dw_adapter1, -dw_negative, atol=1e-6)

    @pytest.mark.parametrize("combination_type", ["linear", "cat"])
    def test_add_weighted_adapter_with_rslora_identity_two_adapters(self, combination_type):
        # See #3449
        # With a single source adapter, add_weighted_adapter collapses combination_type to "linear", so the "cat"
        # branch is only exercised with >= 2 adapters. Here a second, fully-zeroed adapter is added so the merged
        # adapter must still reproduce the first one exactly. Without the use_rslora=False fix the merged adapter is
        # sqrt(r) overscaled: at r=4 the delta-weight norm ratio is 2.0 for "linear" and ~2.83 for "cat" instead of 1.0.
        # combination_type="svd" is intentionally excluded: it has a separate, pre-existing double-scaling bug in
        # _svd_generalized_task_arithmetic_weighted_adapter (unrelated to rslora) and is out of scope for this fix.
        torch.manual_seed(42)
        config = LoraConfig(r=4, target_modules=["lin0"], init_lora_weights=False, use_rslora=True)
        model = get_peft_model(MLP(), config, adapter_name="adapter1")
        model.add_adapter("adapter2", config)
        # Zero the second adapter so it contributes nothing; the merged adapter must reproduce adapter1.
        for module in model.modules():
            if isinstance(module, lora.LoraLayer) and "adapter2" in module.lora_A:
                module.lora_A["adapter2"].weight.data.zero_()
                module.lora_B["adapter2"].weight.data.zero_()

        model.add_weighted_adapter(
            adapters=["adapter1", "adapter2"],
            weights=[1.0, 1.0],
            adapter_name="merged",
            combination_type=combination_type,
        )

        for module in model.modules():
            if isinstance(module, lora.LoraLayer) and "merged" in module.lora_A:
                dw_adapter1 = module.get_delta_weight("adapter1")
                dw_merged = module.get_delta_weight("merged")
                assert torch.allclose(dw_adapter1, dw_merged, atol=1e-5)

    def test_add_weighted_adapter_subtraction_with_negative_weights(self):
        # Test that merging two identical adapters with weights [1.0, -1.0] results in approximately zero weights
        model = MLP()
        config = LoraConfig(target_modules=["lin0"], init_lora_weights=False)

        # Create two identical adapters by using the same seed
        torch.manual_seed(42)
        model = get_peft_model(model, config, adapter_name="adapter1")

        torch.manual_seed(42)
        model.add_adapter("adapter2", config)

        # Merge with weights [1.0, -1.0] - should cancel out exactly
        model.add_weighted_adapter(
            adapters=["adapter1", "adapter2"],
            weights=[1.0, -1.0],
            adapter_name="cancelled",
            combination_type="linear",
        )

        # Verify the merged adapter has weights of approximately 0
        for module in model.modules():
            if isinstance(module, lora.LoraLayer):
                dw_cancelled = module.get_delta_weight("cancelled")
                assert torch.allclose(dw_cancelled, torch.zeros_like(dw_cancelled))

    @pytest.mark.parametrize("weights", [[1.0, 1.0], [0.0, 1.0], [5.0, 0.01], [-1.0, -1.0], [0.5, -0.3]])
    @pytest.mark.parametrize(
        "combination_type, min_corr, max_mse",
        [
            # note: SVD and cat are 'precise', the others are approximation
            ("svd", 0.99, 0.01),
            ("cat", 0.99, 0.01),
            ("linear", 0.6, 1.0),
            ("ties", 0.4, 1.0),
            ("ties_svd", 0.8, 1.0),
            ("dare_ties", 0.1, None),
            ("dare_ties_svd", 0.55, None),
            ("dare_linear", 0.2, None),
            ("dare_linear_svd", 0.6, None),
            ("magnitude_prune", 0.55, 1.0),
            ("magnitude_prune_svd", 0.9, 0.1),
        ],
    )
    def test_add_weighted_adapter_with_different_scaling(self, weights, combination_type, min_corr, max_mse):
        # Check that the actually merged weights correspond to what their theoretical value should be. Note that each
        # method is an approximation so we can never expect exact equality. We thus test for correlation and MSE as a
        # proxy. The acceptance criteria are empirically determined and thus serve more as a regression test than
        # actually proving that the merging method works.
        torch.manual_seed(42)
        model = MLP()

        # Create two configs with different lora_alpha (different scaling factors)
        config1 = LoraConfig(
            r=8,
            lora_alpha=16,  # scaling = 16/8 = 2
            target_modules=["lin0"],
            init_lora_weights=False,
        )
        config2 = LoraConfig(
            r=8,
            lora_alpha=32,  # scaling = 32/8 = 4
            target_modules=["lin0"],
            init_lora_weights=False,
        )

        model = get_peft_model(model, config1, adapter_name="adapter1")
        model.add_adapter("adapter2", config2)
        model.add_weighted_adapter(
            adapters=["adapter1", "adapter2"],
            weights=weights,
            adapter_name="merged",
            combination_type=combination_type,
            density=0.5,
        )
        model.set_adapter("merged")
        dummy_input = torch.randn(2, 10)
        output = model(dummy_input)
        assert output is not None

        # We cannot expect the merged weights to be approximately equal because we're dealing with rough approximations.
        # Therefore, we check for correlation to verify that the direction is right and MSE to verify that the magnitude
        # is right.
        for module in model.modules():
            if isinstance(module, lora.LoraLayer):
                dw1 = module.get_delta_weight("adapter1")
                dw2 = module.get_delta_weight("adapter2")
                dw_merged = module.get_delta_weight("merged")
                expected = weights[0] * dw1 + weights[1] * dw2
                corr = torch.corrcoef(torch.stack((dw_merged.flatten(), expected.flatten())))
                mse = ((dw_merged - expected) ** 2).mean()
                assert corr[0, 1] > min_corr
                if max_mse is not None:
                    assert mse < max_mse

    @pytest.mark.parametrize(
        "conv_layer",
        [
            nn.Conv1d(10, 10, 3),
            nn.Conv2d(10, 10, 3),
            nn.Conv2d(10, 10, 1),
            nn.Conv3d(10, 10, 3),
        ],
    )
    @pytest.mark.parametrize("svd_lowrank", [False, True])
    def test_add_weighted_adapter_svd_conv_layers(self, conv_layer, svd_lowrank):
        # SVD based combination types used to flatten the delta weight only for Conv2d, so Conv1d and Conv3d failed
        torch.manual_seed(0)

        class ConvModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = conv_layer

            def forward(self, X):
                return self.conv(X)

        config = LoraConfig(target_modules=["conv"], r=4, init_lora_weights=False)
        model = get_peft_model(ConvModel(), config, adapter_name="adapter1")
        model.add_adapter("adapter2", config)
        # with r1 + r2 <= svd_rank <= min(out_channels, in_channels * prod(kernel_size)) the SVD is exact and the
        # merged delta weight must equal the weighted sum
        model.add_weighted_adapter(
            adapters=["adapter1", "adapter2"],
            weights=[0.5, 0.5],
            adapter_name="merged",
            combination_type="svd",
            svd_rank=8,
            svd_lowrank=svd_lowrank,
        )

        module = model.base_model.model.conv
        expected = 0.5 * module.get_delta_weight("adapter1") + 0.5 * module.get_delta_weight("adapter2")
        dw_merged = module.get_delta_weight("merged")
        assert dw_merged.shape == module.base_layer.weight.shape
        assert torch.allclose(dw_merged, expected, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize(
        "combination_type", ["svd", "ties_svd", "dare_linear_svd", "dare_ties_svd", "magnitude_prune_svd"]
    )
    @pytest.mark.parametrize("weights", [[1.0, 1.0], [0.5, -0.3]])
    @pytest.mark.parametrize(
        "layer_cls, layer_args",
        [(nn.Linear, (20, 10)), (nn.Embedding, (100, 10)), (Conv1D, (10, 20))],
    )
    def test_add_weighted_adapter_svd_lowrank_matches_svd(self, combination_type, weights, layer_cls, layer_args):
        # The default q spans the smaller layer dimension here, so the low-rank merge should match dense SVD.
        torch.manual_seed(0)
        config = LoraConfig(target_modules=["0"], r=8, init_lora_weights=False)
        model = get_peft_model(nn.Sequential(layer_cls(*layer_args)), config, adapter_name="adapter1")
        model.add_adapter("adapter2", LoraConfig(target_modules=["0"], r=4, init_lora_weights=False))
        for adapter_name, svd_lowrank in [("dense", False), ("lowrank", True)]:
            # same seed, so that the DARE masks match and the randomized low-rank decomposition is reproducible
            torch.manual_seed(1)
            model.add_weighted_adapter(
                adapters=["adapter1", "adapter2"],
                weights=weights,
                adapter_name=adapter_name,
                combination_type=combination_type,
                density=0.5,
                svd_lowrank=svd_lowrank,
            )

        module = model.base_model.model[0]
        dw_dense = module.get_delta_weight("dense")
        dw_lowrank = module.get_delta_weight("lowrank")
        assert torch.allclose(dw_lowrank, dw_dense, atol=1e-4, rtol=1e-4)

    def test_add_weighted_adapter_svd_lowrank_q_and_niter(self):
        # Check the default and explicit q and niter arguments passed to torch.svd_lowrank.
        torch.manual_seed(0)
        config = LoraConfig(target_modules=["lin0"], r=4, init_lora_weights=False)
        model = get_peft_model(MLP(), config, adapter_name="adapter1")
        model.add_adapter("adapter2", LoraConfig(target_modules=["lin0"], r=4, init_lora_weights=False))

        with patch("torch.svd_lowrank", wraps=torch.svd_lowrank) as mock_svd_lowrank:
            # The default q sums the input ranks even when the requested output rank is smaller.
            model.add_weighted_adapter(["adapter1", "adapter2"], [1.0, 1.0], "default_q", svd_rank=3, svd_lowrank=True)
            assert mock_svd_lowrank.call_args.kwargs == {"q": 8, "niter": 2}

            # A larger output rank raises the default q.
            model.add_weighted_adapter(
                ["adapter1", "adapter2"], [1.0, 1.0], "large_rank", svd_rank=9, svd_lowrank=True
            )
            assert mock_svd_lowrank.call_args.kwargs == {"q": 9, "niter": 2}
            model.delete_adapter("large_rank")
            # The sum of ranks (4 + 10) exceeds the smaller dimension of lin0 (10 x 20), so q is capped at 10.
            model.add_adapter("adapter3", LoraConfig(target_modules=["lin0"], r=10, init_lora_weights=False))
            model.add_weighted_adapter(["adapter1", "adapter3"], [1.0, 1.0], "capped_q", svd_lowrank=True)
            assert mock_svd_lowrank.call_args.kwargs == {"q": 10, "niter": 2}

            model.add_weighted_adapter(
                ["adapter1", "adapter2"],
                [1.0, 1.0],
                "custom_q",
                svd_lowrank=True,
                svd_lowrank_q=5,
                svd_lowrank_niter=4,
            )
            assert mock_svd_lowrank.call_args.kwargs == {"q": 5, "niter": 4}

        msg = re.escape("svd_lowrank_q (3) must be at least the rank of the merged adapter (4).")
        with pytest.raises(ValueError, match=msg):
            model.add_weighted_adapter(
                ["adapter1", "adapter2"], [1.0, 1.0], "small_q", svd_lowrank=True, svd_lowrank_q=3
            )

    def test_multiple_adapters_no_needless_copy_modules_to_save(self):
        # See 2206
        # The problem was that we keep a "global" modules_to_save on the model which contains all possible
        # modules_to_save for each adapter. When the first adapter targets embed_tokens with modules_to_save and the
        # second adapter targets lm_head, then embed_tokens will create a copy of the original module for the second
        # adapter, even though it's not needed. The copy still acts as expected but uses unnecessary memory.
        model_id = "peft-internal-testing/tiny-random-OPTForCausalLM"
        model = AutoModelForCausalLM.from_pretrained(model_id).to(self.torch_device)
        config0 = LoraConfig(modules_to_save=["embed_tokens"])
        config1 = LoraConfig(modules_to_save=["lm_head"])
        model = get_peft_model(model, config0)
        model.add_adapter("other", config1)

        lm_head_keys = list(model.base_model.model.lm_head.modules_to_save.keys())
        assert lm_head_keys == ["other"]

        embed_token_keys = list(model.base_model.model.model.decoder.embed_tokens.modules_to_save.keys())
        # before the fix, this would be: ['default', 'other']
        assert embed_token_keys == ["default"]

    def test_existing_model_card(self):
        # ensure that if there is already a model card, it is not overwritten
        model = MLP()
        config = LoraConfig(target_modules=["lin0"])
        model = get_peft_model(model, config)

        with tempfile.TemporaryDirectory() as tmp_dirname:
            # create a model card
            text = "---\nmeta: hello\n---\nThis is a model card\n"
            with open(os.path.join(tmp_dirname, "README.md"), "w") as f:
                f.write(text)

            model.save_pretrained(tmp_dirname, save_embedding_layers=False)
            with open(os.path.join(tmp_dirname, "README.md")) as f:
                model_card = f.read()

        assert "library_name: peft" in model_card
        assert "meta: hello" in model_card
        assert "This is a model card" in model_card

    def test_non_existing_model_card(self):
        # ensure that if there is already a model card, it is not overwritten
        model = MLP()
        config = LoraConfig(target_modules=["lin0"])
        model = get_peft_model(model, config)

        with tempfile.TemporaryDirectory() as tmp_dirname:
            model.save_pretrained(tmp_dirname, save_embedding_layers=False)
            with open(os.path.join(tmp_dirname, "README.md")) as f:
                model_card = f.read()

        assert "library_name: peft" in model_card
        # rough check that the model card is pre-filled
        assert len(model_card) > 1000

    # The tests below are the ones that cover `save_embedding_layers` for custom models, so unlike the other tests in
    # this file (see the note at the top), they pass values other than `False` explicitly.
    @pytest.mark.parametrize("save_embedding_layers", ["auto", True, False])
    @pytest.mark.parametrize(
        "peft_config",
        [
            (LoraConfig(target_modules=["lin0", "embed_tokens"], init_lora_weights=False)),
            (LoraConfig(target_modules=r"^embed_tokens", init_lora_weights=False)),
        ],
    )
    def test_save_pretrained_targeting_lora_to_embedding_layer(self, save_embedding_layers, tmp_path, peft_config):
        model = ModelEmbWithEmbeddingUtils()
        model = get_peft_model(model, peft_config)

        if save_embedding_layers == "auto":
            # assert warning
            msg_start = "Setting `save_embedding_layers` to `True` as embedding layers found in `target_modules`."
            with pytest.warns(UserWarning, match=msg_start):
                model.save_pretrained(tmp_path, save_embedding_layers=save_embedding_layers)
        else:
            model.save_pretrained(tmp_path, save_embedding_layers=save_embedding_layers)

        state_dict = safe_load_file(tmp_path / "adapter_model.safetensors")
        contains_embedding = "base_model.model.embed_tokens.base_layer.weight" in state_dict

        if save_embedding_layers in ["auto", True]:
            assert contains_embedding
            assert torch.allclose(
                model.base_model.model.embed_tokens.base_layer.weight,
                state_dict["base_model.model.embed_tokens.base_layer.weight"],
            )
        else:
            assert not contains_embedding

    @pytest.mark.parametrize("save_embedding_layers", ["auto", True, False])
    @pytest.mark.parametrize(
        "peft_config",
        [
            (LoraConfig(target_modules=["lin0", "emb"], init_lora_weights=False)),
            (LoraConfig(target_modules=r"^emb", init_lora_weights=False)),
        ],
    )
    def test_save_pretrained_targeting_lora_to_embedding_layer_non_transformers(
        self, save_embedding_layers, tmp_path, peft_config
    ):
        model = ModelEmbConv1D()
        model = get_peft_model(model, peft_config)

        if save_embedding_layers is True:
            with pytest.warns(
                UserWarning,
                match=r"Could not identify embedding layer\(s\) because the model is not a 🤗 transformers model\.",
            ):
                model.save_pretrained(tmp_path, save_embedding_layers=save_embedding_layers)
        else:
            model.save_pretrained(tmp_path, save_embedding_layers=save_embedding_layers)

        state_dict = safe_load_file(tmp_path / "adapter_model.safetensors")
        assert "base_model.model.emb.base_layer.weight" not in state_dict

    def test_load_resized_embedding_ignore_mismatched_sizes(self):
        # issue #1605
        # Make it possible to load a LoRA layer that targets an embedding layer even if the sizes mismatch by passing
        # ignore_mismatched_sizes=True
        model = ModelEmbConv1D(emb_size=100)
        config = LoraConfig(target_modules=["emb", "lin0"], init_lora_weights=False)
        model = get_peft_model(model, config)

        # note: not using the context manager here because it fails on Windows CI for some reason
        tmp_dirname = tempfile.mkdtemp()
        try:
            model.save_pretrained(tmp_dirname, save_embedding_layers=False)
            model = ModelEmbConv1D(emb_size=105)

            # first check that this raises
            with pytest.raises(RuntimeError) as exc:
                PeftModel.from_pretrained(model, tmp_dirname)
            msg = exc.value.args[0]
            assert "size mismatch" in msg and "100" in msg and "105" in msg

            # does not raise
            PeftModel.from_pretrained(model, tmp_dirname, ignore_mismatched_sizes=True)
        finally:
            try:
                shutil.rmtree(tmp_dirname)
            except PermissionError:
                # windows error
                pass

    def test_save_embedding_layers_excludes_similarly_named_sibling(self, tmp_path):
        # A module whose name merely starts with the embedding module name is not an embedding layer and must not be
        # swept into the checkpoint by the key selection.
        model = ModelEmbWithSibling()
        model = get_peft_model(model, LoraConfig(target_modules=["lin0"]))
        model.save_pretrained(tmp_path, save_embedding_layers=True)

        state_dict = safe_load_file(tmp_path / "adapter_model.safetensors")
        assert "base_model.model.embed_tokens.weight" in state_dict  # sanity check
        assert not any("embed_tokens_extra" in key for key in state_dict)

    def test_load_does_not_overwrite_similarly_named_sibling(self, tmp_path):
        # The leaked key is not reported in unexpected_keys, so loading such a checkpoint would silently overwrite a
        # frozen base model weight of the target model.
        model = ModelEmbWithSibling()
        model = get_peft_model(model, LoraConfig(target_modules=["lin0"]))
        model.save_pretrained(tmp_path, save_embedding_layers=True)
        del model

        model = ModelEmbWithSibling()
        with torch.no_grad():
            model.embed_tokens_extra.weight.fill_(123.0)
        target = PeftModel.from_pretrained(model, tmp_path)
        extra_weight = target.base_model.model.embed_tokens_extra.weight
        assert torch.allclose(extra_weight, torch.full_like(extra_weight, 123.0))

    def test_ignore_mismatched_sizes_with_scalar_modules_to_save(self, tmp_path):
        # Regression test for #3676: modules_to_save can include scalar state entries.
        class ModelWithBatchNorm(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(3, 3)
                self.norm = nn.BatchNorm1d(3)

            def forward(self, x):
                return self.norm(self.linear(x))

        config = LoraConfig(target_modules=["linear"], modules_to_save=["norm"])
        model = get_peft_model(ModelWithBatchNorm(), config)
        model.base_model.model.norm.modules_to_save["default"].num_batches_tracked.fill_(7)
        model.save_pretrained(tmp_path, save_embedding_layers=False)
        state_dict = safe_load_file(tmp_path / "adapter_model.safetensors")
        assert state_dict["base_model.model.norm.num_batches_tracked"].ndim == 0

        loaded = PeftModel.from_pretrained(
            ModelWithBatchNorm(), tmp_path, ignore_mismatched_sizes=True, torch_device="cpu"
        )

        assert loaded.base_model.model.norm.modules_to_save["default"].num_batches_tracked.item() == 7

    @pytest.mark.parametrize(
        "config0",
        [
            LoraConfig(target_modules=["lin0"], init_lora_weights=False),
            LoKrConfig(target_modules=["lin0"], init_weights=False),
            LoHaConfig(target_modules=["lin0"], init_weights=False),
            AdaLoraConfig(target_modules=["lin0"], init_lora_weights=False, total_step=1),
            IA3Config(target_modules=["lin0"], feedforward_modules=["lin0"], init_ia3_weights=False),
            BeftConfig(target_modules=["lin0"], init_weights=False),
            FrodConfig(target_modules=["lin0"], init_weights=False),
            OFTConfig(target_modules=["lin0"], init_weights=False, r=2, oft_block_size=0),
            BOFTConfig(target_modules=["lin0"], init_weights=False, boft_block_size=2),
            HRAConfig(target_modules=["lin0"], init_weights=False),
            MissConfig(target_modules=["lin0"], init_weights=False, r=2),
        ],
    )
    def test_adapter_name_makes_no_difference(self, config0):
        # It should not matter whether we use the default adapter name or a custom one
        model_cls = MLP
        input = torch.arange(90).reshape(9, 10).to(self.torch_device)

        # base model
        torch.manual_seed(0)
        base_model = model_cls().eval().to(self.torch_device)
        output_base = base_model(input)

        # default name
        torch.manual_seed(0)
        base_model = model_cls().eval().to(self.torch_device)
        torch.manual_seed(0)
        peft_model_default = get_peft_model(base_model, config0, adapter_name="default").eval().to(self.torch_device)
        output_default = peft_model_default(input)
        sd_default = peft_model_default.state_dict()

        # custom name 1
        torch.manual_seed(0)
        base_model = model_cls().eval().to(self.torch_device)
        torch.manual_seed(0)
        peft_model_custom1 = get_peft_model(base_model, config0, adapter_name="adapter").eval().to(self.torch_device)
        output_custom1 = peft_model_custom1(input)
        sd_custom1 = peft_model_custom1.state_dict()

        # custom name 2
        torch.manual_seed(0)
        base_model = model_cls().eval().to(self.torch_device)
        torch.manual_seed(0)
        peft_model_custom2 = (
            get_peft_model(base_model, config0, adapter_name="other-name").eval().to(self.torch_device)
        )
        output_custom2 = peft_model_custom2(input)
        sd_custom2 = peft_model_custom2.state_dict()

        assert len(sd_default) == len(sd_custom1) == len(sd_custom2)
        for key in sd_default:
            key1 = key.replace("default", "adapter")
            key2 = key.replace("default", "other-name")
            assert key1 in sd_custom1
            assert key2 in sd_custom2
        for k0, k1, k2 in zip(sd_default, sd_custom1, sd_custom2):
            assert torch.allclose(sd_default[k0], sd_custom1[k1])
            assert torch.allclose(sd_default[k0], sd_custom2[k2])

        assert not torch.allclose(output_base, output_default)
        assert not torch.allclose(output_base, output_custom1)
        assert not torch.allclose(output_base, output_custom2)
        assert torch.allclose(output_custom1, output_custom2)
        assert torch.allclose(output_default, output_custom1)

    def test_gpt2_dora_merge_and_unload(self):
        # see https://github.com/huggingface/peft/pull/1588#discussion_r1537914207
        with hub_online_once("gpt2"):
            model = AutoModelForCausalLM.from_pretrained("gpt2")
        config = LoraConfig(task_type="CAUSAL_LM", use_dora=True)
        model = get_peft_model(model, config)
        # should not raise an error
        model.merge_and_unload()

    def test_gpt2_dora_merge_and_unload_safe_merge(self):
        # see https://github.com/huggingface/peft/pull/1588#discussion_r1537914207
        with hub_online_once("gpt2"):
            model = AutoModelForCausalLM.from_pretrained("gpt2")
        config = LoraConfig(task_type="CAUSAL_LM", use_dora=True)
        model = get_peft_model(model, config)
        # should not raise an error
        model.merge_and_unload(safe_merge=True)

    def test_unload_adapter_multihead_attention(self):
        # MultiheadAttention has special logic for unloading, that logic is covered by this test
        self._test_unload_adapter(
            model_id="MHA",
            config_cls=LoraConfig,
            config_kwargs={"target_modules": ["mha"], "init_lora_weights": False},
        )

    def test_dora_save_and_load_remapping(self):
        # Here we test the refactor of DoRA which changed lora_magnitude_vector from a ParameterDict to a ModuleDict
        # with a DoraLayer instance. The old parameter is now the "weight" attribute of that layer. Since we want the
        # state_dict format not to change, we ensure that the ".weight" part of the key is removed.
        with hub_online_once("peft-internal-testing/opt-125m"):
            model = AutoModelForCausalLM.from_pretrained("peft-internal-testing/opt-125m")
        config = LoraConfig(task_type="CAUSAL_LM", use_dora=True)
        model = get_peft_model(model, config)
        state_dict = model.state_dict()

        # sanity check: state dict contains "lora_magnitude_vector.default.weight" keys
        assert any("lora_magnitude_vector.default.weight" in k for k in state_dict)

        # save the model, check the state dict
        # note: not using the context manager here because it fails on Windows CI for some reason
        tmp_dirname = tempfile.mkdtemp()
        try:
            model.save_pretrained(tmp_dirname)
            state_dict_adapter = safe_load_file(os.path.join(tmp_dirname, "adapter_model.safetensors"))
            # note that in the state dict, the "default" part of the key is removed
            assert not any("lora_magnitude_vector.weight" in k for k in state_dict_adapter)

            del model
            with hub_online_once("peft-internal-testing/opt-125m"):
                loaded = PeftModel.from_pretrained(
                    AutoModelForCausalLM.from_pretrained("peft-internal-testing/opt-125m"), tmp_dirname
                )
        finally:
            try:
                shutil.rmtree(tmp_dirname)
            except PermissionError:
                # windows error
                pass

        state_dict_loaded = loaded.state_dict()
        assert state_dict.keys() == state_dict_loaded.keys()
        for k in state_dict:
            assert torch.allclose(state_dict[k], state_dict_loaded[k])

    def test_gralora_and_hybrid_gralora_parameter_count(self):
        # Here we test the parameter count of GraLoRA is preserved
        # when rank r + hybrid_r is the same regardless of the value of gralora_k.
        model1 = MLP()
        config1 = GraloraConfig(target_modules=["lin0"], r=12, gralora_k=2, hybrid_r=0)
        model1 = get_peft_model(model1, config1)
        model2 = MLP()
        config2 = GraloraConfig(target_modules=["lin0"], r=10, gralora_k=2, hybrid_r=2)
        model2 = get_peft_model(model2, config2)
        model3 = MLP()
        config3 = GraloraConfig(target_modules=["lin0"], r=10, gralora_k=5, hybrid_r=2)
        model3 = get_peft_model(model3, config3)
        trainable_params1, all_params1 = model1.get_nb_trainable_parameters()
        trainable_params2, all_params2 = model2.get_nb_trainable_parameters()
        trainable_params3, all_params3 = model3.get_nb_trainable_parameters()
        assert trainable_params1 == trainable_params2 == trainable_params3
        assert all_params1 == all_params2 == all_params3

    @pytest.mark.parametrize("operation", ["named_modules", "state_dict", "_restore_weights"])
    def test_mha_parameter_identity_is_stable(self, operation):
        model = get_peft_model(ModelMha(), LoraConfig(target_modules=["mha"]))
        mha = model.base_model.model.mha
        base = mha.get_base_layer()
        in_proj_weight = base.in_proj_weight
        out_proj_weight = base.out_proj.get_base_layer().weight
        if operation == "named_modules":
            list(model.named_modules())
        elif operation == "state_dict":
            model.state_dict()
        else:
            mha._restore_weights()
        assert base.in_proj_weight is in_proj_weight
        assert base.out_proj.get_base_layer().weight is out_proj_weight

    @pytest.mark.parametrize("with_forward_call", [False, True])
    def test_mha_gradients_set_correctly(self, with_forward_call):
        # check for this bug: https://github.com/huggingface/peft/issues/761#issuecomment-1893804738
        base_model = ModelMha()
        config = LoraConfig(target_modules=["mha"])
        model = get_peft_model(base_model, config)
        model = model.to(self.torch_device)

        if with_forward_call:
            # after the merge-unmerge roundtrip happening in forward of lora MHA, the base weights should be set to
            # requires_grad=False
            inputs = self.prepare_inputs_for_testing()
            model(**inputs)

        assert model.base_model.model.mha.base_layer.out_proj.base_layer.weight.requires_grad is False
        assert model.base_model.model.mha.base_layer.in_proj_weight.requires_grad is False

        # _restore_weights used to ignore the gradient, this checks that it is indeed considered
        model.base_model.model.mha._restore_weights()
        assert model.base_model.model.mha.base_layer.out_proj.base_layer.weight.requires_grad is False
        assert model.base_model.model.mha.base_layer.in_proj_weight.requires_grad is False

        model.base_model.model.mha.base_layer.out_proj.base_layer.weight.requires_grad = True
        model.base_model.model.mha.base_layer.in_proj_weight.requires_grad = True
        assert model.base_model.model.mha.base_layer.out_proj.base_layer.weight.requires_grad is True
        assert model.base_model.model.mha.base_layer.in_proj_weight.requires_grad is True

        model.base_model.model.mha._restore_weights()
        assert model.base_model.model.mha.base_layer.out_proj.base_layer.weight.requires_grad is True
        assert model.base_model.model.mha.base_layer.in_proj_weight.requires_grad is True

    @pytest.mark.parametrize("merged", [False, True])
    def test_lora_mha_traversal_preserves_parameter_identity(self, merged):
        model = get_peft_model(ModelMha(), LoraConfig(target_modules=["mha"]))
        if merged:
            model.merge_adapter()
        model.state_dict()
        mha = model.base_model.model.mha.base_layer
        in_proj_weight = mha.in_proj_weight
        out_proj_weight = mha.out_proj.base_layer.weight

        model.state_dict()
        list(model.named_modules())

        assert mha.in_proj_weight is in_proj_weight
        assert mha.out_proj.base_layer.weight is out_proj_weight

    def test_mha_merge_applies_delta_weight_once(self):
        # check for this bug: https://github.com/huggingface/peft/pull/3774
        # The out_proj delta weight used to be applied twice when merging. Since forward of lora MHA merges the weights
        # too, checking that the outputs with and without merging are the same is not sufficient to detect this.
        base_model = ModelMha()
        config = LoraConfig(target_modules=["mha"], init_lora_weights=False)
        model = get_peft_model(base_model, config)
        model = model.to(self.torch_device)
        mha = model.base_model.model.mha.base_layer
        lora_mha = model.base_model.model.mha

        in_proj_expected = mha.in_proj_weight + lora_mha.get_delta_weight("default")
        out_proj_expected = mha.out_proj.base_layer.weight + mha.out_proj.get_delta_weight("default")
        model.merge_adapter()

        assert torch.allclose(mha.in_proj_weight, in_proj_expected)
        assert torch.allclose(mha.out_proj.base_layer.weight, out_proj_expected)

    @pytest.mark.parametrize(
        "peft_version, factor",
        [
            (None, 2),
            ("0.19.0.dev0", 2),
            ("0.21.0", 2),
            ("0.21.2", 2),
            ("0.21.3.dev0@abc123", 1),
            ("0.22.0.dev0@abc123", 1),
            ("0.22.0", 1),
        ],
    )
    def test_mha_load_adapter_from_older_peft_version(self, peft_version, factor, tmp_path):
        # Before PEFT 0.22.0, the out_proj delta weight of MHA was applied twice (#3774), so when loading such an
        # adapter, the out_proj lora_B is doubled to keep its outputs unchanged. Configs from before PEFT 0.18.0 have
        # no version. Dev versions after 0.21.0 come from main, which stays on 0.21.x dev versions after the fix, so
        # they are not adjusted.
        config = LoraConfig(target_modules=["mha"], init_lora_weights=False)
        model = get_peft_model(ModelMha(), config)
        model.save_pretrained(tmp_path / "old", save_embedding_layers=False)

        config_path = tmp_path / "old" / "adapter_config.json"
        config_dict = json.loads(config_path.read_text())
        if peft_version is None:
            del config_dict["peft_version"]
        else:
            config_dict["peft_version"] = peft_version
        config_path.write_text(json.dumps(config_dict))

        lora_B = model.base_model.model.mha.base_layer.out_proj.lora_B["default"].weight
        loaded = PeftModel.from_pretrained(ModelMha(), tmp_path / "old")
        lora_B_loaded = loaded.base_model.model.mha.base_layer.out_proj.lora_B["default"].weight
        assert torch.allclose(lora_B_loaded, factor * lora_B)

        # saving and loading the adapter again must not double the weight a second time
        loaded.save_pretrained(tmp_path / "new", save_embedding_layers=False)
        reloaded = PeftModel.from_pretrained(ModelMha(), tmp_path / "new")
        lora_B_reloaded = reloaded.base_model.model.mha.base_layer.out_proj.lora_B["default"].weight
        assert torch.allclose(lora_B_reloaded, lora_B_loaded)

    def test_monteclora_variational_loss_computation(self):
        config = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["lin0", "lin1"],
            monteclora_config=MontecloraConfig(num_samples=4),
        )
        model = get_peft_model(MLP(), config)
        model.train()

        input_data = torch.randn(2, 10)
        _ = model(input_data)

        sampler_count = sum(1 for module in model.modules() if isinstance(module, MontecloraSampler))
        variational_loss = model._get_monteclora_loss()

        assert sampler_count > 0, "No Monteclora samplers found for variational loss computation"
        assert variational_loss > 0, "Variational loss should be positive"
        assert not torch.isnan(variational_loss), "Variational loss contains NaN"

    def test_monteclora_variational_loss_computation_eval_mode(self):
        config = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["lin0", "lin1"],
            monteclora_config=MontecloraConfig(num_samples=4),
        )
        model = get_peft_model(MLP(), config)
        model.eval()

        input_data = torch.randn(2, 10)
        with torch.no_grad():
            _ = model(input_data)

        sampler_count = sum(1 for module in model.modules() if isinstance(module, MontecloraSampler))
        variational_loss = model._get_monteclora_loss()

        assert sampler_count > 0, "No Monteclora samplers found for variational loss computation"
        # In eval mode, `MontecloraSampler.get_variational_loss` returns (0.0, 0.0) for every sampler, so the
        # aggregated variational loss should be exactly zero.
        assert variational_loss == 0.0, "Variational loss should be 0 in eval mode"

    def test_pvera_reproducible(self):
        inputs = {"input_ids": torch.arange(10).view(-1, 1).to(self.torch_device)}
        config = PveraConfig(init_weights=False, sample_at_inference=True, generator_seed=0)
        base_model = AutoModelForCausalLM.from_pretrained("peft-internal-testing/tiny-random-OPTForCausalLM")
        torch.manual_seed(0)
        model = get_peft_model(base_model, config).to(self.torch_device)
        torch.manual_seed(1)
        output1 = model(**inputs).logits

        del model

        config = PveraConfig(init_weights=False, sample_at_inference=True, generator_seed=0)
        base_model = AutoModelForCausalLM.from_pretrained("peft-internal-testing/tiny-random-OPTForCausalLM")
        torch.manual_seed(0)
        model = get_peft_model(base_model, config).to(self.torch_device)
        torch.manual_seed(2)
        output2 = model(**inputs).logits

        assert (output1 == output2).all()

    def test_pvera_generator_is_per_adapter(self):
        # Each adapter gets its own generator, otherwise adding a second adapter would reset the sampling stream of
        # the first one.
        def get_config():
            return PveraConfig(
                r=8, init_weights=False, target_modules=["lin0"], sample_at_inference=True, generator_seed=0
            )

        model = get_peft_model(MLP(), get_config()).to(self.torch_device)
        model.eval()
        X = torch.randn(9, 10).to(self.torch_device)
        with torch.no_grad():
            model(X)  # ticks the state of the "default" generator forward

        state = model.base_model.model.lin0.pvera_generator["default"].get_state()
        model.add_adapter("other", get_config())

        generators = model.base_model.model.lin0.pvera_generator
        assert set(generators) == {"default", "other"}
        assert (generators["default"].get_state() == state).all()
        assert not (generators["other"].get_state() == state).all()

    def test_pvera_no_generator_seed_means_no_generator(self):
        config = PveraConfig(r=8, init_weights=False, target_modules=["lin0"], sample_at_inference=True)
        model = get_peft_model(MLP(), config).to(self.torch_device)

        assert model.base_model.model.lin0.pvera_generator["default"] is None

    @pytest.mark.parametrize(
        "model_cls, module_name",
        [(MLP, "lin0"), (ModelConv2D, "conv2d")],
    )
    @pytest.mark.parametrize("extra_kwargs", [{"lora_bias": True}, {"use_rslora": True}])
    def test_add_weighted_adapter_with_extra_parameters_identity(self, model_cls, module_name, extra_kwargs):
        # See #3761 and #3449. Combining a single adapter with weight 1.0 has to reproduce that adapter. The bias of
        # lora_B contributes bias * scaling to the output and was never combined, and with use_rslora the combined
        # adapter inherited the flag and ended up scaled by sqrt(r) rather than 1.
        # (With a single source adapter, add_weighted_adapter always resolves combination_type to "linear".)
        torch.manual_seed(0)

        model = model_cls().to(self.torch_device).eval()
        X = self.prepare_inputs_for_testing()
        config = LoraConfig(r=8, lora_alpha=16, target_modules=[module_name], init_lora_weights=False, **extra_kwargs)
        peft_model = get_peft_model(model, config, adapter_name="source").eval()

        peft_model.set_adapter("source")
        source_output = peft_model(**X)

        peft_model.add_weighted_adapter(adapters=["source"], weights=[1.0], adapter_name="combined")
        peft_model.set_adapter("combined")
        assert torch.allclose(peft_model(**X), source_output, atol=1e-4)

    @pytest.mark.parametrize(
        "extra_kwargs",
        [{"use_dora": True}, {"kasa_config": KasaConfig(), "r": 4}],
    )
    def test_add_weighted_adapter_rejects_variants_with_extra_state(self, extra_kwargs):
        # See #3761
        # DoRA and KaSA learn state besides lora_A and lora_B, the magnitude vector and lora_diag. There is no
        # defined way to combine it, and add_weighted_adapter never did, so the result silently differed from its
        # sources. The check is on the config, so one model type is enough.
        torch.manual_seed(0)

        model = MLP().to(self.torch_device)
        config = LoraConfig(target_modules=["lin0"], init_lora_weights=False, **extra_kwargs)
        peft_model = get_peft_model(model, config, adapter_name="source")

        with pytest.raises(ValueError, match="add_weighted_adapter does not support"):
            peft_model.add_weighted_adapter(adapters=["source"], weights=[1.0], adapter_name="combined")

    def test_add_weighted_adapter_rejects_lora_bias_with_embedding(self):
        # See #3761. The combined adapter needs lora_bias whenever a source has it, but an embedding rejects
        # lora_bias, so the two cannot be combined and the conflict is reported instead of dropping the bias.
        torch.manual_seed(0)

        model = ModelEmbConv1D().to(self.torch_device)
        emb_config = LoraConfig(target_modules=["emb"], init_lora_weights=False)
        bias_config = LoraConfig(target_modules=["lin0"], init_lora_weights=False, lora_bias=True)
        peft_model = get_peft_model(model, emb_config, adapter_name="emb0")
        peft_model.add_adapter("bias0", bias_config)
        peft_model.add_adapter("emb1", emb_config)
        peft_model.add_adapter("bias1", bias_config)

        msg = (
            "add_weighted_adapter does not support lora_bias combined with nn.Embedding targeting: adapters "
            "['bias0', 'bias1'] use lora_bias=True while adapters ['emb0', 'emb1'] target an nn.Embedding"
        )
        with pytest.raises(ValueError, match=re.escape(msg)):
            peft_model.add_weighted_adapter(
                adapters=["emb0", "bias0", "emb1", "bias1"], weights=[1.0] * 4, adapter_name="combined"
            )

    @pytest.mark.parametrize("lora_bias", [False, True])
    @pytest.mark.parametrize("num_adapters", [2, 3])
    def test_add_weighted_adapter_cat_matches_merging_the_sources(self, num_adapters, lora_bias):
        # See #3761. combination_type="cat" concatenates the sources along the rank dimension, so lora_B @ lora_A
        # comes out as the sum of the individual deltas and the combined adapter has to match the sources merged
        # into the base weights one after the other. The other combination types only approximate that sum.
        torch.manual_seed(0)

        X = self.prepare_inputs_for_testing()
        adapters = [f"source{i}" for i in range(num_adapters)]
        config = LoraConfig(r=8, lora_alpha=16, target_modules=["lin0"], init_lora_weights=False, lora_bias=lora_bias)
        peft_model = get_peft_model(MLP().to(self.torch_device), config, adapter_name=adapters[0])
        for adapter in adapters[1:]:
            peft_model.add_adapter(adapter, config)
        peft_model.eval()

        merged_model = copy.deepcopy(peft_model)
        merged_model.base_model.set_adapter(adapters)
        merged_model.base_model.merge_adapter(adapter_names=adapters)
        merged_output = merged_model(**X)

        peft_model.add_weighted_adapter(
            adapters=adapters, weights=[1.0] * num_adapters, adapter_name="combined", combination_type="cat"
        )
        peft_model.set_adapter("combined")
        assert torch.allclose(peft_model(**X), merged_output, atol=1e-4, rtol=1e-4)


class TestMultiRankAdapter:
    """Tests related to multirank LoRA adapters"""

    def test_multirank(self):
        config_1 = LoraConfig(
            r=8,
            lora_alpha=8,
            init_lora_weights=False,
            target_modules=["lin0", "lin1"],
        )
        config_2 = LoraConfig(
            r=8,
            lora_alpha=8,
            init_lora_weights=False,
            target_modules=["lin0", "lin1"],
            rank_pattern={"lin0": 4},
            alpha_pattern={"lin0": 4},
        )

        # Add first adapter
        model = get_peft_model(MLP(), config_1, adapter_name="first")

        # Add second adapter
        model.add_adapter("second", config_2)

        # Extract current and expected ranks
        rank_current = model.lin0.lora_A["second"].weight.shape[0]
        rank_expected = config_2.rank_pattern["lin0"]

        assert rank_current == rank_expected, f"Rank {rank_current} is not equal to expected {rank_expected}"

    def test_multirank_2(self):
        rank_pattern = {}
        alpha_pattern = {}
        r = 4
        lora_alpha = 8

        for i in range(10):
            rank = 64 // (i + 1)
            for j in range(2):
                rank_pattern[f"layers.{i}.lin{j}"] = rank
                alpha_pattern[f"layers.{i}.lin{j}"] = 2 * rank

        config = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            init_lora_weights=False,
            target_modules=["lin0", "lin1"],
            rank_pattern=rank_pattern,
            alpha_pattern=alpha_pattern,
        )

        # Add first adapter
        model = get_peft_model(DeepMLP(), config, adapter_name="first")

        # Add second adapter
        model.add_adapter("second", config)

        for adapter in ["first", "second"]:
            for key, module in model.base_model.model.named_modules():
                if isinstance(module, BaseTunerLayer):
                    rank_expected = rank_pattern.get(key, r)
                    rank_current = module.lora_A[adapter].weight.shape[0]
                    assert rank_current == rank_expected, (
                        f"Rank {rank_current} is not equal to expected {rank_expected}"
                    )


class TestLayerRepr:
    """Tests related to the repr of adapted models"""

    def test_repr_lora_linear(self):
        config = LoraConfig(target_modules=["lin0"])
        model = get_peft_model(MLP(), config)
        print_output = repr(model.model.lin0)
        assert print_output.startswith("lora.Linear")
        assert "in_features=10" in print_output
        assert "out_features=20" in print_output
        assert "lora_A" in print_output
        assert "lora_B" in print_output
        assert "default" in print_output

    def test_repr_lora_embedding(self):
        config = LoraConfig(target_modules=["emb"])
        model = get_peft_model(ModelEmbConv1D(), config)
        print_output = repr(model.model.emb)
        assert print_output.startswith("lora.Embedding")
        assert "100, 5" in print_output
        assert "lora_embedding_A" in print_output
        assert "lora_embedding_B" in print_output
        assert "default" in print_output

    def test_repr_lora_conv1d(self):
        config = LoraConfig(target_modules=["conv1d"])
        model = get_peft_model(ModelEmbConv1D(), config)
        print_output = repr(model.model.conv1d)
        assert print_output.startswith("lora.Linear")
        assert "in_features=5" in print_output
        assert "out_features=1" in print_output
        assert "lora_A" in print_output
        assert "lora_B" in print_output
        assert "default" in print_output

    def test_repr_lora_conv2d(self):
        config = LoraConfig(target_modules=["conv2d"])
        model = get_peft_model(ModelConv2D(), config)
        print_output = repr(model.model.conv2d)
        assert print_output.startswith("lora.Conv2d")
        assert "5, 10" in print_output
        assert "kernel_size=(3, 3)" in print_output
        assert "stride=(1, 1)" in print_output
        assert "lora_A" in print_output
        assert "lora_B" in print_output
        assert "default" in print_output

    def test_repr_lora_paramwrapper(self):
        config = LoraConfig(target_parameters=["lin0.weight"])
        model = get_peft_model(MLP(), config)
        print_output = repr(model.model.lin0)
        assert print_output.startswith("lora.ParamWrapper")
        # important: targeted parameter should be contained:
        assert "parameter_name='weight'" in print_output
        assert "in_features=10" in print_output
        assert "out_features=20" in print_output
        assert "lora_A" in print_output
        assert "lora_B" in print_output
        assert "default" in print_output


class TestMultipleActiveAdapters(PeftCommonTester):
    """
    A test class to test the functionality of multiple active adapters.

    This is not specifically tied to custom models, it's just easy to test here and testing it on all types of models
    would be overkill.
    """

    torch_device = infer_device()

    def prepare_inputs_for_testing(self):
        X = torch.arange(90).view(9, 10).to(self.torch_device)
        return {"X": X}

    def set_multiple_active_adapters(self, model, adapter_names):
        for module in model.modules():
            if isinstance(module, (BaseTunerLayer, AuxiliaryTrainingWrapper)):
                module.set_adapter(adapter_names)
        model.base_model.active_adapter = adapter_names

    def resolve_model_cls(self, tuner_method):
        if tuner_method == "lora+trainable_tokens":
            # for this method we need an Embedding layer to target
            return ModelEmbConv1D()
        if tuner_method == "ia3":
            return MLP(bias=False)
        return MLP(bias=True)

    @pytest.mark.parametrize("adapter_name", [["test-adapter"], ("test-adapter",), None])
    def test_peft_model_multi_adapter_raises(self, adapter_name):
        # Regression test for https://github.com/huggingface/peft/issues/3723
        config = LoraConfig(target_modules=["lin0"])
        model = get_peft_model(MLP(), config, adapter_name="test-adapter")
        msg = (
            "PeftModel.set_adapter only supports a single adapter name as a string. "
            "To activate multiple adapters, use model.base_model.set_adapter(adapter_names) "
            "if the PEFT method supports it."
        )
        with pytest.raises(TypeError, match=re.escape(msg)):
            model.set_adapter(adapter_name)
        assert model.active_adapter == "test-adapter"

    @pytest.mark.parametrize(
        "test_name, tuner_method, config_cls, config_kwargs_1, config_kwargs_2", MULTIPLE_ACTIVE_ADAPTERS_TEST_CASES
    )
    def test_multiple_active_adapters_forward(
        self, test_name, tuner_method, config_cls, config_kwargs_1, config_kwargs_2
    ):
        _skip_tests_with_multiple_adapters_with_target_parameters(config_cls, config_kwargs_2)

        torch.manual_seed(0)

        model = self.resolve_model_cls(tuner_method)
        model = model.to(self.torch_device).eval()

        X = self.prepare_inputs_for_testing()

        config_1 = config_cls(**config_kwargs_1)
        config_2 = config_cls(**config_kwargs_2)

        peft_model = get_peft_model(model, config_1, adapter_name="adapter_1")
        peft_model.add_adapter("adapter_2", config_2)

        # the assumption that the output of the combined output of two adapters is != to the output of one
        # adapter is not true for unmodified trainable tokens as they just mimic the existing embedding matrix.
        # therefore, we modify the weights so that the adapter weights differs from the embedding weights.
        #
        # We do it this way because we have no way to pass something like `init_weights=False` to the token adapter.
        if "trainable_tokens" in tuner_method:
            peft_model.emb.token_adapter.trainable_tokens_delta["adapter_1"].data = torch.rand_like(
                peft_model.emb.token_adapter.trainable_tokens_delta["adapter_1"].data
            )
            peft_model.emb.token_adapter.trainable_tokens_delta["adapter_2"].data = torch.rand_like(
                peft_model.emb.token_adapter.trainable_tokens_delta["adapter_2"].data
            )

        # set adapter_1
        peft_model.set_adapter("adapter_1")
        adapter_1_output = peft_model(**X)

        # set adapter_2
        peft_model.set_adapter("adapter_2")
        adapter_2_output = peft_model(**X)

        # set ["adapter_1", "adapter_2"]
        self.set_multiple_active_adapters(peft_model, ["adapter_1", "adapter_2"])
        combined_output = peft_model(**X)

        assert not torch.allclose(adapter_1_output, adapter_2_output, atol=1e-5)
        assert not torch.allclose(adapter_1_output, combined_output, atol=1e-5)
        assert not torch.allclose(adapter_2_output, combined_output, atol=1e-5)

        if (tuner_method == "lora") and not (config_1.target_parameters or config_2.target_parameters):
            # Create a weighted adapter combining both adapters and check that its output is same as setting multiple
            # active adapters. `target_parameters` is not supported.
            peft_model.add_weighted_adapter(
                ["adapter_1", "adapter_2"], [1.0, 1.0], "new_combined_adapter", combination_type="cat"
            )
            peft_model.set_adapter("new_combined_adapter")
            new_combined_output = peft_model(**X)
            assert torch.allclose(new_combined_output, combined_output, atol=1e-5)

    @pytest.mark.parametrize(
        "test_name, tuner_method, config_cls, config_kwargs_1, config_kwargs_2", MULTIPLE_ACTIVE_ADAPTERS_TEST_CASES
    )
    def test_multiple_active_adapters_merge_and_unmerge(
        self, test_name, tuner_method, config_cls, config_kwargs_1, config_kwargs_2
    ):
        _skip_if_merging_not_supported(test_name, config_cls, config_kwargs_1)
        _skip_tests_with_multiple_adapters_with_target_parameters(config_cls, config_kwargs_2)

        config_1 = config_cls(**config_kwargs_1)
        config_2 = config_cls(**config_kwargs_2)

        torch.manual_seed(0)

        model = self.resolve_model_cls(tuner_method)
        model = model.to(self.torch_device).eval()

        X = self.prepare_inputs_for_testing()
        base_output = model(**X)

        peft_model = get_peft_model(model, config_1, adapter_name="adapter_1").eval()
        peft_model.add_adapter("adapter_2", config_2)

        # set ["adapter_1", "adapter_2"]
        self.set_multiple_active_adapters(peft_model, ["adapter_1", "adapter_2"])
        combined_output = peft_model(**X)

        peft_model.merge_adapter()
        merged_combined_output = peft_model(**X)
        assert torch.allclose(merged_combined_output, combined_output, atol=1e-4)

        peft_model.unmerge_adapter()

        with peft_model.disable_adapter():
            disabled_adapter_output = peft_model(**X)

        assert torch.allclose(disabled_adapter_output, base_output, atol=1e-4)

    def test_merge_with_parametrized_weight_in_layer_of_other_adapter(self):
        # Only the layers that an adapter is merged into are checked for parametrized tensors, so a parametrized weight
        # in a layer that only has another adapter must not prevent merging.
        torch.manual_seed(0)
        model = get_peft_model(MLP(), LoraConfig(target_modules=["lin0"], init_lora_weights=False), "adapter0")
        model.add_adapter("adapter1", LoraConfig(target_modules=["lin1"], init_lora_weights=False))
        torch.nn.utils.parametrizations.weight_norm(model.base_model.model.lin1.get_base_layer())

        model.merge_adapter(adapter_names=["adapter0"])  # must not raise
        assert model.base_model.model.lin0.merged
        with pytest.raises(ValueError, match=r"`lin1\.base_layer\.weight`"):
            model.merge_adapter(adapter_names=["adapter1"])

    @pytest.mark.parametrize(
        "test_name, tuner_method, config_cls, config_kwargs_1, config_kwargs_2", MULTIPLE_ACTIVE_ADAPTERS_TEST_CASES
    )
    def test_active_and_merged_adapters(self, test_name, tuner_method, config_cls, config_kwargs_1, config_kwargs_2):
        _skip_if_merging_not_supported(test_name, config_cls, config_kwargs_1)
        _skip_tests_with_multiple_adapters_with_target_parameters(config_cls, config_kwargs_2)
        if config_kwargs_1.get("trainable_token_indices"):
            pytest.skip("TrainableTokensWrapper only supports one active adapter through the model selection API")

        torch.manual_seed(0)
        model = self.resolve_model_cls(tuner_method).to(self.torch_device).eval()
        config1 = config_cls(**set_init_weights_false(config_cls, config_kwargs_1))
        config2 = config_cls(**set_init_weights_false(config_cls, config_kwargs_2))
        model = get_peft_model(model, config1, adapter_name="adapter_1")
        model.add_adapter("adapter_2", config2)
        self._test_active_and_merged_adapters(model.eval(), self.prepare_inputs_for_testing())

    @pytest.mark.parametrize(
        "config",
        [
            pytest.param(OFTConfig(target_modules=["lin1"], r=2, oft_block_size=0, init_weights=False), id="oft"),
            pytest.param(HRAConfig(target_modules=["lin1"], r=2, init_weights=False), id="hra"),
            pytest.param(BOFTConfig(target_modules=["lin1"], boft_block_size=4, init_weights=False), id="boft"),
        ],
    )
    def test_non_commutative_merge_order(self, config):
        # Some PEFT methods are not commutative, the order of active/merged adapters changes the output
        torch.manual_seed(0)
        model = get_peft_model(MLP().to(self.torch_device), config, adapter_name="adapter_1")
        model.add_adapter("adapter_2", copy.deepcopy(config))
        model.eval()
        inputs = torch.randn(2, 10, device=self.torch_device)

        model.base_model.set_adapter(["adapter_1", "adapter_2"])
        with torch.inference_mode():
            output12 = model(inputs)
        model.base_model.set_adapter(["adapter_2", "adapter_1"])
        with torch.inference_mode():
            output21 = model(inputs)
        assert not torch.allclose(output12, output21, atol=1e-4, rtol=1e-4)

        model.merge_adapter()
        assert torch.allclose(model(inputs), output21, atol=1e-4, rtol=1e-4)
        # set_adapter unmerges
        model.base_model.set_adapter(["adapter_1", "adapter_2"])
        model.merge_adapter()
        assert torch.allclose(model(inputs), output12, atol=1e-4, rtol=1e-4)

        # merge_and_unload ignores what is currently merged and follows the passed adapter_names
        exported = model.merge_and_unload(adapter_names=["adapter_2", "adapter_1"])
        assert torch.allclose(exported(inputs), output21, atol=1e-4, rtol=1e-4)

    def test_oft_merge_multiple_active_adapters_matches_forward(self):
        # OFT rotations compose in the opposite order on the weight than on the input, so merging
        # multiple adapters must reverse their order.
        torch.manual_seed(0)
        model = MLP().to(self.torch_device).eval()
        X = self.prepare_inputs_for_testing()

        def config():
            return OFTConfig(target_modules=["lin0"], r=2, oft_block_size=0, init_weights=False)

        peft_model = get_peft_model(model, config(), adapter_name="adapter_1").eval()
        peft_model.add_adapter("adapter_2", config())
        self.set_multiple_active_adapters(peft_model, ["adapter_1", "adapter_2"])

        with torch.inference_mode():
            expected = peft_model(**X)

        peft_model.merge_adapter()
        with torch.inference_mode():
            assert torch.allclose(peft_model(**X), expected, atol=1e-4)

        peft_model.unmerge_adapter()
        with torch.inference_mode():
            assert torch.allclose(peft_model(**X), expected, atol=1e-4)

        merged_model = peft_model.merge_and_unload()
        with torch.inference_mode():
            assert torch.allclose(merged_model(**X), expected, atol=1e-4)

    @pytest.mark.parametrize(
        "test_name, tuner_method, config_cls, config_kwargs_1, config_kwargs_2", MULTIPLE_ACTIVE_ADAPTERS_TEST_CASES
    )
    def test_merge_layers_multi(self, test_name, tuner_method, config_cls, config_kwargs_1, config_kwargs_2):
        _skip_if_merging_not_supported(test_name, config_cls, config_kwargs_1)
        _skip_tests_with_multiple_adapters_with_target_parameters(config_cls, config_kwargs_2)

        torch.manual_seed(0)

        model = self.resolve_model_cls(tuner_method)
        model = model.to(self.torch_device).eval()

        config_1 = config_cls(**config_kwargs_1)
        config_2 = config_cls(**config_kwargs_2)

        model = get_peft_model(model, config_1)

        # the assumption that the output of the combined output of two adapters is != to the output of one
        # adapter is not true for unmodified trainable tokens as they just mimic the existing embedding matrix.
        # therefore, we modify the weights so that the adapter weights differs from the embedding weights. in this
        # case we even use 20*rand to be very distinct to adapter 2 since we're comparing outputs and not embeddings
        # with rather high tolerance values. this is also the reason why `init_weights` is not sufficient here and
        # when using `<peft method>.trainable_token_indices` we do not have the utility of `init_weights` anyway.
        if "trainable_tokens" in tuner_method:
            model.emb.token_adapter.trainable_tokens_delta["default"].data = 20 * torch.rand_like(
                model.emb.token_adapter.trainable_tokens_delta["default"].data
            )

        dummy_input = self.prepare_inputs_for_testing()
        model.eval()

        with torch.inference_mode():
            outputs_adapter_1 = model(**dummy_input)

        model.add_adapter("adapter-2", config_2)
        model.set_adapter("adapter-2")

        # same as above but for adapter 2
        if "trainable_tokens" in tuner_method:
            model.emb.token_adapter.trainable_tokens_delta["adapter-2"].data = 2 * torch.rand_like(
                model.emb.token_adapter.trainable_tokens_delta["adapter-2"].data
            )

        model.eval()

        with torch.inference_mode():
            outputs_adapter_2 = model(**dummy_input)

        assert not torch.allclose(outputs_adapter_1, outputs_adapter_2, atol=1e-3, rtol=1e-3)

        model.set_adapter("default")

        with torch.inference_mode():
            outputs_adapter_1_after_set = model(**dummy_input)

        assert torch.allclose(outputs_adapter_1_after_set, outputs_adapter_1, atol=1e-3, rtol=1e-3)

        model_copy = copy.deepcopy(model)
        model_copy_2 = copy.deepcopy(model)
        model_merged_all = model.merge_and_unload(adapter_names=["adapter-2", "default"])

        with torch.inference_mode():
            outputs_merged_all = model_merged_all(**dummy_input)

        assert not torch.allclose(outputs_merged_all, outputs_adapter_2, atol=1e-3, rtol=1e-3)
        assert not torch.allclose(outputs_merged_all, outputs_adapter_1, atol=1e-3, rtol=1e-3)

        model_merged_adapter_2 = model_copy.merge_and_unload(adapter_names=["adapter-2"])

        with torch.inference_mode():
            outputs_merged_adapter_2 = model_merged_adapter_2(**dummy_input)

        assert torch.allclose(outputs_merged_adapter_2, outputs_adapter_2, atol=1e-3, rtol=1e-3)

        model_merged_adapter_default = model_copy_2.merge_and_unload(adapter_names=["default"])

        with torch.inference_mode():
            outputs_merged_adapter_default = model_merged_adapter_default(**dummy_input)

        assert torch.allclose(outputs_merged_adapter_default, outputs_adapter_1, atol=1e-3, rtol=1e-3)

    @pytest.mark.parametrize(
        "test_name, tuner_method, config_cls, config_kwargs_1, config_kwargs_2", MULTIPLE_ACTIVE_ADAPTERS_TEST_CASES
    )
    def test_sequential_merge_matches_batch_merge(
        self, test_name, tuner_method, config_cls, config_kwargs_1, config_kwargs_2
    ):
        # Test that merging adapter_1, then adapter_2 gives the same result as merging them both in one call. Note that
        # sequential merging is not possible through `merge_adapter` (the 'public' API) since PEFT v1.0, as we only
        # allow merging no adapters or exactly the merged adapters. The only exception is if the layers targeted for
        # merging never share the same adapter, e.g. adapter_1 only applying to layer 1 and adapter_2 only applying to
        # layer 2.
        _skip_if_merging_not_supported(test_name, config_cls, config_kwargs_1)
        _skip_tests_with_multiple_adapters_with_target_parameters(config_cls, config_kwargs_2)
        if tuner_method == "deft":
            config_kwargs_1 = {**config_kwargs_1, "decomposition_method": "relu"}
            config_kwargs_2 = {**config_kwargs_2, "decomposition_method": "relu"}

        torch.manual_seed(0)
        model = self.resolve_model_cls(tuner_method).to(self.torch_device).eval()
        config_1 = config_cls(**config_kwargs_1)
        config_2 = config_cls(**config_kwargs_2)
        model = get_peft_model(model, config_1, adapter_name="adapter_1").eval()
        model.add_adapter("adapter_2", config_2)
        self.set_multiple_active_adapters(model, ["adapter_1", "adapter_2"])
        sequential_model = copy.deepcopy(model)
        X = self.prepare_inputs_for_testing()

        # Overlapping adapters must be merged together; only disjoint target layers permit sequential merges.
        if any(
            isinstance(layer, BaseTunerLayer)
            and {"adapter_1", "adapter_2"}.issubset(layer._all_available_adapter_names())
            for layer in model.modules()
        ):
            with pytest.raises(ValueError, match="Cannot partially merge active adapters"):
                sequential_model.merge_adapter(["adapter_1"])
            return

        model.merge_adapter(["adapter_1", "adapter_2"])
        batch_output = model(**X)

        sequential_model.merge_adapter(["adapter_1"])
        sequential_model.merge_adapter(["adapter_2"])
        sequential_output = sequential_model(**X)

        assert torch.allclose(sequential_output, batch_output, atol=1e-3, rtol=1e-3)

    @pytest.mark.parametrize(
        "test_name, tuner_method, config_cls, config_kwargs_1, config_kwargs_2", MULTIPLE_ACTIVE_ADAPTERS_TEST_CASES
    )
    def test_unmerge_after_sequential_merge_restores_base(
        self, test_name, tuner_method, config_cls, config_kwargs_1, config_kwargs_2
    ):
        _skip_if_merging_not_supported(test_name, config_cls, config_kwargs_1)
        _skip_tests_with_multiple_adapters_with_target_parameters(config_cls, config_kwargs_2)
        if tuner_method == "deft":
            config_kwargs_1 = {**config_kwargs_1, "decomposition_method": "relu"}
            config_kwargs_2 = {**config_kwargs_2, "decomposition_method": "relu"}

        torch.manual_seed(0)
        model = self.resolve_model_cls(tuner_method).to(self.torch_device).eval()
        X = self.prepare_inputs_for_testing()
        base_output = model(**X)
        config_1 = config_cls(**config_kwargs_1)
        config_2 = config_cls(**config_kwargs_2)
        model = get_peft_model(model, config_1, adapter_name="adapter_1").eval()
        model.add_adapter("adapter_2", config_2)
        self.set_multiple_active_adapters(model, ["adapter_1", "adapter_2"])

        if any(
            isinstance(layer, BaseTunerLayer)
            and {"adapter_1", "adapter_2"}.issubset(layer._all_available_adapter_names())
            for layer in model.modules()
        ):
            model.merge_adapter()
        else:
            model.merge_adapter(["adapter_1"])
            model.merge_adapter(["adapter_2"])
        model.unmerge_adapter()

        with model.disable_adapter():
            unmerged_output = model(**X)

        assert torch.allclose(unmerged_output, base_output, atol=1e-3, rtol=1e-3)

    @pytest.mark.parametrize(
        "model_cls, module_name",
        [(MLP, "lin0"), (ModelEmbConv1D, "emb"), (ModelConv2D, "conv2d")],
    )
    @pytest.mark.parametrize("safe_merge", [False, True])
    def test_multiple_active_dora_adapters_merge_matches_forward(self, model_cls, module_name, safe_merge):
        # DoRA normalizes by the norm of the unmerged base weight. Adapters are merged one after another, so from the
        # second adapter on, the weight being merged into already holds the previously merged ones; taking the norm
        # from it makes the merged model differ from the unmerged forward pass. The adapters have to share a target
        # module for this to show up.
        torch.manual_seed(0)

        model = model_cls().to(self.torch_device).eval()
        X = self.prepare_inputs_for_testing()
        base_output = model(**X)

        def config():
            return LoraConfig(target_modules=[module_name], init_lora_weights=False, use_dora=True)

        peft_model = get_peft_model(model, config(), adapter_name="adapter_0").eval()
        adapters = ["adapter_0"]
        for i in range(1, 3):
            peft_model.add_adapter(f"adapter_{i}", config())
            adapters.append(f"adapter_{i}")

        self.set_multiple_active_adapters(peft_model, adapters)
        combined_output = peft_model(**X)

        peft_model.merge_adapter(safe_merge=safe_merge)
        assert torch.allclose(peft_model(**X), combined_output, atol=1e-4)

        peft_model.unmerge_adapter()
        assert torch.allclose(peft_model(**X), combined_output, atol=1e-4)

        with peft_model.disable_adapter():
            assert torch.allclose(peft_model(**X), base_output, atol=1e-4)

    @pytest.mark.parametrize(
        "model_cls, module_name",
        [(MLP, "lin0"), (ModelEmbConv1D, "emb"), (ModelConv2D, "conv2d")],
    )
    @pytest.mark.parametrize("safe_merge", [False, True])
    def test_plain_lora_and_dora_adapters_merge_matches_forward(self, model_cls, module_name, safe_merge):
        # A plain LoRA adapter merges into the base weight in place, so the DoRA adapters that follow have to work on
        # a copy of the unmerged weight, not on the weight itself.
        torch.manual_seed(0)

        model = model_cls().to(self.torch_device).eval()
        X = self.prepare_inputs_for_testing()
        base_output = model(**X)

        def config(use_dora):
            return LoraConfig(target_modules=[module_name], init_lora_weights=False, use_dora=use_dora)

        peft_model = get_peft_model(model, config(use_dora=False), adapter_name="adapter_0").eval()
        peft_model.add_adapter("adapter_1", config(use_dora=True))
        peft_model.add_adapter("adapter_2", config(use_dora=True))
        adapters = ["adapter_0", "adapter_1", "adapter_2"]

        self.set_multiple_active_adapters(peft_model, adapters)
        combined_output = peft_model(**X)

        peft_model.merge_adapter(safe_merge=safe_merge)
        assert torch.allclose(peft_model(**X), combined_output, atol=1e-4)

        peft_model.unmerge_adapter()
        assert torch.allclose(peft_model(**X), combined_output, atol=1e-4)

        with peft_model.disable_adapter():
            assert torch.allclose(peft_model(**X), base_output, atol=1e-4)

    @pytest.mark.parametrize(
        "model_cls, module_name",
        [(MLP, "lin0"), (ModelEmbConv1D, "emb"), (ModelConv2D, "conv2d")],
    )
    def test_multiple_active_dora_adapters_safe_and_unsafe_merge_agree(self, model_cls, module_name):
        # Taking the already merged adapters out of the base weight and putting them back rebuilds that weight, and it
        # is the rebuilt one that ends up in the layer. The safe path has to carry on from it as well, otherwise the
        # two paths merge into different weights.
        def merged_weight(safe_merge):
            torch.manual_seed(0)
            model = model_cls().to(self.torch_device).eval()

            def config():
                return LoraConfig(target_modules=[module_name], init_lora_weights=False, use_dora=True)

            peft_model = get_peft_model(model, config(), adapter_name="adapter_0").eval()
            adapters = ["adapter_0"]
            for i in range(1, 3):
                peft_model.add_adapter(f"adapter_{i}", config())
                adapters.append(f"adapter_{i}")

            self.set_multiple_active_adapters(peft_model, adapters)
            peft_model.merge_adapter(safe_merge=safe_merge)
            return peft_model.base_model.model.get_submodule(module_name).get_base_layer().weight.data.clone()

        assert torch.equal(merged_weight(safe_merge=True), merged_weight(safe_merge=False))

    @pytest.mark.parametrize(
        "test_name, tuner_method, config_cls, config_kwargs_1, config_kwargs_2", MULTIPLE_ACTIVE_ADAPTERS_TEST_CASES
    )
    def test_delete_active_adapter_keeps_remaining_adapter_active(
        self, test_name, tuner_method, config_cls, config_kwargs_1, config_kwargs_2
    ):
        # See #4174. For disjoint targets, ensure that deleting the active adapter doesn't leave the layer in a broken
        # state.
        _skip_tests_with_multiple_adapters_with_target_parameters(config_cls, config_kwargs_2)

        model = self.resolve_model_cls(tuner_method).to(self.torch_device)
        model = get_peft_model(model, config_cls(**config_kwargs_1), adapter_name="adapter_1")
        model.add_adapter("adapter_2", config_cls(**config_kwargs_2))
        model.eval()
        inputs = self.prepare_inputs_for_testing()

        model.set_adapter("adapter_2")
        with torch.inference_mode():
            expected = model(**inputs)

        model.set_adapter("adapter_1")
        model.delete_adapter("adapter_1")

        assert list(model.peft_config) == ["adapter_2"]
        assert model.active_adapter == "adapter_2"
        assert model.active_adapters == ["adapter_2"]
        with torch.inference_mode():
            torch.testing.assert_close(model(**inputs), expected)


class MLP_2x_same_shape(nn.Module):
    """Simple MLP with two layers of the same shape to test multiple adapters targeting same shape layers."""

    def __init__(self, bias=True):
        super().__init__()
        self.relu = nn.ReLU()
        self.lin0 = nn.Linear(10, 20, bias=bias)
        self.lin1 = nn.Linear(20, 20, bias=bias)  # lin1 and lin2 have same shape
        self.lin2 = nn.Linear(20, 20, bias=bias)
        self.lin3 = nn.Linear(20, 2, bias=bias)
        self.sm = nn.LogSoftmax(dim=-1)

    def forward(self, X):
        X = X.float()
        X = self.lin0(X)
        X = self.relu(X)
        X = self.lin1(X)
        X = self.relu(X)
        X = self.lin2(X)
        X = self.relu(X)
        X = self.lin3(X)
        X = self.sm(X)
        return X


class TestRequiresGrad:
    """Test that requires_grad is set correctly in specific circumstances

    # See issue #899.

    This is not specifically tied to custom models, it's just easy to test here and testing it on all types of models
    would be overkill.

    """

    transformers_class = MockTransformerWrapper

    def check_requires_grad(self, model, *params_expected: str):
        # Check that only the given parameters have requires_grad=True, and all others have requires_grad=False.
        # Calling without arguments besides the model means that all parameters should have requires_grad=False.
        params_with_requires_grad = [name for name, param in model.named_parameters() if param.requires_grad]
        diff = set(params_expected).symmetric_difference(set(params_with_requires_grad))
        msg = f"Expected {params_expected} to require gradients, got {params_with_requires_grad}"
        assert len(diff) == 0, msg

    @staticmethod
    def get_adapter_submodules(model, adapter_name):
        adapter_submodules = []
        for tuner_layer in model.modules():
            if not isinstance(tuner_layer, BaseTunerLayer):
                continue
            for name, module_dict in tuner_layer.named_children():
                if name == "base_layer":
                    continue
                if isinstance(module_dict, nn.ModuleDict) and adapter_name in module_dict:
                    adapter_submodules.extend(module_dict[adapter_name].modules())
        return adapter_submodules

    def test_requires_grad_modules_to_save_default(self):
        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        peft_model = get_peft_model(MLP(), config)

        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.modules_to_save.default.weight",
            "base_model.model.lin1.modules_to_save.default.bias",
            "base_model.model.lin0.lora_A.default.weight",
            "base_model.model.lin0.lora_B.default.weight",
        )

    def test_requires_grad_modules_to_save_disabling(self):
        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        peft_model = get_peft_model(MLP(), config)

        # no layer should have requires_grad
        peft_model.disable_adapter_layers()
        self.check_requires_grad(peft_model)

        # when re-enabling the adapter, the original module's grad should be disabled and vice versa
        peft_model.enable_adapter_layers()
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.modules_to_save.default.weight",
            "base_model.model.lin1.modules_to_save.default.bias",
            "base_model.model.lin0.lora_A.default.weight",
            "base_model.model.lin0.lora_B.default.weight",
        )

        # when using the disable_adapter context, no layer should have requires_grad
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.modules_to_save.default.weight",
            "base_model.model.lin1.modules_to_save.default.bias",
            "base_model.model.lin0.lora_A.default.weight",
            "base_model.model.lin0.lora_B.default.weight",
        )

    def test_requires_grad_modules_to_save_multiple_adapters(self):
        config0 = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        peft_model = get_peft_model(MLP(), config0)

        config1 = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.modules_to_save.default.weight",
            "base_model.model.lin1.modules_to_save.default.bias",
            "base_model.model.lin0.lora_A.default.weight",
            "base_model.model.lin0.lora_B.default.weight",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.modules_to_save.default.weight",
            "base_model.model.lin1.modules_to_save.default.bias",
            "base_model.model.lin0.lora_A.default.weight",
            "base_model.model.lin0.lora_B.default.weight",
        )

        # set config1 as active, should lead to adapter1 requiring grad
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.modules_to_save.adapter1.weight",
            "base_model.model.lin1.modules_to_save.adapter1.bias",
            "base_model.model.lin0.lora_A.adapter1.weight",
            "base_model.model.lin0.lora_B.adapter1.weight",
        )

    def test_requires_grad_follows_inference_mode_modules_to_save(self):
        # check that passing inference_mode to set_adapter has the intended effect with LoRA and modules_to_save
        config0 = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        peft_model = get_peft_model(MLP(), config0)

        config1 = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.modules_to_save.default.weight",
            "base_model.model.lin1.modules_to_save.default.bias",
            "base_model.model.lin0.lora_A.default.weight",
            "base_model.model.lin0.lora_B.default.weight",
        )

        # inference mode false (default)

        # set config0 as active, should not change anything
        peft_model.set_adapter("default", inference_mode=False)
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.modules_to_save.default.weight",
            "base_model.model.lin1.modules_to_save.default.bias",
            "base_model.model.lin0.lora_A.default.weight",
            "base_model.model.lin0.lora_B.default.weight",
        )

        # set config1 as active, should lead to adapter1 requiring grad
        peft_model.set_adapter("adapter1", inference_mode=False)
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.modules_to_save.adapter1.weight",
            "base_model.model.lin1.modules_to_save.adapter1.bias",
            "base_model.model.lin0.lora_A.adapter1.weight",
            "base_model.model.lin0.lora_B.adapter1.weight",
        )

        # inference mode true

        # set config0 as active but in inference mode, should result in no module requiring grad
        peft_model.set_adapter("default", inference_mode=True)
        self.check_requires_grad(peft_model)

        # set config1 as active but in inference mode, should result in no module requiring grad
        peft_model.set_adapter("adapter1", inference_mode=True)
        self.check_requires_grad(peft_model)

    def test_inference_mode_controls_modules_to_save_training_state(self):
        # This uses LoRA because modules_to_save shares this mechanism across all PEFT methods that support it.
        # inference_mode must switch the selected modules_to_save copy to eval mode, while leaving the original module
        # used by the base-model path unchanged. Switching back to training mode should restore the saved copy.
        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        peft_model = get_peft_model(MLP(), config)
        wrapper = peft_model.base_model.model.lin1
        saved_module = wrapper.modules_to_save["default"]
        lora_modules = [
            peft_model.base_model.model.lin0.lora_A["default"],
            peft_model.base_model.model.lin0.lora_B["default"],
        ]

        assert saved_module.training
        assert all(module.training for module in lora_modules)
        assert wrapper.original_module.training
        peft_model.set_adapter("default", inference_mode=True)
        assert not saved_module.training
        assert not any(module.training for module in lora_modules)
        assert wrapper.original_module.training
        peft_model.set_adapter("default", inference_mode=False)
        assert saved_module.training
        assert all(module.training for module in lora_modules)
        assert wrapper.original_module.training

    def test_add_adapter_inference_mode_preserves_existing_modules_to_save_training_state(self):
        # This uses LoRA because modules_to_save shares this mechanism across all PEFT methods that support it.
        # Adding an inference-only adapter must not change the existing adapter's saved-module mode. The new copy should
        # start in eval mode, and the wrapper's original module must remain in its existing training mode.
        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        peft_model = get_peft_model(MLP(), config)
        wrapper = peft_model.base_model.model.lin1
        default_module = wrapper.modules_to_save["default"]
        default_lora_modules = [
            peft_model.base_model.model.lin0.lora_A["default"],
            peft_model.base_model.model.lin0.lora_B["default"],
        ]

        inference_config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"], inference_mode=True)
        peft_model.add_adapter("other", inference_config)

        assert default_module.training
        assert all(module.training for module in default_lora_modules)
        assert not wrapper.modules_to_save["other"].training
        assert not peft_model.base_model.model.lin0.lora_A["other"].training
        assert not peft_model.base_model.model.lin0.lora_B["other"].training
        assert wrapper.original_module.training

    def test_add_adapter_normalizes_mixed_nested_training_state(self):
        # PEFT stores the root training state and restores it recursively. If a child was manually put in a different
        # mode, adding another adapter intentionally normalizes it to the root mode instead of preserving the mismatch.
        class ModelWithNestedModule(MLP):
            def __init__(self):
                super().__init__()
                self.lin1 = nn.Sequential(nn.Linear(20, 2), nn.Dropout())

        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"])
        peft_model = get_peft_model(ModelWithNestedModule(), config)
        saved_module = peft_model.base_model.model.lin1.modules_to_save["default"]
        saved_module[1].eval()

        assert saved_module.training
        assert not saved_module[1].training

        peft_model.add_adapter("other", LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"]))

        assert saved_module.training
        assert saved_module[1].training

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", ALL_PEFT_CONFIG_CASES)
    def test_inference_mode_controls_adapter_modules(self, test_name, model_id, config_cls, config_kwargs):
        # Use one working custom-model case for every PEFT method. Some methods store adapter state only as tensors and
        # therefore have no module training state to assert, methods with adapter submodules are checked recursively.
        config = config_cls(**copy.deepcopy(config_kwargs))
        peft_model = get_peft_model(self.transformers_class.from_pretrained(model_id), config)
        adapter_submodules = self.get_adapter_submodules(peft_model, "default")
        base_layers = [module.base_layer for module in peft_model.modules() if isinstance(module, BaseTunerLayer)]

        assert all(submodule.training for submodule in adapter_submodules)
        # The base layer is not part of the adapter and must keep the model's original training state.
        assert all(base_layer.training for base_layer in base_layers)
        peft_model.set_adapter("default", inference_mode=True)
        # inference_mode must switch the complete adapter sub-tree to eval mode, not only freeze its parameters.
        assert not any(submodule.training for submodule in adapter_submodules)
        assert all(base_layer.training for base_layer in base_layers)
        peft_model.set_adapter("default", inference_mode=False)
        # Switching back to training mode restores the adapter sub-tree without changing the base layer.
        assert all(submodule.training for submodule in adapter_submodules)
        assert all(base_layer.training for base_layer in base_layers)

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", ALL_PEFT_CONFIG_CASES)
    def test_add_adapter_inference_mode_preserves_existing_adapter_modules(
        self, test_name, model_id, config_cls, config_kwargs
    ):
        # Add an inference-mode adapter after a training-mode adapter for every PEFT method. Each adapter sub-tree must
        # keep its own mode, the parent tuner layer is deliberately not checked because it cannot represent both modes.
        config_kwargs = copy.deepcopy(config_kwargs)
        config = config_cls(**config_kwargs)
        peft_model = get_peft_model(self.transformers_class.from_pretrained(model_id), config)
        peft_model.set_adapter("default", inference_mode=False)
        default_submodules = self.get_adapter_submodules(peft_model, "default")

        inference_kwargs = copy.deepcopy(config_kwargs)
        inference_kwargs["inference_mode"] = True
        inference_config = config_cls(**inference_kwargs)
        peft_model.add_adapter("other", inference_config)
        other_submodules = self.get_adapter_submodules(peft_model, "other")

        # Adding the inference-only adapter must not reconfigure the existing training adapter.
        assert all(submodule.training for submodule in default_submodules)
        # The new adapter is initialized from inference_mode=True, including all nested adapter modules.
        assert not any(submodule.training for submodule in other_submodules)
        # Neither adapter-specific operation is allowed to change the base layer's mode.
        base_layers = [module.base_layer for module in peft_model.modules() if isinstance(module, BaseTunerLayer)]
        assert all(base_layer.training for base_layer in base_layers)

    def test_requires_grad_follows_inference_mode_trainable_token_indices(self):
        # check that passing inference_mode to set_adapter has the intended effect with LoRA and trainable tokens
        config0 = LoraConfig(target_modules=["conv1d"], trainable_token_indices={"emb": [0, 1, 2]})
        peft_model = get_peft_model(ModelEmbConv1D(), config0)

        config1 = LoraConfig(target_modules=["lin0"], trainable_token_indices={"emb": [0, 1, 2]})
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.emb.token_adapter.trainable_tokens_delta.default",
            "base_model.model.conv1d.lora_A.default.weight",
            "base_model.model.conv1d.lora_B.default.weight",
        )

        # inference mode false (default)

        # set config0 as active, should not change anything
        peft_model.set_adapter("default", inference_mode=False)
        self.check_requires_grad(
            peft_model,
            "base_model.model.emb.token_adapter.trainable_tokens_delta.default",
            "base_model.model.conv1d.lora_A.default.weight",
            "base_model.model.conv1d.lora_B.default.weight",
        )

        # set config1 as active, should lead to adapter1 requiring grad
        peft_model.set_adapter("adapter1", inference_mode=False)
        self.check_requires_grad(
            peft_model,
            "base_model.model.emb.token_adapter.trainable_tokens_delta.adapter1",
            "base_model.model.lin0.lora_A.adapter1.weight",
            "base_model.model.lin0.lora_B.adapter1.weight",
        )

        # inference mode true

        # set config0 as active but in inference mode, should result in no module requiring grad
        peft_model.set_adapter("default", inference_mode=True)
        self.check_requires_grad(peft_model)

        # set config1 as active but in inference mode, should result in no module requiring grad
        peft_model.set_adapter("adapter1", inference_mode=True)
        self.check_requires_grad(peft_model)

    def test_requires_grad_lora_different_targets(self):
        # test two different LoRA adapters that target different modules
        config0 = LoraConfig(target_modules=["lin0"])
        peft_model = get_peft_model(MLP(), config0)

        config1 = LoraConfig(target_modules=["lin1"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.lora_A.default.weight",
            "base_model.model.lin0.lora_B.default.weight",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.lora_A.default.weight",
            "base_model.model.lin0.lora_B.default.weight",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.lora_A.adapter1.weight",
            "base_model.model.lin1.lora_B.adapter1.weight",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.lora_A.adapter1.weight",
            "base_model.model.lin1.lora_B.adapter1.weight",
        )

    def test_requires_grad_lora_same_targets(self):
        # same as previous test, except that LoRA adapters target the same layer
        config0 = LoraConfig(target_modules=["lin0"])
        peft_model = get_peft_model(MLP(), config0)

        config1 = LoraConfig(target_modules=["lin0"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.lora_A.default.weight",
            "base_model.model.lin0.lora_B.default.weight",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.lora_A.default.weight",
            "base_model.model.lin0.lora_B.default.weight",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.lora_A.adapter1.weight",
            "base_model.model.lin0.lora_B.adapter1.weight",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.lora_A.adapter1.weight",
            "base_model.model.lin0.lora_B.adapter1.weight",
        )

    def test_requires_grad_ia3_different_targets(self):
        # test two different IA3 adapters that target different modules
        config0 = IA3Config(target_modules=["lin0"], feedforward_modules=["lin0"])
        peft_model = get_peft_model(MLP(), config0)

        config1 = IA3Config(target_modules=["lin1"], feedforward_modules=["lin1"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.ia3_l.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.ia3_l.default",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.ia3_l.adapter1",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.ia3_l.adapter1",
        )

    def test_requires_grad_ia3_same_targets(self):
        # same as previous test, except that IA3 adapters target the same layer
        config0 = IA3Config(target_modules=["lin0"], feedforward_modules=["lin0"])
        peft_model = get_peft_model(MLP(), config0)

        config1 = IA3Config(target_modules=["lin0"], feedforward_modules=["lin0"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.ia3_l.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.ia3_l.default",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.ia3_l.adapter1",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.ia3_l.adapter1",
        )

    def test_requires_grad_adalora_different_targets(self):
        # test two different AdaLora adapters that target different modules
        # adding an inference-only adapter must not freeze the active adapter, see #3487

        config0 = AdaLoraConfig(target_modules=["lin0"], total_step=1)
        peft_model = get_peft_model(MLP(), config0)

        # note: AdaLoRA cannot have more than 1 trainable active adapter, hence enable inference_mode
        config1 = AdaLoraConfig(target_modules=["lin1"], total_step=1, inference_mode=True)
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.lora_A.default",
            "base_model.model.lin0.lora_B.default",
            "base_model.model.lin0.lora_E.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.lora_A.default",
            "base_model.model.lin0.lora_B.default",
            "base_model.model.lin0.lora_E.default",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.lora_A.adapter1",
            "base_model.model.lin1.lora_B.adapter1",
            "base_model.model.lin1.lora_E.adapter1",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.lora_A.adapter1",
            "base_model.model.lin1.lora_B.adapter1",
            "base_model.model.lin1.lora_E.adapter1",
        )

    def test_requires_grad_adalora_same_targets(self):
        # same as previous test, except that AdaLora adapters target the same layer

        config0 = AdaLoraConfig(target_modules=["lin0"], total_step=1)
        peft_model = get_peft_model(MLP(), config0)

        # note: AdaLoRA cannot have more than 1 trainable active adapter, hence enable inference_mode
        config1 = AdaLoraConfig(target_modules=["lin0"], total_step=1, inference_mode=True)
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.lora_A.default",
            "base_model.model.lin0.lora_B.default",
            "base_model.model.lin0.lora_E.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.lora_A.default",
            "base_model.model.lin0.lora_B.default",
            "base_model.model.lin0.lora_E.default",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.lora_A.adapter1",
            "base_model.model.lin0.lora_B.adapter1",
            "base_model.model.lin0.lora_E.adapter1",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.lora_A.adapter1",
            "base_model.model.lin0.lora_B.adapter1",
            "base_model.model.lin0.lora_E.adapter1",
        )

    def test_requires_grad_lora_conv2d(self):
        # test two different LoRA adapters that target different modules
        config0 = LoraConfig(target_modules=["conv2d"])
        peft_model = get_peft_model(ModelConv2D(), config0)

        config1 = LoraConfig(target_modules=["lin0"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.conv2d.lora_A.default.weight",
            "base_model.model.conv2d.lora_B.default.weight",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.conv2d.lora_A.default.weight",
            "base_model.model.conv2d.lora_B.default.weight",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.lora_A.adapter1.weight",
            "base_model.model.lin0.lora_B.adapter1.weight",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.lora_A.adapter1.weight",
            "base_model.model.lin0.lora_B.adapter1.weight",
        )

    def test_requires_grad_lora_emb_conv1d(self):
        # test two different LoRA adapters that target different modules
        config0 = LoraConfig(target_modules=["conv1d"])
        peft_model = get_peft_model(ModelEmbConv1D(), config0)

        config1 = LoraConfig(target_modules=["emb"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.conv1d.lora_A.default.weight",
            "base_model.model.conv1d.lora_B.default.weight",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.conv1d.lora_A.default.weight",
            "base_model.model.conv1d.lora_B.default.weight",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.emb.lora_embedding_A.adapter1",
            "base_model.model.emb.lora_embedding_B.adapter1",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.emb.lora_embedding_A.adapter1",
            "base_model.model.emb.lora_embedding_B.adapter1",
        )

    def test_requires_grad_ia3_conv1d(self):
        # test two different LoRA adapters that target different modules
        config0 = IA3Config(target_modules=["conv1d"], feedforward_modules=[])
        peft_model = get_peft_model(ModelEmbConv1D(), config0)

        config1 = IA3Config(target_modules=["lin0"], feedforward_modules=["lin0"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.conv1d.ia3_l.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.conv1d.ia3_l.default",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.ia3_l.adapter1",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.ia3_l.adapter1",
        )

    def test_requires_grad_ia3_conv2d(self):
        # test two different LoRA adapters that target different modules
        config0 = IA3Config(target_modules=["conv2d"], feedforward_modules=["conv2d"])
        peft_model = get_peft_model(ModelConv2D(), config0)

        config1 = IA3Config(target_modules=["lin0"], feedforward_modules=[])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.conv2d.ia3_l.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.conv2d.ia3_l.default",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.ia3_l.adapter1",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.ia3_l.adapter1",
        )

    def test_requires_grad_loha_different_targets(self):
        # test two different LoHa adapters that target different modules
        config0 = LoHaConfig(target_modules=["lin0"])
        peft_model = get_peft_model(MLP(), config0)

        config1 = LoHaConfig(target_modules=["lin1"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.hada_w1_a.default",
            "base_model.model.lin0.hada_w1_b.default",
            "base_model.model.lin0.hada_w2_a.default",
            "base_model.model.lin0.hada_w2_b.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.hada_w1_a.default",
            "base_model.model.lin0.hada_w1_b.default",
            "base_model.model.lin0.hada_w2_a.default",
            "base_model.model.lin0.hada_w2_b.default",
        )

        # change activate pter to pter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.hada_w1_a.adapter1",
            "base_model.model.lin1.hada_w1_b.adapter1",
            "base_model.model.lin1.hada_w2_a.adapter1",
            "base_model.model.lin1.hada_w2_b.adapter1",
        )

        # disable all pters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.hada_w1_a.adapter1",
            "base_model.model.lin1.hada_w1_b.adapter1",
            "base_model.model.lin1.hada_w2_a.adapter1",
            "base_model.model.lin1.hada_w2_b.adapter1",
        )

    def test_requires_grad_loha_same_targets(self):
        # same as previous test, except that LoHa adapters target the same layer
        config0 = LoHaConfig(target_modules=["lin0"])
        peft_model = get_peft_model(MLP(), config0)

        config1 = LoHaConfig(target_modules=["lin0"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.hada_w1_a.default",
            "base_model.model.lin0.hada_w1_b.default",
            "base_model.model.lin0.hada_w2_a.default",
            "base_model.model.lin0.hada_w2_b.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.hada_w1_a.default",
            "base_model.model.lin0.hada_w1_b.default",
            "base_model.model.lin0.hada_w2_a.default",
            "base_model.model.lin0.hada_w2_b.default",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.hada_w1_a.adapter1",
            "base_model.model.lin0.hada_w1_b.adapter1",
            "base_model.model.lin0.hada_w2_a.adapter1",
            "base_model.model.lin0.hada_w2_b.adapter1",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.hada_w1_a.adapter1",
            "base_model.model.lin0.hada_w1_b.adapter1",
            "base_model.model.lin0.hada_w2_a.adapter1",
            "base_model.model.lin0.hada_w2_b.adapter1",
        )

    def test_requires_grad_lokr_different_targets(self):
        # test two different LoKr adapters that target different modules
        config0 = LoKrConfig(target_modules=["lin0"])
        peft_model = get_peft_model(MLP(), config0)

        config1 = LoKrConfig(target_modules=["lin1"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.lokr_w1.default",
            "base_model.model.lin0.lokr_w2.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.lokr_w1.default",
            "base_model.model.lin0.lokr_w2.default",
        )

        # change activate pter to pter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.lokr_w1.adapter1",
            "base_model.model.lin1.lokr_w2.adapter1",
        )

        # disable all pters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.lokr_w1.adapter1",
            "base_model.model.lin1.lokr_w2.adapter1",
        )

    def test_requires_grad_lokr_same_targets(self):
        # same as previous test, except that LoKr adapters target the same layer
        config0 = LoKrConfig(target_modules=["lin0"])
        peft_model = get_peft_model(MLP(), config0)

        config1 = LoKrConfig(target_modules=["lin0"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.lokr_w1.default",
            "base_model.model.lin0.lokr_w2.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.lokr_w1.default",
            "base_model.model.lin0.lokr_w2.default",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.lokr_w1.adapter1",
            "base_model.model.lin0.lokr_w2.adapter1",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.lokr_w1.adapter1",
            "base_model.model.lin0.lokr_w2.adapter1",
        )

    def test_requires_grad_oft_different_targets(self):
        # test two different OFT adapters that target different modules
        config0 = OFTConfig(target_modules=["lin0"], r=2, oft_block_size=0)
        peft_model = get_peft_model(MLP(), config0)

        config1 = OFTConfig(target_modules=["lin1"], r=2, oft_block_size=0)
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.oft_R.default.weight",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.oft_R.default.weight",
        )

        # change activate pter to pter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.oft_R.adapter1.weight",
        )

        # disable all pters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.oft_R.adapter1.weight",
        )

    def test_requires_grad_oft_same_targets(self):
        # same as previous test, except that OFT adapters target the same layer
        config0 = OFTConfig(target_modules=["lin0"], r=2, oft_block_size=0)
        peft_model = get_peft_model(MLP(), config0)

        config1 = OFTConfig(target_modules=["lin0"], r=2, oft_block_size=0)
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.oft_R.default.weight",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.oft_R.default.weight",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.oft_R.adapter1.weight",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.oft_R.adapter1.weight",
        )

    def test_requires_grad_hra_different_targets(self):
        # test two different HRA adapters that target different modules
        config0 = HRAConfig(target_modules=["lin0"])
        peft_model = get_peft_model(MLP(), config0)

        config1 = HRAConfig(target_modules=["lin1"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.hra_u.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.hra_u.default",
        )

        # change activate pter to pter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.hra_u.adapter1",
        )

        # disable all pters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.hra_u.adapter1",
        )

    def test_requires_grad_hra_same_targets(self):
        # same as previous test, except that HRA adapters target the same layer
        config0 = HRAConfig(target_modules=["lin0"])
        peft_model = get_peft_model(MLP(), config0)

        config1 = HRAConfig(target_modules=["lin0"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.hra_u.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.hra_u.default",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.hra_u.adapter1",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.hra_u.adapter1",
        )

    def test_requires_grad_miss_different_targets(self):
        # test two different HRA adapters that target different modules
        config0 = MissConfig(target_modules=["lin0"], r=2)
        peft_model = get_peft_model(MLP(), config0)

        config1 = MissConfig(target_modules=["lin1"], r=2)
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.miss_block.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.miss_block.default",
        )

        # change activate pter to pter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.miss_block.adapter1",
        )

        # disable all pters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.miss_block.adapter1",
        )

    def test_requires_grad_miss_same_targets(self):
        # same as previous test, except that HRA adapters target the same layer
        config0 = MissConfig(target_modules=["lin0"], r=2)
        peft_model = get_peft_model(MLP(), config0)

        config1 = MissConfig(target_modules=["lin0"], r=2)
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.miss_block.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.miss_block.default",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.miss_block.adapter1",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.miss_block.adapter1",
        )

    def test_requires_grad_boft_different_targets(self):
        # test two different OFT adapters that target different modules
        config0 = BOFTConfig(target_modules=["lin0"], boft_block_size=2)
        peft_model = get_peft_model(MLP2(), config0)

        config1 = BOFTConfig(target_modules=["lin1"], boft_block_size=2)
        peft_model.add_adapter("adapter1", config1)

        # active pter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.boft_R.default",
            "base_model.model.lin0.boft_s.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.boft_R.default",
            "base_model.model.lin0.boft_s.default",
        )

        # change activate pter to pter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.boft_R.adapter1",
            "base_model.model.lin1.boft_s.adapter1",
        )

        # disable all pters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.boft_R.adapter1",
            "base_model.model.lin1.boft_s.adapter1",
        )

    def test_requires_grad_boft_same_targets(self):
        # same as previous test, except that BOFT adapters target the same layer
        config0 = BOFTConfig(target_modules=["lin1"], boft_block_size=2)
        peft_model = get_peft_model(MLP(), config0)

        config1 = BOFTConfig(target_modules=["lin1"], boft_block_size=2)
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.boft_R.default",
            "base_model.model.lin1.boft_s.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.boft_R.default",
            "base_model.model.lin1.boft_s.default",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.boft_R.adapter1",
            "base_model.model.lin1.boft_s.adapter1",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.boft_R.adapter1",
            "base_model.model.lin1.boft_s.adapter1",
        )

    def test_requires_grad_lntuning_different_targets(self):
        config0 = LNTuningConfig(
            target_modules=["layernorm0"],
        )
        peft_model = get_peft_model(MLP_LayerNorm(), config0)

        config1 = LNTuningConfig(target_modules=["layernorm1"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.layernorm0.ln_tuning_layers.default.weight",
            "base_model.model.layernorm0.ln_tuning_layers.default.bias",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.layernorm0.ln_tuning_layers.default.weight",
            "base_model.model.layernorm0.ln_tuning_layers.default.bias",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.layernorm1.ln_tuning_layers.adapter1.weight",
            "base_model.model.layernorm1.ln_tuning_layers.adapter1.bias",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.layernorm1.ln_tuning_layers.adapter1.weight",
            "base_model.model.layernorm1.ln_tuning_layers.adapter1.bias",
        )

        # adapter1 does not target layernorm0, so forward and merge must fall back to the base layer there
        peft_model(torch.randn(4, 10))
        peft_model.merge_adapter()
        peft_model.unmerge_adapter()

    def test_requires_grad_lntuning_same_targets(self):
        config0 = LNTuningConfig(
            target_modules=["layernorm0"],
        )
        peft_model = get_peft_model(MLP_LayerNorm(), config0)

        config1 = LNTuningConfig(target_modules=["layernorm0"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.layernorm0.ln_tuning_layers.default.weight",
            "base_model.model.layernorm0.ln_tuning_layers.default.bias",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.layernorm0.ln_tuning_layers.default.weight",
            "base_model.model.layernorm0.ln_tuning_layers.default.bias",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.layernorm0.ln_tuning_layers.adapter1.weight",
            "base_model.model.layernorm0.ln_tuning_layers.adapter1.bias",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.layernorm0.ln_tuning_layers.adapter1.weight",
            "base_model.model.layernorm0.ln_tuning_layers.adapter1.bias",
        )

        # both adapters target the same layer, forward must use the active adapter
        peft_model(torch.randn(4, 10))

    def test_requires_grad_vera_different_targets(self):
        # Test two different VeRA adapters that target different modules. Most notably, ensure that vera_A and vera_B
        # don't require grads.

        config0 = VeraConfig(target_modules=["lin1"])
        peft_model = get_peft_model(MLP_2x_same_shape(), config0)

        config1 = VeraConfig(target_modules=["lin2"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.vera_lambda_b.default",
            "base_model.model.lin1.vera_lambda_d.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.vera_lambda_b.default",
            "base_model.model.lin1.vera_lambda_d.default",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin2.vera_lambda_b.adapter1",
            "base_model.model.lin2.vera_lambda_d.adapter1",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin2.vera_lambda_b.adapter1",
            "base_model.model.lin2.vera_lambda_d.adapter1",
        )

    def test_requires_grad_vera_same_targets(self):
        # Test two different VeRA adapters that target the same module. Most notably, ensure that vera_A and vera_B
        # don't require grads.

        config0 = VeraConfig(target_modules=["lin1", "lin2"])
        peft_model = get_peft_model(MLP_2x_same_shape(), config0)

        config1 = VeraConfig(target_modules=["lin1", "lin2"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.vera_lambda_b.default",
            "base_model.model.lin1.vera_lambda_d.default",
            "base_model.model.lin2.vera_lambda_b.default",
            "base_model.model.lin2.vera_lambda_d.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.vera_lambda_b.default",
            "base_model.model.lin1.vera_lambda_d.default",
            "base_model.model.lin2.vera_lambda_b.default",
            "base_model.model.lin2.vera_lambda_d.default",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.vera_lambda_b.adapter1",
            "base_model.model.lin1.vera_lambda_d.adapter1",
            "base_model.model.lin2.vera_lambda_b.adapter1",
            "base_model.model.lin2.vera_lambda_d.adapter1",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.vera_lambda_b.adapter1",
            "base_model.model.lin1.vera_lambda_d.adapter1",
            "base_model.model.lin2.vera_lambda_b.adapter1",
            "base_model.model.lin2.vera_lambda_d.adapter1",
        )

    def test_requires_grad_pvera_different_targets(self):
        # Test two different PVeRA adapters that target different modules. Most notably, ensure that pvera_A and pvera_B
        # don't require grads.

        config0 = PveraConfig(target_modules=["lin1"])
        peft_model = get_peft_model(MLP_2x_same_shape(), config0)

        config1 = PveraConfig(target_modules=["lin2"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.pvera_lambda_b.default",
            "base_model.model.lin1.pvera_lambda_d.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.pvera_lambda_b.default",
            "base_model.model.lin1.pvera_lambda_d.default",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin2.pvera_lambda_b.adapter1",
            "base_model.model.lin2.pvera_lambda_d.adapter1",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin2.pvera_lambda_b.adapter1",
            "base_model.model.lin2.pvera_lambda_d.adapter1",
        )

    def test_requires_grad_pvera_same_targets(self):
        # Test two different PVeRA adapters that target the same module. Most notably, ensure that pvera_A and pvera_B
        # don't require grads.

        config0 = PveraConfig(target_modules=["lin1", "lin2"])
        peft_model = get_peft_model(MLP_2x_same_shape(), config0)

        config1 = PveraConfig(target_modules=["lin1", "lin2"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.pvera_lambda_b.default",
            "base_model.model.lin1.pvera_lambda_d.default",
            "base_model.model.lin2.pvera_lambda_b.default",
            "base_model.model.lin2.pvera_lambda_d.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.pvera_lambda_b.default",
            "base_model.model.lin1.pvera_lambda_d.default",
            "base_model.model.lin2.pvera_lambda_b.default",
            "base_model.model.lin2.pvera_lambda_d.default",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.pvera_lambda_b.adapter1",
            "base_model.model.lin1.pvera_lambda_d.adapter1",
            "base_model.model.lin2.pvera_lambda_b.adapter1",
            "base_model.model.lin2.pvera_lambda_d.adapter1",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.pvera_lambda_b.adapter1",
            "base_model.model.lin1.pvera_lambda_d.adapter1",
            "base_model.model.lin2.pvera_lambda_b.adapter1",
            "base_model.model.lin2.pvera_lambda_d.adapter1",
        )

    def test_requires_grad_randlora_different_targets(self):
        # Test two different RandLora adapters that target different modules. Most notably, ensure that randbasis_A and randbasis_B
        # don't require grads.

        config0 = RandLoraConfig(target_modules=["lin1"])
        peft_model = get_peft_model(MLP_2x_same_shape(), config0)

        config1 = RandLoraConfig(target_modules=["lin2"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.randlora_lambda.default",
            "base_model.model.lin1.randlora_gamma.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.randlora_lambda.default",
            "base_model.model.lin1.randlora_gamma.default",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin2.randlora_lambda.adapter1",
            "base_model.model.lin2.randlora_gamma.adapter1",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin2.randlora_lambda.adapter1",
            "base_model.model.lin2.randlora_gamma.adapter1",
        )

    def test_requires_grad_randlora_same_targets(self):
        # Test two different RandLora adapters that target the same module. Most notably, ensure that randbasis_A and randbasis_B
        # don't require grads.

        config0 = RandLoraConfig(target_modules=["lin1", "lin2"])
        peft_model = get_peft_model(MLP_2x_same_shape(), config0)

        config1 = RandLoraConfig(target_modules=["lin1", "lin2"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.randlora_lambda.default",
            "base_model.model.lin1.randlora_gamma.default",
            "base_model.model.lin2.randlora_lambda.default",
            "base_model.model.lin2.randlora_gamma.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.randlora_lambda.default",
            "base_model.model.lin1.randlora_gamma.default",
            "base_model.model.lin2.randlora_lambda.default",
            "base_model.model.lin2.randlora_gamma.default",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.randlora_lambda.adapter1",
            "base_model.model.lin1.randlora_gamma.adapter1",
            "base_model.model.lin2.randlora_lambda.adapter1",
            "base_model.model.lin2.randlora_gamma.adapter1",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.randlora_lambda.adapter1",
            "base_model.model.lin1.randlora_gamma.adapter1",
            "base_model.model.lin2.randlora_lambda.adapter1",
            "base_model.model.lin2.randlora_gamma.adapter1",
        )

    def test_requires_grad_vblora_different_targets(self):
        # test two different VBLoRA adapters that target different modules
        config0 = VBLoRAConfig(target_modules=["lin0"], vector_length=1, num_vectors=2)
        peft_model = get_peft_model(MLP(), config0)

        config1 = VBLoRAConfig(target_modules=["lin1"], vector_length=1, num_vectors=2)
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.vblora_logits_A.default",
            "base_model.model.lin0.vblora_logits_B.default",
            "base_model.model.lin0.vblora_vector_bank.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.vblora_logits_A.default",
            "base_model.model.lin0.vblora_logits_B.default",
            "base_model.model.lin0.vblora_vector_bank.default",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.vblora_logits_A.adapter1",
            "base_model.model.lin1.vblora_logits_B.adapter1",
            "base_model.model.lin0.vblora_vector_bank.adapter1",  # vblora_vector_bank is shared
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.vblora_logits_A.adapter1",
            "base_model.model.lin1.vblora_logits_B.adapter1",
            "base_model.model.lin0.vblora_vector_bank.adapter1",  # vblora_vector_bank is shared
        )

    def test_requires_grad_vblora_same_targets(self):
        # same as previous test, except that VBLoRA adapters target the same layer
        config0 = VBLoRAConfig(target_modules=["lin0"], vector_length=1, num_vectors=2)
        peft_model = get_peft_model(MLP(), config0)

        config1 = VBLoRAConfig(target_modules=["lin0"], vector_length=1, num_vectors=2)
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.vblora_logits_A.default",
            "base_model.model.lin0.vblora_logits_B.default",
            "base_model.model.lin0.vblora_vector_bank.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.vblora_logits_A.default",
            "base_model.model.lin0.vblora_logits_B.default",
            "base_model.model.lin0.vblora_vector_bank.default",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.vblora_logits_A.adapter1",
            "base_model.model.lin0.vblora_logits_B.adapter1",
            "base_model.model.lin0.vblora_vector_bank.adapter1",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.vblora_logits_A.adapter1",
            "base_model.model.lin0.vblora_logits_B.adapter1",
            "base_model.model.lin0.vblora_vector_bank.adapter1",
        )

    def test_requires_grad_fourierft_different_targets(self):
        # test two different fourierft adapters that target different modules
        config0 = FourierFTConfig(n_frequency=10, target_modules=["lin0"])
        peft_model = get_peft_model(MLP(), config0)

        config1 = FourierFTConfig(n_frequency=10, target_modules=["lin1"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.fourierft_spectrum.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.fourierft_spectrum.default",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.fourierft_spectrum.adapter1",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin1.fourierft_spectrum.adapter1",
        )

    def test_requires_grad_fourierft_same_targets(self):
        # same as previous test, except that AdaLora adapters target the same layer
        config0 = FourierFTConfig(n_frequency=10, target_modules=["lin0"])
        peft_model = get_peft_model(MLP(), config0)

        config1 = FourierFTConfig(n_frequency=10, target_modules=["lin0"])
        peft_model.add_adapter("adapter1", config1)

        # active adapter is still "default"
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.fourierft_spectrum.default",
        )

        # set config0 as active, should not change anything
        peft_model.set_adapter("default")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.fourierft_spectrum.default",
        )

        # change activate adapter to adapter1
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.fourierft_spectrum.adapter1",
        )

        # disable all adapters
        with peft_model.disable_adapter():
            self.check_requires_grad(peft_model)

        # after context is exited, return to the previous state
        peft_model.set_adapter("adapter1")
        self.check_requires_grad(
            peft_model,
            "base_model.model.lin0.fourierft_spectrum.adapter1",
        )

    @pytest.mark.parametrize("config_cls", ALL_PEFT_CONFIG_CLASSES)
    @pytest.mark.parametrize("is_trainable", [False, True])  # note: default is False
    def test_loading_model_requires_grad_set_correctly(self, config_cls, is_trainable, tmp_path):
        # Test that when loading PeftModel and then loading another adapter, the requires_grad is set correctly and
        # is_trainable is respected.
        # See #2759
        # AdaLoRA's `ranknum` parameter is keyed by adapter name (so name contains ".default") but is intentionally
        # requires_grad=False, so we exclude it from the trainable-param check below.
        skip_ranknum = config_cls is AdaLoraConfig
        model = DeepMLP(size=256)  # a size that works with all adapters
        extra_kwargs = {}
        if config_cls == IA3Config:
            extra_kwargs["feedforward_modules"] = []
        if config_cls is AdaLoraConfig:
            extra_kwargs["total_step"] = 1
        config = config_cls(target_modules=["layers.0.lin0"], **extra_kwargs)

        if config_cls == TrainableTokensConfig:  # TrainbleTokens requires a different base model and config
            model = ModelEmbConv1D()
            config = config_cls(target_modules=["emb"], token_indices=[0, 2, 4])

        model = get_peft_model(model, config)
        model.save_pretrained(tmp_path, save_embedding_layers=False)
        del model

        model = DeepMLP(size=256)
        if config_cls == TrainableTokensConfig:  # TrainbleTokens requires a different base
            model = ModelEmbConv1D()
        model = PeftModel.from_pretrained(model, tmp_path, is_trainable=is_trainable)

        if is_trainable:
            for name, param in model.named_parameters():
                if skip_ranknum and "ranknum" in name:
                    assert not param.requires_grad
                    continue
                if ".default" in name:
                    assert param.requires_grad
                else:
                    assert not param.requires_grad
        else:
            assert all(not p.requires_grad for p in model.parameters())

        # load one more adapter; this adapter is not automatically activated
        if config_cls is AdaLoraConfig and is_trainable:
            # AdaLoRA structurally rejects a second trainable adapter; validate the error path.
            with pytest.raises(ValueError, match="AdaLoraModel supports only 1 trainable adapter"):
                model.load_adapter(tmp_path, adapter_name="other", is_trainable=is_trainable)
            return
        model.load_adapter(tmp_path, adapter_name="other", is_trainable=is_trainable)
        if is_trainable:
            expected_trainable_adapters = ("default", "other")
            for name, param in model.named_parameters():
                if skip_ranknum and "ranknum" in name:
                    continue
                if any(f".{adapter_name}" in name for adapter_name in expected_trainable_adapters):
                    assert param.requires_grad
                else:
                    assert not param.requires_grad
        else:
            assert all(not p.requires_grad for p in model.parameters())

        # load a third adapter with the opposite trainability; it is not automatically activated
        model.load_adapter(tmp_path, adapter_name="opposite", is_trainable=not is_trainable)
        expected_trainable_adapters = ("default", "other") if is_trainable else ("opposite",)
        for name, param in model.named_parameters():
            if skip_ranknum and "ranknum" in name:
                continue
            if any(f".{adapter_name}" in name for adapter_name in expected_trainable_adapters):
                assert param.requires_grad
            else:
                assert not param.requires_grad

        if config_cls is AdaLoraConfig:
            # AdaLoRA structurally rejects adding another training-mode config.
            return

        # add_adapter does not request trainability; the new adapter stays frozen and existing state is unchanged
        model.add_adapter(adapter_name="added", peft_config=config)
        for name, param in model.named_parameters():
            if skip_ranknum and "ranknum" in name:
                continue
            if any(f".{adapter_name}" in name for adapter_name in expected_trainable_adapters):
                assert param.requires_grad
            else:
                assert not param.requires_grad

    def test_loading_adapter_preserves_custom_requires_grad(self, tmp_path):
        config = LoraConfig(target_modules=["layers.0.lin0"])
        source_model = get_peft_model(DeepMLP(size=256), config)
        source_model.save_pretrained(tmp_path, save_embedding_layers=False)

        model = get_peft_model(DeepMLP(size=256), config)
        # Emulate a user fine-tuning one base-model weight while intentionally freezing one adapter parameter.
        model.base_model.model.layers[0].lin0.base_layer.weight.requires_grad = True
        model.base_model.model.layers[0].lin0.lora_A["default"].weight.requires_grad = False
        existing_requires_grad = {name: param.requires_grad for name, param in model.named_parameters()}

        model.load_adapter(tmp_path, adapter_name="other", is_trainable=False)

        for name, requires_grad in existing_requires_grad.items():
            assert model.get_parameter(name).requires_grad is requires_grad
        assert all(not param.requires_grad for name, param in model.named_parameters() if ".other" in name)

    @pytest.mark.parametrize("config_cls", ALL_PEFT_CONFIG_CLASSES)
    @pytest.mark.parametrize("is_trainable", [False, True])  # note: default is False
    def test_loading_model_with_modules_to_save_requires_grad_set_correctly(self, config_cls, is_trainable, tmp_path):
        # Same test as above, but with modules_to_save
        if config_cls == TrainableTokensConfig:
            pytest.skip(reason="Trainable tokens does not support modules_to_save")
        # See note in test_loading_model_requires_grad_set_correctly: AdaLoRA's `ranknum.default` is intentionally
        # non-trainable, so we exclude it from the trainable-param check below.
        skip_ranknum = config_cls is AdaLoraConfig
        model = DeepMLP(size=256)  # a size that works with all adapters
        extra_kwargs = {}
        if config_cls == IA3Config:
            extra_kwargs["feedforward_modules"] = []
        if config_cls is AdaLoraConfig:
            extra_kwargs["total_step"] = 1
        # targeting the different modules with modules_to_save:
        config = config_cls(target_modules=["layers.0.lin0"], modules_to_save=["layers.0.lin1"], **extra_kwargs)
        model = get_peft_model(model, config)
        model.save_pretrained(tmp_path, save_embedding_layers=False)
        del model

        model = DeepMLP(size=256)
        model = PeftModel.from_pretrained(model, tmp_path, is_trainable=is_trainable)

        if is_trainable:
            for name, param in model.named_parameters():
                if skip_ranknum and "ranknum" in name:
                    continue
                if ".default" in name:
                    assert param.requires_grad
                else:
                    assert not param.requires_grad
        else:
            assert all(not p.requires_grad for p in model.parameters())

        # load one more adapter
        if config_cls is AdaLoraConfig and is_trainable:
            # AdaLoRA structurally rejects a second trainable adapter; validate the error path.
            with pytest.raises(ValueError, match="AdaLoraModel supports only 1 trainable adapter"):
                model.load_adapter(tmp_path, adapter_name="other", is_trainable=is_trainable)
            return
        model.load_adapter(tmp_path, adapter_name="other", is_trainable=is_trainable)
        if is_trainable:
            expected_trainable_adapters = ("default", "other")
            for name, param in model.named_parameters():
                if skip_ranknum and "ranknum" in name:
                    continue
                if any(f".{adapter_name}" in name for adapter_name in expected_trainable_adapters):
                    assert param.requires_grad
                else:
                    assert not param.requires_grad
        else:
            assert all(not p.requires_grad for p in model.parameters())

    @pytest.mark.parametrize("is_trainable", [False, True])  # note: default is False
    def test_loading_model_with_trainble_tokens_requires_grad_set_correctly(self, is_trainable, tmp_path):
        model = ModelEmbConv1D()
        # targeting the same modules with modules_to_save:
        config = LoraConfig(target_modules=["lin0"], trainable_token_indices={"emb": [0]})
        model = get_peft_model(model, config)
        model.save_pretrained(tmp_path, save_embedding_layers=False)
        del model

        model = ModelEmbConv1D()
        model = PeftModel.from_pretrained(model, tmp_path, is_trainable=is_trainable)

        if is_trainable:
            for name, param in model.named_parameters():
                if ".default" in name:
                    assert param.requires_grad
                else:
                    assert not param.requires_grad
        else:
            assert all(not p.requires_grad for p in model.parameters())

        # load one more adapter
        model.load_adapter(tmp_path, adapter_name="other", is_trainable=is_trainable)
        if is_trainable:
            expected_trainable_adapters = ("default", "other")
            for name, param in model.named_parameters():
                if any(f".{adapter_name}" in name for adapter_name in expected_trainable_adapters):
                    assert param.requires_grad
                else:
                    assert not param.requires_grad
        else:
            assert all(not p.requires_grad for p in model.parameters())

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    @pytest.mark.parametrize(
        "low_cpu_mem_usage", [False, True], ids=["low_cpu_mem_usage=False", "low_cpu_mem_usage=True"]
    )
    @pytest.mark.parametrize(
        "autocast_adapter_dtype", [False, True], ids=["autocast_adapter_dtype=False", "autocast_adapter_dtype=True"]
    )
    def test_loading_model_requires_grad_set_correctly_moving_parameters(
        self, test_name, model_id, config_cls, config_kwargs, low_cpu_mem_usage, autocast_adapter_dtype
    ):
        # Ensure that the requires_grad attribute of the model parameters is not affected by possible
        # movement/recreation of the parameters. To be more concrete, there was a bug before that
        # _move_adapter_to_device_of_base_layer and cast_adapter_dtype would reassign parameters if the device or dtype
        # were changed. This leads to the creation and registration of a new nn.Parameter in PyTorch, which by default
        # has requires_grad=True, no matter what the previous value was. This can be triggered by changing the device or
        # the dtype. As CI always runs on CPU, we trigger this via the dtype in this test. We test low_cpu_mem_usage and
        # autocast_adapter_dtype, as they can affect the movement/creation of adapters.
        if model_id != "MLP":
            pytest.skip("Running this test only for MLP")

        model = MLP()
        config = config_cls(**config_kwargs)
        model = get_peft_model(model, config)

        requires_grad_before = {name: param.requires_grad for name, param in model.named_parameters()}
        is_monteclora = config_kwargs.get("monteclora_config", None) is not None
        if is_monteclora and low_cpu_mem_usage:
            # When using MonteCLoRA with low_cpu_mem_usage, the sampler creation is deferred until after the first forward
            requires_grad_before = {k: v for k, v in requires_grad_before.items() if "prior" not in k}

        del model

        model = MLP().half()  # <= this is needed to trigger recreation of the parameter
        config = config_cls(**config_kwargs)
        model = get_peft_model(
            model, config, low_cpu_mem_usage=low_cpu_mem_usage, autocast_adapter_dtype=autocast_adapter_dtype
        )

        requires_grad_after = {name: param.requires_grad for name, param in model.named_parameters()}
        del model

        assert requires_grad_before.keys() == requires_grad_after.keys()
        for key, val_before in requires_grad_before.items():
            val_after = requires_grad_after[key]
            assert val_before is val_after, (
                f"requires_grad changed from {val_before} to {val_after} on {key} for {test_name}"
            )


# this is for PEFT methods that support mixed adapter batches.
MIXED_ADAPTER_TEST_CASES = [
    (
        "LoRA mixed adapter",
        LoraConfig(target_modules=["lin0"], init_lora_weights=False),
        LoraConfig(target_modules=["lin0"], r=16, init_lora_weights=False),
    ),
    (
        "RoAd mixed adapter",
        RoadConfig(target_modules=["lin0"], group_size=2, init_weights=False),
        RoadConfig(target_modules=["lin0"], group_size=2, variant="road_2", init_weights=False),
    ),
    (
        "GLoRA mixed adapter",
        GloraConfig(target_modules=["lin0"], init_weights=False),
        GloraConfig(target_modules=["lin0"], r=16, init_weights=False),
    ),
]


class TestMixedAdapterBatches:
    torch_device = infer_device()

    def get_mlp_peft(self, config0, config1):
        """A simple MLP with 2 LoRA adapters"""
        torch.manual_seed(0)

        base_model = MLP().to(self.torch_device).eval()
        peft_model = get_peft_model(base_model, config0, "adapter0").eval()
        peft_model.add_adapter("adapter1", config1)
        return peft_model

    def run_checks(self, model, inputs):
        # This checks that we can have mixed adapters in a single batch. The test works by creating the outputs for the
        # base model, adapter 0, and adapter 1 separately. Then, we create an output with mixed adapters, where the
        # sample [0, 3, 6] are for the base model, [1, 4, 7] for adapter 0, and [2, 5, 8] for adapter 1. Finally, we
        # check that the outputs of the mixed batch are correct for the corresponding indices.
        adapter_name0, adapter_name1 = model.peft_config.keys()

        with model.disable_adapter():
            output_base = model(**inputs)

        model.set_adapter(adapter_name0)
        output0 = model(**inputs)

        # sanity check, outputs are not the same
        assert not torch.allclose(output_base, output0)

        model.set_adapter(adapter_name1)
        output1 = model(**inputs)

        # sanity check, outputs have the right shape and are not the same
        assert len(output_base) >= 3
        assert len(output_base) == len(output0) == len(output1)
        assert not torch.allclose(output_base, output0)
        assert not torch.allclose(output_base, output1)

        # set adapter_indices so that it alternates between base, adapter 0, and adapter 1
        adapters = ["__base__", adapter_name0, adapter_name1]
        inputs["adapter_names"] = [adapters[i % 3] for i in (range(len(inputs["X"])))]
        output_mixed = model.forward(**inputs)

        assert torch.allclose(output_base[::3], output_mixed[::3])
        assert torch.allclose(output0[1::3], output_mixed[1::3])
        assert torch.allclose(output1[2::3], output_mixed[2::3])

    @pytest.mark.parametrize("test_name, config0, config1", MIXED_ADAPTER_TEST_CASES)
    def test_mixed_adapter_batches_mlp(self, test_name, config0, config1):
        mlp_peft = self.get_mlp_peft(config0, config1)
        inputs = {"X": torch.arange(90).view(-1, 10).to(self.torch_device)}
        self.run_checks(mlp_peft, inputs)

    @pytest.mark.parametrize(
        "test_name, config0, config1",
        [
            (
                "LoRA mixed adapter with different target layers",
                LoraConfig(target_modules=["lin0"], init_lora_weights=False),
                LoraConfig(target_modules=["lin1"], init_lora_weights=False),
            ),
            (
                "RoAd mixed adapter with different target layers",
                RoadConfig(target_modules=["lin0"], group_size=2, init_weights=False),
                RoadConfig(target_modules=["lin1"], group_size=2, init_weights=False),
            ),
            (
                "GLoRA mixed adapter with different target layers",
                GloraConfig(target_modules=["lin0"], init_weights=False),
                GloraConfig(target_modules=["lin1"], init_weights=False),
            ),
        ],
    )
    def test_mixed_adapter_batches_different_target_layers(self, test_name, config0, config1):
        base_model = MLP().to(self.torch_device).eval()
        peft_model = get_peft_model(base_model, config0, "adapter0").eval()
        peft_model.add_adapter("adapter1", config1)
        inputs = {"X": torch.arange(90).view(-1, 10).to(self.torch_device)}
        self.run_checks(peft_model, inputs)

    @pytest.mark.parametrize(
        "test_name, config0, config1",
        [
            (
                "LoRA mixed adapter with modules to save",
                LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"], init_lora_weights=False),
                LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"], init_lora_weights=False),
            ),
            (
                "RoAd mixed adapter with modules to save",
                RoadConfig(target_modules=["lin0"], modules_to_save=["lin1"], group_size=2, init_weights=False),
                RoadConfig(target_modules=["lin0"], modules_to_save=["lin1"], group_size=2, init_weights=False),
            ),
            (
                "GLoRA mixed adapter with modules to save",
                GloraConfig(target_modules=["lin0"], modules_to_save=["lin1"], init_weights=False),
                GloraConfig(target_modules=["lin0"], modules_to_save=["lin1"], init_weights=False),
            ),
        ],
    )
    def test_mixed_adapter_batches_multiple_modules_to_save(self, test_name, config0, config1):
        base_model = MLP().to(self.torch_device).eval()
        peft_model = get_peft_model(base_model, config0, "adapter0").eval()
        peft_model.add_adapter("adapter1", config1)
        inputs = {"X": torch.arange(90).view(-1, 10).to(self.torch_device)}
        self.run_checks(peft_model, inputs)

    @pytest.mark.parametrize(
        "test_name, config0, config1",
        [
            (
                "LoRA mixed adapter with unsupported layer",
                LoraConfig(target_modules=["lin0"], modules_to_save=["gru"], init_lora_weights=False),
                LoraConfig(target_modules=["lin0"], modules_to_save=["gru"], init_lora_weights=False),
            ),
        ],
    )
    def test_mixed_adapter_batches_unsupported_layer_raises(self, test_name, config0, config1):
        base_model = MLPWithGRU().to(self.torch_device).eval()
        peft_model = get_peft_model(base_model, config0, "adapter0").eval()
        peft_model.add_adapter("adapter1", config1)
        inputs = {"X": torch.arange(90).view(-1, 10).to(self.torch_device)}
        SUPPORTED_MODULES = (torch.nn.Linear, torch.nn.Embedding, torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)
        module_names = ", ".join([module.__name__ for module in SUPPORTED_MODULES])
        with pytest.raises(
            TypeError, match=f"Mixed batching is only supported for the following modules: {module_names}."
        ):
            self.run_checks(peft_model, inputs)

    @pytest.mark.parametrize(
        "test_name, config0, config1",
        [
            (
                "LoRA mixed adapter with overlapping layers",
                LoraConfig(target_modules=["lin0"], init_lora_weights=False),
                LoraConfig(target_modules=["lin0", "lin1"], init_lora_weights=False),
            ),
            (
                "RoAd mixed adapter with overlapping layers",
                RoadConfig(target_modules=["lin0"], group_size=2, init_weights=False),
                RoadConfig(target_modules=["lin0", "lin1"], group_size=2, init_weights=False),
            ),
            (
                "GLoRA mixed adapter with overlapping layers",
                GloraConfig(target_modules=["lin0"], init_weights=False),
                GloraConfig(target_modules=["lin0", "lin1"], init_weights=False),
            ),
        ],
    )
    def test_mixed_adapter_batches_partly_overlapping_target_layers(self, test_name, config0, config1):
        base_model = MLP().to(self.torch_device).eval()
        # target different lora layers
        peft_model = get_peft_model(base_model, config0, "adapter0").eval()
        peft_model.add_adapter("adapter1", config1)

        inputs = {"X": torch.arange(90).view(-1, 10).to(self.torch_device)}
        self.run_checks(peft_model, inputs)

    @pytest.mark.parametrize(
        "test_name, config0, config1",
        [
            (
                "LoRA mixed adapter with conv1d",
                LoraConfig(target_modules=["emb", "conv1d"], init_lora_weights=False),
                LoraConfig(target_modules=["emb", "conv1d"], r=16, init_lora_weights=False),
            ),
        ],
    )
    def test_mixed_adapter_batches_lora_conv1d_emb(self, test_name, config0, config1):
        base_model = ModelEmbConv1D().to(self.torch_device).eval()
        peft_model = get_peft_model(base_model, config0, "adapter0").eval()
        peft_model.add_adapter("adapter1", config1)

        inputs = {"X": torch.arange(90).view(-1, 10).to(self.torch_device)}
        self.run_checks(peft_model, inputs)

    @pytest.mark.parametrize(
        "test_name, config0, config1",
        [
            (
                "LoRA mixed adapter with conv1d and emb and modules to save",
                LoraConfig(target_modules=["emb", "conv1d"], modules_to_save=["lin0"], init_lora_weights=False),
                LoraConfig(target_modules=["emb", "conv1d"], modules_to_save=["lin0"], init_lora_weights=False),
            ),
        ],
    )
    def test_mixed_adapter_batches_lora_conv1d_emb_multiple_modules_to_save(self, test_name, config0, config1):
        base_model = ModelEmbConv1D().to(self.torch_device).eval()
        peft_model = get_peft_model(base_model, config0, "adapter0").eval()
        peft_model.add_adapter("adapter1", config1)
        inputs = {"X": torch.arange(90).view(-1, 10).to(self.torch_device)}
        self.run_checks(peft_model, inputs)

    @pytest.mark.parametrize(
        "test_name, config0, config1",
        [
            (
                "LoRA mixed adapter with conv2d",
                LoraConfig(target_modules=["conv2d"], init_lora_weights=False),
                LoraConfig(target_modules=["conv2d"], r=16, init_lora_weights=False),
            ),
        ],
    )
    def test_mixed_adapter_batches_lora_conv2d(self, test_name, config0, config1):
        base_model = ModelConv2D().to(self.torch_device).eval()
        peft_model = get_peft_model(base_model, config0, "adapter0").eval()
        peft_model.add_adapter("adapter1", config1)

        inputs = {"X": torch.arange(270).view(6, 5, 3, 3).to(self.torch_device)}
        self.run_checks(peft_model, inputs)

    @pytest.mark.parametrize(
        "test_name, config0, config1",
        [
            (
                "LoRA mixed adapter with mha",
                LoraConfig(target_modules=["mha"], init_lora_weights=False),
                LoraConfig(target_modules=["mha"], r=16, init_lora_weights=False),
            ),
        ],
    )
    def test_mixed_adapter_batches_mha_raises(self, test_name, config0, config1):
        base_model = ModelMha().to(self.torch_device).eval()
        peft_model = get_peft_model(base_model, config0, "adapter0").eval()
        peft_model.add_adapter("adapter1", config1)

        inputs = {"X": torch.arange(90).view(-1, 10).to(self.torch_device)}
        msg = "lora.MultiheadAttention does not support mixed adapter batches"
        with pytest.raises(TypeError, match=msg):
            self.run_checks(peft_model, inputs)

    @pytest.mark.parametrize("test_name, config0, config1", MIXED_ADAPTER_TEST_CASES)
    def test_mixed_adapter_batches_length_mismatch_raises(self, test_name, config0, config1):
        mlp_peft = self.get_mlp_peft(config0, config1)
        inputs = {
            "X": torch.arange(90).view(-1, 10).to(self.torch_device),
            "adapter_names": ["__base__"] * 5,  # wrong length!
        }
        msg = r"Length of `adapter_names` should be the same as the number of inputs, but got "
        with pytest.raises(ValueError, match=msg):
            mlp_peft.forward(**inputs)

    @pytest.mark.parametrize("test_name, config0, config1", MIXED_ADAPTER_TEST_CASES)
    def test_mixed_adapter_batches_training_mode_raises(self, test_name, config0, config1):
        mlp_peft = self.get_mlp_peft(config0, config1)
        inputs = {
            "X": torch.arange(90).view(-1, 10).to(self.torch_device),
            "adapter_names": ["__base__"] * 9,
        }
        mlp_peft = mlp_peft.train()
        msg = r"Cannot pass `adapter_names` when the model is in training mode."
        with pytest.raises(ValueError, match=msg):
            mlp_peft.forward(**inputs)

    @pytest.mark.parametrize("test_name, config0, config1", MIXED_ADAPTER_TEST_CASES)
    def test_mixed_adapter_batches_disabled(self, test_name, config0, config1):
        # Disabling adapters should have precedence over passing adapter names
        mlp_peft = self.get_mlp_peft(config0, config1)
        inputs = {"X": torch.arange(90).view(-1, 10).to(self.torch_device)}
        with mlp_peft.disable_adapter():
            output_disabled = mlp_peft(**inputs)

        adapters = ["__base__", "adapter0", "adapter1"]
        inputs["adapter_names"] = [adapters[i % 3] for i in (range(len(inputs["X"])))]
        with mlp_peft.disable_adapter():
            output_mixed = mlp_peft.forward(**inputs)

        assert torch.allclose(output_disabled, output_mixed)

    @pytest.mark.parametrize("test_name, config0, config1", MIXED_ADAPTER_TEST_CASES)
    def test_mixed_adapter_batches_merged_raises(self, test_name, config0, config1):
        # When there are merged adapters, passing adapter names should raise an error
        mlp_peft = self.get_mlp_peft(config0, config1)
        inputs = {
            "X": torch.arange(90).view(-1, 10).to(self.torch_device),
            "adapter_names": ["adapter0"] * 9,
        }
        mlp_peft.merge_adapter(["adapter0"])
        msg = r"Cannot pass `adapter_names` when there are merged adapters, please call `unmerge_adapter` first."
        with pytest.raises(ValueError, match=msg):
            mlp_peft.forward(**inputs)

    @pytest.mark.parametrize(
        "test_name, config",
        [
            (
                "LoRA mixed batch wrong adapter name",
                LoraConfig(target_modules=["lin0"], init_lora_weights=False),
            ),
            (
                "RoAD mixed batch wrong adapter name",
                RoadConfig(target_modules=["lin0"], group_size=2, init_weights=False),
            ),
            (
                "GLoRA mixed batch wrong adapter name",
                GloraConfig(target_modules=["lin0"], init_weights=False),
            ),
        ],
    )
    def test_mixed_adapter_batches_lora_wrong_adapter_name_raises(self, test_name, config):
        # Ensure that all of the adapter names that are being passed actually exist
        torch.manual_seed(0)
        x = torch.arange(90).view(-1, 10).to(self.torch_device)

        base_model = MLP().to(self.torch_device).eval()
        peft_model = get_peft_model(base_model, config).eval()
        peft_model.add_adapter(adapter_name="other", peft_config=config)

        # sanity check: this works
        peft_model.forward(x, adapter_names=["default"] * 5 + ["other"] * 4)

        # check one correct and one incorrect adapter
        msg = re.escape("Trying to infer with non-existing adapter(s): does-not-exist")
        with pytest.raises(ValueError, match=msg):
            peft_model.forward(x, adapter_names=["default"] * 5 + ["does-not-exist"] * 4)

        # check two correct adapters and one incorrect adapter
        with pytest.raises(ValueError, match=msg):
            peft_model.forward(x, adapter_names=["default"] * 3 + ["does-not-exist"] * 4 + ["other"] * 2)

        # check only incorrect adapters
        msg = re.escape("Trying to infer with non-existing adapter(s): does-not-exist, other-does-not-exist")
        with pytest.raises(ValueError, match=msg):
            peft_model.forward(x, adapter_names=["does-not-exist"] * 5 + ["other-does-not-exist"] * 4)

    def test_mixed_adapter_batches_lora_with_dora_raises(self):
        # When there are DoRA adapters, passing adapter names should raise an error
        torch.manual_seed(0)
        inputs = {
            "X": torch.arange(90).view(-1, 10).to(self.torch_device),
            "adapter_names": ["default"] * 9,
        }

        base_model = MLP().to(self.torch_device).eval()
        config = LoraConfig(target_modules=["lin0"], init_lora_weights=False, use_dora=True)
        peft_model = get_peft_model(base_model, config).eval()
        msg = r"Cannot pass `adapter_names` when DoRA is enabled."
        with pytest.raises(ValueError, match=msg):
            peft_model.forward(**inputs)

    def test_mixed_adapter_batches_lora_with_dora_but_dora_not_included_works(self):
        # When there are DoRA adapters, passing adapter names should raise an error, see previous test. However, when
        # the adapter that uses DoRA is not included in adapter_names, it's actually fine.
        torch.manual_seed(0)
        base_model = MLP().to(self.torch_device).eval()
        config_dora = LoraConfig(target_modules=["lin0"], init_lora_weights=False, use_dora=True)
        peft_model = get_peft_model(base_model, config_dora)
        config_no_dora = LoraConfig(target_modules=["lin0"], init_lora_weights=False, use_dora=False)
        peft_model.add_adapter(adapter_name="other", peft_config=config_no_dora)
        peft_model.eval()

        # The "default" adapter uses DoRA but "other" is not using it, so using "other" is fine. Also, "__base__" is
        # fine since it uses the base model and thus DoRA is not involved either.
        inputs = {
            "X": torch.arange(90).view(-1, 10).to(self.torch_device),
            "adapter_names": ["other"] * 4 + ["__base__"] * 5,
        }
        peft_model.forward(**inputs)

    @pytest.mark.parametrize(
        "test_name, config0, config1, factor",
        [
            (
                "LoRA mixed adapter timing",
                LoraConfig(task_type="CAUSAL_LM", init_lora_weights=False),
                LoraConfig(task_type="CAUSAL_LM", r=16, init_lora_weights=False),
                2.0,
            ),
            (
                "RoAd mixed adapter timing",
                RoadConfig(task_type="CAUSAL_LM", init_weights=False),
                RoadConfig(task_type="CAUSAL_LM", variant="road_2", init_weights=False),
                3.0,
            ),
        ],
    )
    @require_non_cpu
    def test_mixed_adapter_batches_lora_opt_timing(self, test_name, config0, config1, factor):
        # Use a more realistic model (opt-125m) and do a simple runtime check to ensure that mixed adapter batches
        # don't add too much overhead. These types of tests are inherently flaky, so we try to add in some robustness.
        logs = []  # store the time it takes to run each forward pass here

        @contextmanager
        def timed():
            tic = time.perf_counter()
            yield
            toc = time.perf_counter()
            logs.append(toc - tic)

        with hub_online_once("peft-internal-testing/opt-125m"):
            base_model = (
                AutoModelForCausalLM.from_pretrained("peft-internal-testing/opt-125m").to(self.torch_device).eval()
            )
        inputs = {"input_ids": torch.randint(0, 1000, (16, 64)).to(self.torch_device)}
        with timed():
            output_base = base_model(**inputs).logits

        peft_model = get_peft_model(base_model, config0, "adapter1").eval()
        with timed():
            output0 = peft_model(**inputs).logits

        # sanity check, outputs are not the same
        assert not torch.allclose(output_base, output0)

        peft_model.add_adapter("adapter2", config1)
        peft_model.set_adapter("adapter2")
        with timed():
            output1 = peft_model(**inputs).logits

        # sanity check, outputs are not the same
        assert not torch.allclose(output_base, output1)

        # set adapter_indices so that it alternates between 0 (base), lora 1, and lora 2
        adapters = ["__base__", "adapter1", "adapter2"]
        inputs["adapter_names"] = [adapters[i % 3] for i in (range(len(inputs["input_ids"])))]
        with timed():
            output_mixed = peft_model.forward(**inputs).logits

        atol, rtol = 1e-4, 1e-4
        assert torch.allclose(output_base[::3], output_mixed[::3], atol=atol, rtol=rtol)
        assert torch.allclose(output0[1::3], output_mixed[1::3], atol=atol, rtol=rtol)
        assert torch.allclose(output1[2::3], output_mixed[2::3], atol=atol, rtol=rtol)

        # Check that the overhead in time added by mixed batches is not too high.
        # To prevent flakiness, we measure mixed inference 3 times and take the lowest value, then compare it to the mean
        # of the non-mixed inference times. We also grant a generous margin of 2x the mean time.
        with timed():
            output_mixed = peft_model.forward(**inputs).logits
        with timed():
            output_mixed = peft_model.forward(**inputs).logits

        time_base, time0, time1, *time_mixed = logs
        time_non_mixed = (time_base + time0 + time1) / 3
        time_mixed = min(time_mixed)

        assert time_mixed < factor * time_non_mixed

        # Measure timing of running base and adapter separately vs using a mixed batch. Note that on CPU, the
        # differences are quite small, so this test requires GPU to avoid flakiness.
        for _ in range(3):
            with timed():
                with peft_model.disable_adapter():
                    peft_model(**{k: v[::3] for k, v in inputs.items()})
                peft_model.set_adapter("adapter1")
                peft_model(**{k: v[1::3] for k, v in inputs.items()})
                peft_model.set_adapter("adapter2")
                peft_model(**{k: v[2::3] for k, v in inputs.items()})

        times_separate = logs[-3:]
        time_separate = sum(times_separate) / 3
        assert time_separate > time_mixed


class TestDynamicDispatch:
    # These are tests for the dynamic dispatch feature for LoRA. We create a custom module and a custom LoRA layer
    # that targets it.

    @pytest.fixture(scope="class")
    def custom_module_cls(self):
        class MyModule(nn.Module):
            # A custom layer that just behaves like an nn.Linear layer but is not an instance of nn.Linear. Therefore,
            # it would normally fail to be targeted.
            def __init__(self):
                super().__init__()
                self.in_features = 10
                self.out_features = 20
                self.weight = nn.Parameter(torch.randn(20, 10))

            def forward(self, x):
                return nn.functional.linear(x, self.weight)

        return MyModule

    @pytest.fixture(scope="class")
    def custom_lora_cls(self):
        from peft.tuners import lora

        class MyLora(lora.Linear):
            # just re-use the lora.Linear code here
            pass

        return MyLora

    @pytest.fixture(scope="class")
    def model_cls(self, custom_module_cls):
        class MyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin0 = nn.Linear(10, 10)
                self.relu = nn.ReLU()
                self.my_module = custom_module_cls()
                self.lin1 = nn.Linear(20, 2)

            def forward(self, x):
                x = self.relu(self.lin0(x))
                x = self.relu(self.my_module(x))
                x = self.lin1(x)
                return x

        return MyModel

    def test_custom_lora_layer_used(self, custom_module_cls, custom_lora_cls, model_cls):
        # check that when we register custom lora layers, they are indeed being used for the intended module
        model = model_cls()
        config = LoraConfig(target_modules=["lin0", "my_module", "lin1"])
        config._register_custom_module({custom_module_cls: custom_lora_cls})

        peft_model = get_peft_model(model, config)
        assert isinstance(peft_model.base_model.model.my_module, custom_lora_cls)
        assert isinstance(peft_model.base_model.model.my_module.base_layer, custom_module_cls)
        # sanity check that the other lora layer types are still the default ones
        assert not isinstance(peft_model.base_model.model.lin0.base_layer, custom_module_cls)
        assert not isinstance(peft_model.base_model.model.lin1.base_layer, custom_module_cls)

    def test_training_works(self, model_cls, custom_module_cls, custom_lora_cls):
        # check that when we train with custom lora layers, they are indeed updated
        model = model_cls()
        config = LoraConfig(target_modules=["lin0", "my_module", "lin1"])
        config._register_custom_module({custom_module_cls: custom_lora_cls})

        peft_model = get_peft_model(model, config)
        sd_before = copy.deepcopy(peft_model.state_dict())
        inputs = torch.randn(16, 10)
        optimizer = torch.optim.SGD(peft_model.parameters(), lr=1e-4)

        for _ in range(5):
            optimizer.zero_grad()
            output = peft_model(inputs)
            loss = output.sum() ** 2
            loss.backward()
            optimizer.step()

        sd_after = peft_model.state_dict()

        # sanity check that for finite results, since nan != nan, which would make the test pass trivially
        for val in sd_before.values():
            assert torch.isfinite(val).all()
        for val in sd_after.values():
            assert torch.isfinite(val).all()

        assert not torch.allclose(
            sd_before["base_model.model.my_module.lora_A.default.weight"],
            sd_after["base_model.model.my_module.lora_A.default.weight"],
        )
        assert not torch.allclose(
            sd_before["base_model.model.my_module.lora_B.default.weight"],
            sd_after["base_model.model.my_module.lora_B.default.weight"],
        )

    def test_saving_and_loading(self, custom_module_cls, custom_lora_cls, model_cls, tmp_path):
        # check that we can successfully save and load the custom lora cls
        torch.manual_seed(0)
        model = model_cls()
        config = LoraConfig(target_modules=["lin0", "my_module", "lin1"])
        config._register_custom_module({custom_module_cls: custom_lora_cls})

        torch.manual_seed(1)
        peft_model = get_peft_model(model, config)

        inputs = torch.randn(5, 10)
        outputs_before = peft_model(inputs)  # does not raise

        sd_before = peft_model.state_dict()
        peft_model.save_pretrained(tmp_path / "lora-custom-module", save_embedding_layers=False)
        del model, peft_model

        torch.manual_seed(0)  # same seed for base model
        model = model_cls()

        # custom lora mapping is not persisted at the moment, so as a workaround this is needed
        config = LoraConfig.from_pretrained(tmp_path / "lora-custom-module")
        config._register_custom_module({custom_module_cls: custom_lora_cls})

        # different seed for adapter to ensure it is not identical just because of seed
        torch.manual_seed(123)
        peft_model = PeftModel.from_pretrained(model, tmp_path / "lora-custom-module", config=config)
        assert isinstance(peft_model.base_model.model.my_module, custom_lora_cls)
        assert isinstance(peft_model.base_model.model.my_module.base_layer, custom_module_cls)

        outputs_after = peft_model(inputs)  # does not raise
        assert torch.allclose(outputs_before, outputs_after)

        sd_after = peft_model.state_dict()
        assert sd_before.keys() == sd_after.keys()
        for key in sd_before.keys():
            assert torch.allclose(sd_before[key], sd_after[key])

    def test_override_lora_linear(self, custom_lora_cls):
        # in this test, we check if users can override default PEFT behavior by supplying a custom lora class that is
        # being used instead of lora.Linear
        with hub_online_once("peft-internal-testing/opt-125m"):
            model = AutoModelForCausalLM.from_pretrained("peft-internal-testing/opt-125m")
        config = LoraConfig(task_type=TaskType.CAUSAL_LM)
        config._register_custom_module({nn.Linear: custom_lora_cls})
        peft_model = get_peft_model(model, config)
        layers = peft_model.base_model.model.model.decoder.layers
        for layer in layers:
            assert isinstance(layer.self_attn.v_proj, custom_lora_cls)
            assert isinstance(layer.self_attn.q_proj, custom_lora_cls)

    def test_custom_lora_layer_issues_warning(self, custom_module_cls, custom_lora_cls, model_cls, recwarn):
        # users will get a warning if they target a layer type that is not officially supported
        model = model_cls()
        config = LoraConfig(target_modules=["lin0", "my_module", "lin1"])
        config._register_custom_module({custom_module_cls: custom_lora_cls})

        get_peft_model(model, config)
        # check warning message
        msg = (
            "Unsupported layer type '<class 'tests.test_custom_models.TestDynamicDispatch.custom_module_cls."
            "<locals>.MyModule'>' encountered, proceed at your own risk."
        )
        assert str(recwarn.list[-1].message) == msg

    def test_target_layer_without_in_features_out_features(self, recwarn):
        # It should be possible for users to target layers even if we cannot determine in_features and out_features.
        # Those are only needed to initialize the LoRA layer via update_layer, so as long as users take care of that,
        # they should be good and not require those attributes to exist
        class MyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(10, 20)

        class MyLora(nn.Module, lora.LoraLayer):
            def __init__(self, base_layer, adapter_name, **kwargs):
                super().__init__()
                lora.LoraLayer.__init__(self, base_layer, **kwargs)
                self._active_adapter = adapter_name

        model = MyModel()
        # check that in_features and out_features attributes don't exist on LSTM
        assert not hasattr(model.lstm, "in_features")
        assert not hasattr(model.lstm, "out_features")

        config = LoraConfig(target_modules=["lstm"])
        config._register_custom_module({nn.LSTM: MyLora})
        peft_model = get_peft_model(model, config)

        # check that custom LoRA layer is correctly applied
        assert isinstance(peft_model.base_model.lstm, MyLora)
        assert isinstance(peft_model.base_model.lstm.base_layer, nn.LSTM)

        # we should still get a warning message
        msg = "Unsupported layer type '<class 'torch.nn.modules.rnn.LSTM'>' encountered, proceed at your own risk."
        assert str(recwarn.list[-1].message) == msg


class TestDefaultTargetModules:
    """Tests that the default target_modules work as expected

    Here we only test DeLoRA, LoRA, and OSF. DeLoRA was chosen since it uses the default implementation in BaseTuner
    that the other PEFT methods share. Testing all PEFT methods would thus be wasteful and it would require some effort
    to patch the correct target module mapping.

    Only LoRA and OSF have custom implementations, thus they are tested here explicitly.
    """

    @pytest.mark.parametrize("config_cls", [DeloraConfig, LoraConfig])
    def test_default_target_modules_not_set_raises(self, config_cls):
        # With a custom model and without explicit target_modules, raise an error
        model = MLP()
        config = config_cls()  # no target modules
        with pytest.raises(ValueError, match="Please specify `target_modules`"):
            get_peft_model(model, config)

    @pytest.mark.parametrize("config_cls", [DeloraConfig, LoraConfig])
    def test_default_target_modules_not_set_model_type_set_raises(self, config_cls):
        # With a transformers-like model but without default target modules, raise an error
        model = MLP()
        # create a mock model_config that mimics transformers
        model_config = MagicMock(return_value="foobar")
        model_config.to_dict.return_value = {"model_type": "foobar"}
        model.config = model_config

        peft_config = config_cls()  # no target modules
        with pytest.raises(ValueError, match="Please specify `target_modules`"):
            get_peft_model(model, peft_config)

    @pytest.mark.parametrize("config_cls", [DeloraConfig, LoraConfig])
    def test_default_target_modules_list_of_str(self, config_cls, monkeypatch):
        # With a transformers-like model and with default target modules as list of str, it works
        from peft.tuners.delora.model import TRANSFORMERS_MODELS_TO_DELORA_TARGET_MODULES_MAPPING
        from peft.tuners.lora.model import TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING

        model = MLP()
        # create a mock model_config that mimics transformers
        model_config = MagicMock()
        model_config.to_dict.return_value = {"model_type": "foobar"}
        model.config = model_config
        monkeypatch.setitem(TRANSFORMERS_MODELS_TO_DELORA_TARGET_MODULES_MAPPING, "foobar", ["lin0"])
        monkeypatch.setitem(TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING, "foobar", ["lin0"])

        peft_config = config_cls()  # no target modules
        model = get_peft_model(model, peft_config)
        assert model.targeted_module_names == ["lin0"]
        assert model.peft_config["default"].target_modules == {"lin0"}

    @pytest.mark.parametrize("config_cls", [DeloraConfig, LoraConfig])
    def test_default_target_modules_str(self, config_cls, monkeypatch):
        # With a transformers-like model and with default target modules as a str, it works
        from peft.tuners.delora.model import TRANSFORMERS_MODELS_TO_DELORA_TARGET_MODULES_MAPPING
        from peft.tuners.lora.model import TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING

        model = MLP()
        # create a mock model_config that mimics transformers
        model_config = MagicMock()
        model_config.to_dict.return_value = {"model_type": "foobar"}
        model.config = model_config
        monkeypatch.setitem(TRANSFORMERS_MODELS_TO_DELORA_TARGET_MODULES_MAPPING, "foobar", "lin0")
        monkeypatch.setitem(TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING, "foobar", "lin0")

        peft_config = config_cls()  # no target modules
        model = get_peft_model(model, peft_config)
        assert model.targeted_module_names == ["lin0"]
        assert model.peft_config["default"].target_modules == "lin0"

    def test_default_target_modules_osf(self):
        # OSF defaults to targeting all linear layers
        model = MLP()
        config = OSFConfig()  # no target modules
        model = get_peft_model(model, config)
        assert model.targeted_module_names == ["lin0", "lin1"]
        assert model.peft_config["default"].target_modules == {"lin0", "lin1"}


def get_tiny_llama():
    config = LlamaConfig(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    return LlamaForCausalLM(config)


@pytest.fixture(scope="class")
def fsdp_process_group():
    # robust and minimal FSDP setup
    dist.init_process_group(
        backend="gloo",
        store=dist.HashStore(),
        rank=0,
        world_size=1,
    )
    try:
        yield
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(platform.system() != "Linux", reason="Run FSDP tests only on Linux")
@pytest.mark.skipif(not dist.is_available(), reason="These tests require torch.distributed")
@pytest.mark.usefixtures("fsdp_process_group")
class TestPeftFsdpStateDict:
    """
    Tests with FSDP-wrapped models.

    FSDP is a special case because it wraps the whole module, thus modifying the module structure and state dict.

    This test would be better suited to `test_low_level_api.py` but it's put here because we already have all the
    machinery ready to check each PEFT method.
    """

    transformers_class = MockTransformerWrapper
    torch_device = infer_device()

    def prepare_inputs_for_testing(self):
        X = torch.arange(90).view(9, 10).to(self.torch_device)
        return {"X": X}

    @pytest.mark.parametrize("bias", ["none", "all", "lora_only"])
    @pytest.mark.parametrize("adapter_name", ["default", "other"])
    @pytest.mark.parametrize("pass_state_dict", [False, True])
    def test_save_load_roundtrip_fsdp_auto_wrapped(self, bias, adapter_name, pass_state_dict):
        # Nested FSDP wrappers disappear from state dict keys, including trainable bias keys, see #3876.
        config = LoraConfig(target_modules=["lin0", "lin1"], bias=bias, init_lora_weights=False)
        model = self.transformers_class.from_pretrained("MLP").to(self.torch_device)
        model = get_peft_model(model, config, adapter_name=adapter_name).eval()
        expected_state = {
            key: value.detach().clone()
            for key, value in get_peft_model_state_dict(model, adapter_name=adapter_name).items()
        }
        model = FSDP(
            model,
            use_orig_params=True,
            device_id=self.torch_device,
            auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls={MLP}),
        )
        inputs = self.prepare_inputs_for_testing()
        with torch.no_grad():
            output_before = model(**inputs)
        if pass_state_dict:
            state_dict = get_peft_model_state_dict(
                model.module, state_dict=model.state_dict(), adapter_name=adapter_name
            )
        else:
            state_dict = get_peft_model_state_dict(model, adapter_name=adapter_name)
        assert state_dict.keys() == expected_state.keys()
        for key in expected_state:
            torch.testing.assert_close(state_dict[key], expected_state[key])
        del model

        # from_pretrained sets the seed, so with init_lora_weights=False this model would start from the same weights
        config = LoraConfig(target_modules=["lin0", "lin1"], bias=bias)
        model = self.transformers_class.from_pretrained("MLP").to(self.torch_device)
        model = get_peft_model(model, config, adapter_name=adapter_name).eval()
        with torch.no_grad():
            assert not torch.allclose(model(**inputs), output_before)
        set_peft_model_state_dict(model, state_dict, adapter_name=adapter_name)
        with torch.no_grad():
            torch.testing.assert_close(model(**inputs), output_before)

    @pytest.mark.parametrize(
        "auto_wrap_policy", [None, partial(transformer_auto_wrap_policy, transformer_layer_cls={LlamaModel})]
    )
    @pytest.mark.parametrize("save_embedding_layers", ["auto", True])
    def test_save_embedding_layers(self, auto_wrap_policy, save_embedding_layers):
        model = get_tiny_llama().to(self.torch_device)
        model = get_peft_model(model, LoraConfig(r=2, target_modules=r".*self_attn\.q_proj|model\.embed_tokens"))
        expected_keys = get_peft_model_state_dict(model, save_embedding_layers=True).keys()
        assert "base_model.model.model.embed_tokens.base_layer.weight" in expected_keys  # sanity check

        model = FSDP(model, use_orig_params=True, device_id=self.torch_device, auto_wrap_policy=auto_wrap_policy)
        state_dict = get_peft_model_state_dict(model, save_embedding_layers=save_embedding_layers)
        assert state_dict.keys() == expected_keys

    def test_base_model_state_dict_fsdp_auto_wrapped(self):
        # nested FSDP wrappers are not part of the state dict keys, so the adapter keys must still be filtered out
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(8, 8)

            def forward(self, x):
                return self.lin(x)

        model = get_peft_model(nn.Sequential(Block(), nn.Linear(8, 4)), LoraConfig(r=2, target_modules=["lin"]))
        expected_keys = sorted(get_base_model_state_dict(model))
        assert expected_keys == ["0.lin.bias", "0.lin.weight", "1.bias", "1.weight"]

        model = FSDP(
            model,
            use_orig_params=True,
            device_id=self.torch_device,
            auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls={Block}),
        )
        assert any("_fsdp_wrapped_module" in name for name, _ in model.module.named_modules())  # sanity check
        state_dict = get_base_model_state_dict(model.module)
        assert sorted(state_dict) == expected_keys
        set_base_model_state_dict(model.module, state_dict, strict=True)

    @pytest.mark.parametrize("fsdp_version", [pytest.param(1, id="fsdp1"), pytest.param(2, id="fsdp2")])
    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_save_load_roundtrip_fsdp_wrapped(self, test_name, model_id, config_cls, config_kwargs, fsdp_version):
        # using get_peft_model_state_dict & set_peft_model_state_dict because instead of save_pretrained &
        # from_pretrained because:
        #   1. avoid disk, do everything in memory
        #   2. ensures that this works with PEFT integrations like Transformers, Diffusers
        if config_kwargs.get("target_parameters"):
            pytest.skip("Skipping FSDP + target_paramters because of clash with nn.utils.parametrize on sharded model")
        if (config_cls == DeftConfig) and config_kwargs.get("para"):
            pytest.skip(reason="DEFT with PaRa does not change the base output")

        config_kwargs_init_false = set_init_weights_false(config_cls, config_kwargs)
        config = config_cls(**config_kwargs_init_false)
        torch.manual_seed(0)
        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        model = get_peft_model(model, config).eval()
        if fsdp_version == 1:
            model = FSDP(model, use_orig_params=True, device_id=self.torch_device)

        X = self.prepare_inputs_for_testing()
        with torch.no_grad():
            output_before = model(**X)

        if fsdp_version == 2:
            from torch.distributed.fsdp import fully_shard

            # Save the sharded parameters without requiring every method to support FSDP2 forward hooks.
            fully_shard(model, mesh=init_device_mesh(self.torch_device, (1,)))

        state_dict = get_peft_model_state_dict(model, save_embedding_layers=False)
        assert not any(isinstance(tensor, DTensor) for tensor in state_dict.values())
        del model

        torch.manual_seed(0)
        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        model = get_peft_model(model, config_cls(**config_kwargs)).eval()
        # note: we don't make a sanity check that without setting the state dict, the results differ; this is on
        # purpose, because otherwise we can't check PEFT methods that don't have non-identity inits
        set_peft_model_state_dict(model, state_dict)

        with torch.no_grad():
            output_after = model(**X)
        assert torch.allclose(output_after, output_before)

    def test_load_adapter_into_fsdp_wrapped_model(self):
        # Regression test for loading an adapter directly into an FSDP-wrapped model, see #4223.
        source = get_peft_model(
            nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 2)),
            LoraConfig(r=2, target_modules=["0", "1"], init_lora_weights=False),
        )
        target = get_peft_model(
            nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 2)), LoraConfig(r=2, target_modules=["0", "1"])
        )
        target = FSDP(target, use_orig_params=True, device_id=self.torch_device)

        state_dict = get_peft_model_state_dict(source)
        result = set_peft_model_state_dict(target, state_dict)

        assert not result.unexpected_keys
        source_params = get_peft_model_state_dict(source)
        target_params = get_peft_model_state_dict(target.module)
        assert source_params.keys() == target_params.keys()
        for name in source_params:
            assert torch.allclose(source_params[name].detach().cpu(), target_params[name].detach().cpu())

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    @pytest.mark.parametrize("bias_arg", ["bias_all", "bias_peft_method_only"])
    def test_save_load_roundtrip_fsdp_wrapped_learnable_bias(
        self, test_name, model_id, config_cls, config_kwargs, bias_arg
    ):
        # Same test as test_save_load_roundtrip_fsdp_wrapped, but for the specific case that the bias is
        # learnable. Regarding the `bias` argument, there are normally 3 possibilities:
        # 1. It's not supported: test is skipped
        # 2. `bias="all"`: all bias parameters on the model are made learnable
        # 3. `bias="<peft-method-name>_only", e.g. "lora_only": only the biases on targeted modules are learnable
        if config_kwargs.get("target_parameters"):
            pytest.skip("Skipping FSDP + target_paramters")
        if (config_cls == DeftConfig) and config_kwargs.get("para"):
            pytest.skip(reason="DEFT with PaRa does not change the base output")

        config_kwargs_init_false = set_init_weights_false(config_cls, config_kwargs)
        config = config_cls(**config_kwargs_init_false)
        if not hasattr(config, "bias"):
            pytest.skip(reason="This test requires the PEFT method to support training the bias directly")

        # Manually enable bias learning, don't rely on the test matrix to include an example with bias learning
        # enabled.
        if bias_arg == "bias_peft_method_only":
            # e.g. "lora_only" or "boft_only"
            config.bias = f"{config.peft_type.value.lower()}_only"
        else:
            config.bias = "all"

        torch.manual_seed(0)
        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        model = get_peft_model(model, config).eval()

        # modify the bias
        for name, module in model.named_modules():
            if (bias_arg == "bias_peft_method_only") and not isinstance(module, BaseTunerLayer):
                continue
            if getattr(module, "bias", None) is not None:
                with torch.no_grad():
                    module.bias.data.fill_(1.23)

        model = FSDP(model, use_orig_params=True, device_id=self.torch_device)
        X = self.prepare_inputs_for_testing()
        with torch.no_grad():
            output_before = model(**X)

        state_dict = get_peft_model_state_dict(model, save_embedding_layers=False)
        del model

        torch.manual_seed(0)
        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        model = get_peft_model(model, config_cls(**config_kwargs)).eval()
        # note: we don't make a sanity check that without setting the state dict, the results differ; this is on
        # purpose, because otherwise we can't check PEFT methods that don't have non-identity inits
        set_peft_model_state_dict(model, state_dict)

        with torch.no_grad():
            output_after = model(**X)
        assert torch.allclose(output_after, output_before)


class TestPeftCheckpointWrapperStateDict:
    """
    Tests with models wrapped by torch's checkpoint_wrapper. Like FSDP, it adds a level to the module names but removes
    it from the state dict keys, see #3876.
    """

    transformers_class = MockTransformerWrapper
    torch_device = infer_device()

    def wrap_base_model(self, model):
        base_model_cls = type(model.get_base_model())
        apply_activation_checkpointing(model, check_fn=lambda module: isinstance(module, base_model_cls))
        assert any("_checkpoint_wrapped_module" in name for name, _ in model.named_modules())  # sanity check

    @pytest.mark.parametrize("test_name, model_id, config_cls, config_kwargs", TEST_CASES)
    def test_save_load_roundtrip(self, test_name, model_id, config_cls, config_kwargs):
        config = config_cls(**set_init_weights_false(config_cls, config_kwargs))
        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        model = get_peft_model(model, config).eval()
        expected_state = get_peft_model_state_dict(model, save_embedding_layers=False)
        self.wrap_base_model(model)

        X = torch.arange(90).view(9, 10).to(self.torch_device)
        with torch.no_grad():
            output_before = model(X=X)

        state_dict = get_peft_model_state_dict(model, save_embedding_layers=False)
        assert state_dict.keys() == expected_state.keys()
        for key in expected_state:
            torch.testing.assert_close(state_dict[key], expected_state[key])

        model = self.transformers_class.from_pretrained(model_id).to(self.torch_device)
        model = get_peft_model(model, config_cls(**config_kwargs)).eval()
        self.wrap_base_model(model)
        load_result = set_peft_model_state_dict(model, state_dict)
        assert not load_result.unexpected_keys
        with torch.no_grad():
            torch.testing.assert_close(model(X=X), output_before)

    def test_save_pretrained_and_load_adapter(self, tmp_path):
        config = LoraConfig(target_modules=["lin0"], init_lora_weights=False)
        model = get_peft_model(MLP().to(self.torch_device), config).eval()
        self.wrap_base_model(model)

        X = torch.arange(90).view(9, 10).to(self.torch_device)
        with torch.no_grad():
            output_before = model(X=X)

        model.save_pretrained(tmp_path)
        assert sorted(safe_load_file(tmp_path / "adapter_model.safetensors")) == [
            "base_model.model.lin0.lora_A.weight",
            "base_model.model.lin0.lora_B.weight",
        ]

        load_result = model.load_adapter(tmp_path, adapter_name="other")
        assert not load_result.unexpected_keys
        model.set_adapter("other")
        with torch.no_grad():
            torch.testing.assert_close(model(X=X), output_before)

    @pytest.mark.parametrize("save_embedding_layers", ["auto", True])
    def test_save_embedding_layers(self, save_embedding_layers):
        model = get_tiny_llama().to(self.torch_device)
        model = get_peft_model(model, LoraConfig(r=2, target_modules=r".*self_attn\.q_proj|model\.embed_tokens"))
        expected_keys = get_peft_model_state_dict(model, save_embedding_layers=True).keys()
        assert "base_model.model.model.embed_tokens.base_layer.weight" in expected_keys  # sanity check

        apply_activation_checkpointing(model, check_fn=lambda module: isinstance(module, LlamaModel))
        state_dict = get_peft_model_state_dict(model, save_embedding_layers=save_embedding_layers)
        assert state_dict.keys() == expected_keys

    def test_get_peft_model_on_wrapped_model(self):
        # The adapter layers are marked as trainable by matching parameter names, which contain the wrapper name, with
        # prefixes made for the state dict keys, which don't.
        base_model = nn.Sequential(MLP())
        apply_activation_checkpointing(base_model, check_fn=lambda module: isinstance(module, MLP))
        model = get_peft_model(base_model, LoraConfig(target_modules=["lin0"]))
        assert sorted(name for name, param in model.named_parameters() if param.requires_grad) == [
            "base_model.model.0._checkpoint_wrapped_module.lin0.lora_A.default.weight",
            "base_model.model.0._checkpoint_wrapped_module.lin0.lora_B.default.weight",
        ]
        assert sorted(get_peft_model_state_dict(model)) == [
            "base_model.model.0.lin0.lora_A.weight",
            "base_model.model.0.lin0.lora_B.weight",
        ]


@pytest.mark.skipif(platform.system() != "Linux", reason="Run FSDP tests only on Linux")
@pytest.mark.skipif(not dist.is_available(), reason="These tests require torch.distributed")
@pytest.mark.skipif(
    packaging.version.parse(torch.__version__) < packaging.version.parse("2.6"), reason="FSDP2 requires torch >= 2.6"
)
@pytest.mark.usefixtures("fsdp_process_group")
class TestFsdp2UnshardedParams:
    """
    Changes to `requires_grad` and merges must reach the FSDP2 shards while a forward left unsharded parameters, see
    #3800.
    """

    def get_model(
        self,
        peft_config=None,
        adapter_names=("default",),
        reshard_after_forward=False,
        fsdp_module_names=("lin0",),
    ):
        # imported here, as FSDP2 is public from torch 2.6 on
        from torch.distributed.fsdp import fully_shard

        if peft_config is None:
            # init_lora_weights=False gives lora_B a random (non-zero) initialization, so the delta of an adapter is
            # non-zero and a merge changes the weights.
            peft_config = LoraConfig(target_modules=["lin0", "lin1"], init_lora_weights=False)
        torch.manual_seed(0)
        model = get_peft_model(MLP(), peft_config, adapter_name=adapter_names[0])
        for adapter_name in adapter_names[1:]:
            model.add_adapter(adapter_name, peft_config)
        mesh = init_device_mesh("cpu", (1,))
        # by default, lin0 gets its own FSDP module and lin1 belongs to the root FSDP module, which is the PeftModel
        for name in fsdp_module_names:
            module = model.base_model.model.get_submodule(name)
            fully_shard(module, mesh=mesh, reshard_after_forward=reshard_after_forward)
        fully_shard(model, mesh=mesh, reshard_after_forward=reshard_after_forward)
        return model

    def get_input(self):
        return torch.arange(90).view(9, 10).float()

    def get_lora_params(self, model, adapter_name="default"):
        # called before the first forward, so these are the sharded parameters that FSDP2 keeps
        params = [param for name, param in model.named_parameters() if f"lora_A.{adapter_name}." in name]
        params += [param for name, param in model.named_parameters() if f"lora_B.{adapter_name}." in name]
        assert len(params) == 4
        assert all(isinstance(param, DTensor) for param in params)
        return params

    def test_merge_into_parametrized_weight_raises(self):
        # The check for parametrized tensors before merging must also work when the weights are sharded DTensors.
        from torch.distributed.fsdp import fully_shard

        torch.manual_seed(0)
        base_model = MLP()
        torch.nn.utils.parametrizations.weight_norm(base_model.lin1)
        model = get_peft_model(base_model, LoraConfig(target_modules=["lin0", "lin1"], init_lora_weights=False))
        fully_shard(model, mesh=init_device_mesh("cpu", (1,)))
        assert isinstance(model.base_model.model.lin0.base_layer.weight, DTensor)

        with pytest.raises(ValueError, match=r"`lin1\.base_layer\.weight`"):
            model.merge_adapter()
        # lin0 comes before lin1, but nothing is merged, since the check runs before merging
        assert not model.base_model.model.lin0.merged

    @pytest.mark.parametrize("reshard_after_forward", [False, None])
    def test_disable_adapter_after_backward(self, reshard_after_forward):
        model = self.get_model(reshard_after_forward=reshard_after_forward)
        X = self.get_input()
        lora_params = self.get_lora_params(model)

        model(X).sum().backward()  # the backward reshards all FSDP modules
        with torch.no_grad(), model.disable_adapter():
            model(X)
        assert all(param.requires_grad for param in lora_params)

        for _ in range(2):
            for param in lora_params:
                param.grad = None
            model(X).sum().backward()
            assert all(param.grad is not None for param in lora_params)

    @pytest.mark.parametrize("reshard_after_forward", [False, None])
    def test_disable_adapter_after_forward_keeps_unsharded_params(self, reshard_after_forward):
        # A reference pass between the forward and the backward runs on the parameters that the forward left
        # registered, so exiting the context doesn't reshard and the backward reuses them, see #3800.
        model = self.get_model(reshard_after_forward=reshard_after_forward)
        X = self.get_input()
        lora_params = self.get_lora_params(model)

        output = model(X)
        registered_params = dict(model.named_parameters())
        with torch.no_grad(), model.disable_adapter():
            model(X)
        assert all(param is registered_params[name] for name, param in model.named_parameters())

        output.sum().backward()
        assert all(param.grad is not None for param in lora_params)

        # The backward resharded the FSDP modules, so the next forward unshards them again and the new unsharded
        # parameters take `requires_grad` from the shards. Clearing the gradients checks that this step trains the
        # adapters too, i.e. that skipping the reshard on exit didn't leave the shards frozen.
        for param in lora_params:
            param.grad = None
        model(X).sum().backward()
        assert all(param.grad is not None for param in lora_params)

    @pytest.mark.parametrize("adapter_name, requires_grad", [("default", False), ("other", True)])
    def test_disable_adapter_after_forward_sets_requires_grad_on_shards(self, adapter_name, requires_grad):
        # Exiting the context makes the active adapter trainable and the others frozen, as without FSDP. If that
        # changes `requires_grad`, it has to reach the shards while the unsharded parameters are registered, see #3800.
        model = self.get_model(adapter_names=("default", "other"))
        X = self.get_input()
        default_params = self.get_lora_params(model, "default")
        other_params = self.get_lora_params(model, "other")

        model.set_requires_grad(adapter_name, requires_grad=requires_grad)
        with torch.no_grad():
            model(X)
        with torch.no_grad(), model.disable_adapter():
            model(X)
        assert all(param.requires_grad for param in default_params)
        assert not any(param.requires_grad for param in other_params)

    def test_set_requires_grad_after_forward(self):
        model = self.get_model()
        lora_params = self.get_lora_params(model)

        with torch.no_grad():
            model(self.get_input())
        model.set_requires_grad("default", requires_grad=False)
        assert not any(param.requires_grad for param in lora_params)

    def test_set_adapter_after_forward(self):
        model = self.get_model(adapter_names=("default", "other"))
        default_params = self.get_lora_params(model, "default")
        other_params = self.get_lora_params(model, "other")

        with torch.no_grad():
            model(self.get_input())
        model.set_adapter("other")
        assert all(param.requires_grad for param in other_params)
        assert not any(param.requires_grad for param in default_params)

    def test_set_adapter_after_merge_keeps_training_new_adapter(self):
        # Regression test for #3872: set_adapter() reshards before base_model.set_adapter() unmerges a merged
        # layer, so the reshard is skipped (resharding a merged layer would drop the merge) and the new adapter's
        # requires_grad=True lands on a transient unsharded copy instead of the FSDP2 shard. The first backward
        # still trains the new adapter through that unsharded copy, but it also reshards, so a second backward
        # gathers from the shard, where the new adapter is still frozen, and silently trains nothing.
        model = self.get_model(adapter_names=("default", "other"))
        other_params = self.get_lora_params(model, "other")
        X = self.get_input()

        with torch.no_grad():
            model(X)
        model.merge_adapter()
        model.set_adapter("other")

        for _ in range(3):
            for param in other_params:
                param.grad = None
            loss = model(X).sum()
            assert loss.requires_grad, "no trainable adapter is active"
            loss.backward()
            assert all(param.grad is not None for param in other_params)

    @pytest.mark.parametrize("merged_name, other_name", [("lin0", "lin1"), ("lin1", "lin0")])
    def test_set_requires_grad_with_merged_layer_in_other_fsdp_module(self, merged_name, other_name):
        # a merged layer only keeps the FSDP module that shards its parameters from resharding
        model = self.get_model()
        other_params = [param for name, param in model.named_parameters() if f".{other_name}.lora_" in name]
        assert len(other_params) == 2

        with torch.no_grad():
            model(self.get_input())
        model.base_model.model.get_submodule(merged_name).merge()
        model.set_requires_grad("default", requires_grad=False)
        assert not any(param.requires_grad for param in other_params)

    @pytest.mark.parametrize("operation", ["disable_adapter", "set_requires_grad", "set_adapter"])
    # FSDP wrapping by size can also give the base layer inside a LoRA layer its own FSDP module
    @pytest.mark.parametrize("fsdp_module_names", [("lin0",), ("lin0.base_layer", "lin0")])
    def test_merged_after_forward_keeps_base_weights(self, operation, fsdp_module_names):
        # A merge after a forward goes into the unsharded parameters. Resharding would drop it, and the unmerge would
        # then subtract the delta from the sharded base weights.
        model = self.get_model(adapter_names=("default", "other"), fsdp_module_names=fsdp_module_names)
        base_weights = {
            name: model.base_model.model.get_submodule(name).base_layer.weight.full_tensor().clone()
            for name in ("lin0", "lin1")
        }

        with torch.no_grad():
            model(self.get_input())
        model.merge_adapter()
        if operation == "disable_adapter":
            with model.disable_adapter():
                pass
        elif operation == "set_requires_grad":
            model.set_requires_grad("default")
        else:
            model.set_adapter("other")  # unmerges first
        if model.base_model.model.lin0.merged:
            model.unmerge_adapter()

        state_dict = model.state_dict()  # reshards, so this returns the sharded weights
        for name, base_weight in base_weights.items():
            weight = state_dict[f"base_model.model.{name}.base_layer.weight"].full_tensor()
            assert torch.allclose(weight, base_weight, atol=1e-6)

    def test_merge_after_forward_reaches_shards(self):
        # A merge after a forward goes into the unsharded parameters, which the next reshard drops without writing
        # them back, so the merged weights never reach the shards that FSDP2 keeps, see #3800.
        model = self.get_model()
        names = ("lin0", "lin1")
        base_weights = {
            name: model.base_model.model.get_submodule(name).base_layer.weight.full_tensor().clone() for name in names
        }
        deltas = {
            name: model.base_model.model.get_submodule(name).get_delta_weight("default").full_tensor().clone()
            for name in names
        }
        assert any(delta.abs().sum() > 0 for delta in deltas.values())

        with torch.no_grad():
            model(self.get_input())
        model.merge_adapter()

        # the state dict is gathered from the shards, so it only contains the merged weights if the merge reached them
        state_dict = model.state_dict()
        for name in names:
            weight = state_dict[f"base_model.model.{name}.base_layer.weight"].full_tensor()
            assert torch.allclose(weight, base_weights[name] + deltas[name], atol=1e-6)

    def test_unmerge_after_forward_reaches_shards(self):
        # The unmerge has to subtract the delta from the shards as well, otherwise the next reshard brings the merged
        # weights back, see #3800.
        model = self.get_model()
        names = ("lin0", "lin1")
        base_weights = {
            name: model.base_model.model.get_submodule(name).base_layer.weight.full_tensor().clone() for name in names
        }

        model.merge_adapter()
        with torch.no_grad():
            model(self.get_input())  # the forward leaves the unsharded parameters registered
        model.unmerge_adapter()

        state_dict = model.state_dict()  # reshards, so this returns the sharded weights
        for name in names:
            weight = state_dict[f"base_model.model.{name}.base_layer.weight"].full_tensor()
            assert torch.allclose(weight, base_weights[name], atol=1e-6)

    @pytest.mark.parametrize("reshard_after_forward", [False, None])
    @pytest.mark.parametrize(
        "get_config, safe_merge",
        [
            pytest.param(
                lambda: LoraConfig(target_modules=["lin0", "lin1"], init_lora_weights=False), False, id="lora"
            ),
            pytest.param(
                lambda: LoraConfig(target_modules=["lin0", "lin1"], init_lora_weights=False),
                True,
                id="lora-safe-merge",
            ),
            pytest.param(
                lambda: LoraConfig(target_modules=["lin0", "lin1"], init_lora_weights=False, use_dora=True),
                False,
                id="dora",
            ),
            pytest.param(
                lambda: LoraConfig(target_modules=["lin0", "lin1"], init_lora_weights=False, use_dora=True),
                True,
                id="dora-safe-merge",
            ),
            pytest.param(
                lambda: IA3Config(
                    target_modules=["lin0", "lin1"], feedforward_modules=["lin1"], init_ia3_weights=False
                ),
                False,
                id="ia3",
            ),
            pytest.param(
                lambda: IA3Config(
                    target_modules=["lin0", "lin1"], feedforward_modules=["lin1"], init_ia3_weights=False
                ),
                True,
                id="ia3-safe-merge",
            ),
        ],
    )
    def test_merge_and_unmerge_reach_shards(self, get_config, safe_merge, reshard_after_forward):
        # Merging under FSDP2 has to change the sharded base weights, not just report `merged=True`, and the unmerge
        # has to restore the base weights without subtracting a delta that was never added, see #3800 and #3839.
        X = self.get_input()

        torch.manual_seed(0)
        plain = get_peft_model(MLP(), get_config()).eval()
        with torch.no_grad():
            out_base = plain(X)
            plain.merge_adapter(safe_merge=safe_merge)
            out_merged = plain(X)
            assert torch.allclose(out_merged, out_base, atol=1e-4)
        plain_state_dict = plain.state_dict()

        model = self.get_model(peft_config=get_config(), reshard_after_forward=reshard_after_forward).eval()
        base_weights = {
            name: param.full_tensor().clone()
            for name, param in model.state_dict().items()
            if name.endswith(".base_layer.weight")
        }
        with torch.no_grad():
            model(X)  # leaves the unsharded parameters registered
            model.merge_adapter(safe_merge=safe_merge)
            out = model(X)
            assert model.base_model.model.lin0.merged
            assert model.base_model.model.lin1.merged

        # the state dict is gathered from the shards, so it only contains the merged weights if the merge reached them
        state_dict = model.state_dict()
        assert state_dict.keys() == plain_state_dict.keys()
        for name in base_weights:
            assert torch.allclose(state_dict[name].full_tensor(), plain_state_dict[name], atol=1e-5), name
        assert torch.allclose(out, out_merged, atol=1e-4)

        with torch.no_grad():
            model.unmerge_adapter()
            assert not model.base_model.model.lin0.merged
            out = model(X)

        state_dict = model.state_dict()
        assert state_dict.keys() == plain_state_dict.keys()
        for name, base_weight in base_weights.items():
            assert torch.allclose(state_dict[name].full_tensor(), base_weight, atol=1e-5), name
        assert torch.allclose(out, out_base, atol=1e-4)

    @pytest.mark.parametrize("reshard_after_forward", [False, None])
    @pytest.mark.parametrize(
        "get_config",
        [
            pytest.param(lambda: LoraConfig(target_modules=["lin0", "lin1"], init_lora_weights=False), id="lora"),
            pytest.param(
                lambda: LoraConfig(target_modules=["lin0", "lin1"], init_lora_weights=False, use_dora=True), id="dora"
            ),
            pytest.param(
                lambda: IA3Config(
                    target_modules=["lin0", "lin1"], feedforward_modules=["lin1"], init_ia3_weights=False
                ),
                id="ia3",
            ),
        ],
    )
    def test_disable_adapter_unmerges_merged_layers(self, get_config, reshard_after_forward):
        # With the merged weights in the FSDP2 shards, entering `disable_adapter()` unmerges first, so that the
        # context forwards the true base weights and the unmerge reaches the sharded parameters.
        X = self.get_input()

        torch.manual_seed(0)
        plain = get_peft_model(MLP(), get_config()).eval()
        with torch.no_grad(), plain.disable_adapter():
            out_base = plain(X)
        with torch.no_grad():
            out_adapter = plain(X)
        assert not torch.allclose(out_adapter, out_base, atol=1e-4)

        model = self.get_model(peft_config=get_config(), reshard_after_forward=reshard_after_forward).eval()
        base_weights = {
            name: param.full_tensor().clone()
            for name, param in model.state_dict().items()
            if name.endswith(".base_layer.weight")
        }
        with torch.no_grad():
            model(X)  # leaves the unsharded parameters registered
            model.merge_adapter()
            with model.disable_adapter():
                out_disabled = model(X)
            assert torch.allclose(out_disabled, out_base, atol=1e-4)
            assert not model.base_model.model.lin0.merged
            out_enabled = model(X)

        # the unmerge of the merged layers reached the shards, i.e. the base weights are back in the state dict
        state_dict = model.state_dict()
        for name, base_weight in base_weights.items():
            assert torch.allclose(state_dict[name].full_tensor(), base_weight, atol=1e-5), name
        assert torch.allclose(out_enabled, out_adapter, atol=1e-4)

    @pytest.mark.parametrize(
        "model_factory, wrap_name, config, X",
        [
            pytest.param(
                ModelEmbConv1D,
                "emb",
                LoraConfig(target_modules=["emb", "conv1d", "lin0"], init_lora_weights=False),
                torch.arange(90).view(9, 10),
                id="lora-embedding-conv1d",
            ),
            pytest.param(
                ModelConv2D,
                "conv2d",
                LoraConfig(target_modules=["conv2d"], init_lora_weights=False),
                torch.rand(2, 45),
                id="lora-conv2d",
            ),
        ],
    )
    def test_merge_reaches_shards_embedding_and_conv(self, model_factory, wrap_name, config, X):
        # The merge has to reach the FSDP2 sharded parameters also for `Embedding` and convolutional layers, not only
        # `Linear`. DoRA and (IA)^3 are not parametrized here, as their conv merge is not supported yet, so it raises
        # instead of silently leaving the weights unchanged as before.
        # imported here, as FSDP2 is public from torch 2.6 on
        from torch.distributed.fsdp import fully_shard

        torch.manual_seed(0)
        plain = get_peft_model(model_factory(), config).eval()
        with torch.no_grad():
            plain.merge_adapter()
            out_merged = plain(X)
        plain_merged_state_dict = plain.state_dict()

        torch.manual_seed(0)
        model = get_peft_model(model_factory(), config).eval()
        mesh = init_device_mesh("cpu", (1,))
        fully_shard(model.base_model.model.get_submodule(wrap_name), mesh=mesh, reshard_after_forward=False)
        fully_shard(model, mesh=mesh, reshard_after_forward=False)
        base_weights = {
            name: param.full_tensor().clone()
            for name, param in model.state_dict().items()
            if name.endswith(".base_layer.weight")
        }
        with torch.no_grad():
            model(X)  # leaves the unsharded parameters registered
            model.merge_adapter()
            out = model(X)

        state_dict = model.state_dict()
        assert state_dict.keys() == plain_merged_state_dict.keys()
        for name in base_weights:
            assert torch.allclose(state_dict[name].full_tensor(), plain_merged_state_dict[name], atol=1e-5), name
        assert torch.allclose(out, out_merged, atol=1e-4)

        with torch.no_grad():
            model.unmerge_adapter()
        state_dict = model.state_dict()
        assert state_dict.keys() == plain_merged_state_dict.keys()
        for name, base_weight in base_weights.items():
            assert torch.allclose(state_dict[name].full_tensor(), base_weight, atol=1e-5), name


class TestCombineActiveAndMergedAdapters:
    # Active adapters determines the computation. Within each layer, merge selections must include either none or all of
    # its applicable active adapters, in the same logical order. These tests currently only check vanilla LoRA, as the
    # logic sits one abstraction layer above the specific PEFT method.
    torch_device = infer_device()
    # Merging changes float32 operation order, so outputs can differ slightly even for the same adapter selection.
    atol, rtol = 1e-5, 1e-5

    @pytest.fixture
    def X(self):
        return torch.randn(9, 10).to(self.torch_device)

    @pytest.fixture
    def base_model(self):
        torch.manual_seed(0)
        return MLP().eval().to(self.torch_device)

    @pytest.fixture
    def base_output(self, base_model, X):
        with torch.inference_mode():
            return base_model(X)

    @pytest.fixture
    def model(self, base_model):
        config0 = LoraConfig(init_lora_weights=False, target_modules=["lin0", "lin1"])
        config1 = LoraConfig(init_lora_weights=False, target_modules=["lin0"])
        config2 = LoraConfig(init_lora_weights=False, target_modules=["lin0"])

        base_model = copy.deepcopy(base_model)  # ensure we don't mutate the base model
        model = get_peft_model(base_model, config0, adapter_name="adapter0")
        model.add_adapter("adapter1", config1)
        model.add_adapter("adapter2", config2)
        return model.eval()

    @pytest.fixture
    @torch.inference_mode()
    def outputs(self, model, X, base_output):
        names = model.peft_config.keys()
        outputs = {(): base_output}
        active = list(model.active_adapters)
        # Keep separate references for each order, including when generalized to non-commutative methods.
        for size in range(1, len(names) + 1):
            for adapters in itertools.permutations(names, size):
                model.base_model.set_adapter(list(adapters))
                outputs[adapters] = model(X)
        model.base_model.set_adapter(active)
        return outputs

    def get_tuner_layers(self, model):
        return {
            name: layer for name, layer in model.get_base_model().named_modules() if isinstance(layer, BaseTunerLayer)
        }

    def check_output_and_state(self, model, X, expected, active, merged):
        assert torch.allclose(model(X), expected, atol=self.atol, rtol=self.rtol)
        assert model.active_adapters == active
        assert {name: layer.merged_adapters for name, layer in self.get_tuner_layers(model).items()} == merged
        assert model.merged_adapters == sorted({adapter for adapters in merged.values() for adapter in adapters})

    def snapshot_state(self, model):
        # snapshot is a  tuple of:
        # 0. weight clones
        # 1. model active adapters
        # 2. mapping of module name to its active adapters
        # 3. mapping of module name to its merged adapters
        return (
            {name: tensor.detach().clone() for name, tensor in model.state_dict().items()},
            list(model.active_adapters),
            {name: list(layer.active_adapters) for name, layer in self.get_tuner_layers(model).items()},
            {name: list(layer.merged_adapters) for name, layer in self.get_tuner_layers(model).items()},
        )

    def check_unchanged(self, model, snapshot_before):
        weights_before, active_adapters_before, layer_active_mapping_before, layer_merged_mapping_before = (
            snapshot_before
        )
        current = model.state_dict()

        assert current.keys() == weights_before.keys()
        for name, expected in weights_before.items():
            assert torch.equal(current[name], expected), name
        assert model.active_adapters == active_adapters_before

        layer_active_mapping_current = {
            name: layer.active_adapters for name, layer in self.get_tuner_layers(model).items()
        }
        assert layer_active_mapping_current == layer_active_mapping_before

        layer_merged_mapping_current = {
            name: layer.merged_adapters for name, layer in self.get_tuner_layers(model).items()
        }
        assert layer_merged_mapping_current == layer_merged_mapping_before

        all_merged_adapters_before = sorted(
            {adapter for adapters in layer_merged_mapping_before.values() for adapter in adapters}
        )
        assert model.merged_adapters == all_merged_adapters_before

    def check_rejected_merge(self, model, X, expected, requested, msg, safe_merge):
        before_snapshot = self.snapshot_state(model)
        with pytest.raises(ValueError, match=re.escape(msg)):
            model.merge_adapter(requested, safe_merge=safe_merge)

        self.check_unchanged(model, before_snapshot)
        assert torch.allclose(model(X), expected, atol=self.atol, rtol=self.rtol)

    def test_sanity_checks(self, outputs):
        # Every selected composition must affect the output. Distinguish the references needed to detect retained
        # or omitted adapters, without requiring different orders of commuting adapters to produce different outputs.
        for adapters, output in outputs.items():
            if adapters:
                assert not torch.allclose(output, outputs[()], atol=self.atol, rtol=self.rtol), adapters

        for left, right in [
            (("adapter0",), ("adapter1",)),
            (("adapter0",), ("adapter2",)),
            (("adapter1",), ("adapter2",)),
            (("adapter0", "adapter1"), ("adapter0",)),
            (("adapter0", "adapter1"), ("adapter1",)),
            (("adapter1", "adapter2"), ("adapter1",)),
            (("adapter1", "adapter2"), ("adapter2",)),
            (("adapter0", "adapter1", "adapter2"), ("adapter0", "adapter1")),
            (("adapter0", "adapter1", "adapter2"), ("adapter0", "adapter2")),
            (("adapter0", "adapter1", "adapter2"), ("adapter1", "adapter2")),
        ]:
            assert not torch.allclose(outputs[left], outputs[right], atol=self.atol, rtol=self.rtol)

    @pytest.mark.parametrize(
        "requested, duplicates",
        [
            pytest.param(["adapter0", "adapter1", "adapter0"], ["adapter0"], id="repeated-first"),
            pytest.param(["adapter0", "adapter1", "adapter1"], ["adapter1"], id="repeated-last"),
            pytest.param(
                ["adapter1", "adapter1", "adapter0", "adapter0"], ["adapter0", "adapter1"], id="repeated-both"
            ),
        ],
    )
    @pytest.mark.parametrize("already_merged", [False, True], ids=["unmerged", "merged"])
    @pytest.mark.parametrize("operation", ["set_adapter", "merge_adapter", "merge_and_unload"])
    def test_duplicate_adapter_names_rejected(self, model, requested, duplicates, already_merged, operation):
        model.base_model.set_adapter(["adapter0", "adapter1"])
        if already_merged:
            model.merge_adapter()
        before = self.snapshot_state(model)
        requires_grad = {name: parameter.requires_grad for name, parameter in model.named_parameters()}

        msg = f"Adapter names must be unique. Duplicate adapter names: {duplicates}."
        with pytest.raises(ValueError, match=re.escape(msg)):
            if operation == "set_adapter":
                model.base_model.set_adapter(requested)
            else:
                getattr(model, operation)(adapter_names=requested)

        self.check_unchanged(model, before)
        assert {name: parameter.requires_grad for name, parameter in model.named_parameters()} == requires_grad

    @pytest.mark.parametrize("operation", ["merge_adapter", "merge_and_unload"])
    def test_duplicate_default_selection_rejected(self, model, operation):
        model.base_model.set_adapter(["adapter0", "adapter1"])
        model.merge_adapter()
        # Direct state manipulation can bypass set_adapter; default merge selections still need validation.
        model.base_model.active_adapter = ["adapter0", "adapter1", "adapter0"]
        before = self.snapshot_state(model)

        msg = "Adapter names must be unique. Duplicate adapter names: ['adapter0']."
        with pytest.raises(ValueError, match=re.escape(msg)):
            getattr(model, operation)()

        self.check_unchanged(model, before)

    @pytest.mark.parametrize("safe_merge", [False, True])
    @pytest.mark.parametrize("use_default_selection", [False, True])
    @pytest.mark.parametrize(
        "active, merged",
        [
            (["adapter0"], {"lin0": ["adapter0"], "lin1": ["adapter0"]}),
            (["adapter1"], {"lin0": ["adapter1"], "lin1": []}),
            (["adapter0", "adapter1"], {"lin0": ["adapter0", "adapter1"], "lin1": ["adapter0"]}),
            (["adapter1", "adapter0"], {"lin0": ["adapter1", "adapter0"], "lin1": ["adapter0"]}),
            (
                ["adapter0", "adapter1", "adapter2"],
                {"lin0": ["adapter0", "adapter1", "adapter2"], "lin1": ["adapter0"]},
            ),
            (
                ["adapter2", "adapter1", "adapter0"],
                {"lin0": ["adapter2", "adapter1", "adapter0"], "lin1": ["adapter0"]},
            ),
        ],
    )
    def test_merge_and_unmerge_active_adapters(
        self, model, outputs, X, active, merged, use_default_selection, safe_merge
    ):
        model.base_model.set_adapter(active)
        requested = None if use_default_selection else active
        model.merge_adapter(requested, safe_merge=safe_merge)
        self.check_output_and_state(model, X, outputs[tuple(active)], active, merged)

        # Exercise unmerge directly, before a disabled forward has a chance to unmerge implicitly.
        model.unmerge_adapter()
        self.check_output_and_state(model, X, outputs[tuple(active)], active, {"lin0": [], "lin1": []})
        model.base_model.set_adapter([])
        self.check_output_and_state(model, X, outputs[()], [], {"lin0": [], "lin1": []})

    @pytest.mark.parametrize("safe_merge", [False, True])
    @pytest.mark.parametrize("already_merged", [False, True])
    @pytest.mark.parametrize(
        "active, requested, inactive",
        [
            (["adapter0"], ["adapter1"], ["adapter1"]),
            (["adapter1"], ["adapter0"], ["adapter0"]),
            (["adapter0"], ["adapter0", "adapter1"], ["adapter1"]),
            (["adapter0", "adapter1"], ["adapter1", "adapter2"], ["adapter2"]),
            ([], ["adapter1"], ["adapter1"]),
        ],
    )
    def test_reject_inactive_adapters(
        self, model, outputs, X, active, requested, inactive, already_merged, safe_merge
    ):
        model.base_model.set_adapter(active)
        if already_merged and active:
            model.merge_adapter(active)
        msg = (
            f"Cannot merge inactive adapter(s) {inactive}. Active adapters are {active}. "
            "Activate the adapters with set_adapter() before merging."
        )
        self.check_rejected_merge(model, X, outputs[tuple(active)], requested, msg, safe_merge)

    @pytest.mark.parametrize("safe_merge", [False, True])
    @pytest.mark.parametrize("already_merged", [False, True])
    @pytest.mark.parametrize(
        "active, requested",
        [
            (["adapter0", "adapter1"], ["adapter0"]),
            (["adapter0", "adapter1"], ["adapter1"]),
            (["adapter1", "adapter0"], ["adapter0"]),
            (["adapter0", "adapter1", "adapter2"], ["adapter0", "adapter1"]),
        ],
    )
    def test_reject_partial_merge(self, model, outputs, X, active, requested, already_merged, safe_merge):
        model.base_model.set_adapter(active)
        if already_merged:
            model.merge_adapter(active)
        msg = (
            f"Cannot partially merge active adapters in layer 'lin0': requested {requested}, "
            f"but active adapters are {active}."
        )
        self.check_rejected_merge(model, X, outputs[tuple(active)], requested, msg, safe_merge)

    @pytest.mark.parametrize("safe_merge", [False, True])
    @pytest.mark.parametrize("already_merged", [False, True])
    @pytest.mark.parametrize(
        "active, requested",
        [
            (["adapter0", "adapter1"], ["adapter1", "adapter0"]),
            (["adapter0", "adapter1", "adapter2"], ["adapter2", "adapter1", "adapter0"]),
        ],
    )
    def test_reject_different_merge_order(self, model, outputs, X, active, requested, already_merged, safe_merge):
        # LoRA could commute, but the API consistently requires the active composition order within each layer.
        model.base_model.set_adapter(active)
        if already_merged:
            model.merge_adapter(active)
        msg = (
            "Cannot merge adapters in a different order from the active adapters in layer 'lin0': requested "
            f"{requested}, but active adapters are {active}."
        )
        self.check_rejected_merge(model, X, outputs[tuple(active)], requested, msg, safe_merge)

    @pytest.mark.parametrize("active", [["adapter0"], ["adapter1"], ["adapter0", "adapter1"]])
    def test_disable_merged_adapters_restores_selected_output(self, model, outputs, X, active):
        model.base_model.set_adapter(active)
        model.merge_adapter()
        with model.disable_adapter():
            assert torch.allclose(model(X), outputs[()], atol=self.atol, rtol=self.rtol)
            assert model.active_adapters == active

        # Disabling may unmerge; restoring the selected computation does not require restoring merged state.
        assert torch.allclose(model(X), outputs[tuple(active)], atol=self.atol, rtol=self.rtol)
        assert model.active_adapters == active

    @pytest.mark.parametrize("use_public_api", [False, True])
    def test_switch_and_merge_adapter(self, model, outputs, X, use_public_api):
        # set_adapter(0), merge_adapter(0), set_adapter(1), merge_adapter(1) is a valid sequence.
        set_adapter = model.set_adapter if use_public_api else model.base_model.set_adapter
        set_adapter("adapter0")
        model.merge_adapter(["adapter0"])
        self.check_output_and_state(
            model, X, outputs[("adapter0",)], ["adapter0"], {"lin0": ["adapter0"], "lin1": ["adapter0"]}
        )

        set_adapter("adapter1")
        self.check_output_and_state(model, X, outputs[("adapter1",)], ["adapter1"], {"lin0": [], "lin1": []})
        model.merge_adapter(["adapter1"])
        self.check_output_and_state(model, X, outputs[("adapter1",)], ["adapter1"], {"lin0": ["adapter1"], "lin1": []})

    def test_switch_and_merge_multiple_adapters(self, model, outputs, X):
        # Same as test_switch_and_merge_adapter but with multiple adapters
        model.base_model.set_adapter(["adapter0", "adapter1"])
        model.merge_adapter()
        model.base_model.set_adapter(["adapter1", "adapter2"])
        self.check_output_and_state(
            model, X, outputs[("adapter1", "adapter2")], ["adapter1", "adapter2"], {"lin0": [], "lin1": []}
        )
        model.merge_adapter()
        self.check_output_and_state(
            model,
            X,
            outputs[("adapter1", "adapter2")],
            ["adapter1", "adapter2"],
            {"lin0": ["adapter1", "adapter2"], "lin1": []},
        )

    @pytest.mark.parametrize("active", [["adapter0"], ["adapter0", "adapter1"], ["adapter1", "adapter0"]])
    @pytest.mark.parametrize("use_default_selection", [False, True])
    def test_repeated_merge_is_noop(self, model, outputs, X, active, use_default_selection):
        model.base_model.set_adapter(active)
        requested = None if use_default_selection else active
        model.merge_adapter(requested)
        before = self.snapshot_state(model)
        with pytest.warns(UserWarning, match="All adapters are already merged, nothing to do"):
            model.merge_adapter(requested)
        self.check_unchanged(model, before)
        assert torch.allclose(model(X), outputs[tuple(active)], atol=self.atol, rtol=self.rtol)

    @pytest.mark.parametrize(
        "active, already_merged",
        [([], False), (["adapter0"], False), (["adapter0", "adapter1"], False), (["adapter0", "adapter1"], True)],
    )
    def test_empty_merge_selection_is_noop(self, model, outputs, X, active, already_merged):
        model.base_model.set_adapter(active)
        if already_merged:
            model.merge_adapter()
        before = self.snapshot_state(model)
        model.merge_adapter([])
        self.check_unchanged(model, before)
        assert torch.allclose(model(X), outputs[tuple(active)], atol=self.atol, rtol=self.rtol)

    def test_default_merge_without_active_adapters_is_noop(self, model, outputs, X):
        model.base_model.set_adapter([])
        before = self.snapshot_state(model)
        model.merge_adapter()
        self.check_unchanged(model, before)
        self.check_output_and_state(model, X, outputs[()], [], {"lin0": [], "lin1": []})

    @pytest.fixture
    def disjoint_model(self, base_model):
        config0 = LoraConfig(init_lora_weights=False, target_modules=["lin0"])
        config1 = LoraConfig(init_lora_weights=False, target_modules=["lin1"])
        model = get_peft_model(copy.deepcopy(base_model), config0, adapter_name="adapter0")
        model.add_adapter("adapter1", config1)
        return model.eval()

    @pytest.mark.parametrize("safe_merge", [False, True])
    @pytest.mark.parametrize(
        "requested, merged",
        [
            (["adapter0"], {"lin0": ["adapter0"], "lin1": []}),
            (["adapter1"], {"lin0": [], "lin1": ["adapter1"]}),
            (["adapter1", "adapter0"], {"lin0": ["adapter0"], "lin1": ["adapter1"]}),
        ],
    )
    def test_merge_disjoint_adapters(self, disjoint_model, X, requested, merged, safe_merge):
        # there is no requirement for the active or merged adapters to live on the same layers
        model = disjoint_model
        active = ["adapter0", "adapter1"]
        model.base_model.set_adapter(active)
        with torch.inference_mode():
            expected = model(X)
        model.merge_adapter(requested, safe_merge=safe_merge)
        self.check_output_and_state(model, X, expected, active, merged)
        model.unmerge_adapter()
        self.check_output_and_state(model, X, expected, active, {"lin0": [], "lin1": []})

    def test_sequential_merge_of_disjoint_adapters(self, disjoint_model, X):
        # special case for models with disjoint target layers: since there is no overlap, it *is* possible to merge a
        # subset of adapters
        model = disjoint_model
        active = ["adapter0", "adapter1"]
        model.base_model.set_adapter(active)
        with torch.inference_mode():
            expected = model(X)

        # this would not work if the same layers were targeted
        model.merge_adapter(["adapter0"])
        self.check_output_and_state(model, X, expected, active, {"lin0": ["adapter0"], "lin1": []})
        model.merge_adapter(["adapter1"])
        self.check_output_and_state(model, X, expected, active, {"lin0": ["adapter0"], "lin1": ["adapter1"]})
        model.unmerge_adapter()
        self.check_output_and_state(model, X, expected, active, {"lin0": [], "lin1": []})

    @pytest.mark.parametrize("safe_merge", [False, True])
    @pytest.mark.parametrize(
        "active, requested, msg",
        [
            (
                ["adapter0", "adapter1"],
                ["adapter0"],
                (
                    "Cannot partially merge active adapters in layer 'lin1': requested ['adapter0'], "
                    "but active adapters are ['adapter0', 'adapter1']."
                ),
            ),
            (
                ["adapter0", "adapter1"],
                ["adapter1", "adapter0"],
                (
                    "Cannot merge adapters in a different order from the active adapters in layer 'lin1': "
                    "requested ['adapter1', 'adapter0'], but active adapters are ['adapter0', 'adapter1']. "
                    "Pass adapter_names=['adapter0', 'adapter1']"
                ),
            ),
            (
                ["adapter0"],
                ["adapter0", "adapter1"],
                "Cannot merge inactive adapter(s) ['adapter1']. Active adapters are ['adapter0'].",
            ),
        ],
    )
    def test_invalid_later_layer_does_not_merge_earlier_layers(
        self, base_model, X, active, requested, msg, safe_merge
    ):
        # lin0's applicable selection is valid in every case, but lin1 contains an invalid selection. Validation must
        # finish across the entire model before even lin0 is merged.
        config0 = LoraConfig(init_lora_weights=False, target_modules=["lin0", "lin1"])
        config1 = LoraConfig(init_lora_weights=False, target_modules=["lin1"])
        model = get_peft_model(copy.deepcopy(base_model), config0, adapter_name="adapter0")
        model.add_adapter("adapter1", config1)
        model.eval()
        model.base_model.set_adapter(active)
        with torch.inference_mode():
            expected = model(X)
        self.check_rejected_merge(model, X, expected, requested, msg, safe_merge)

    @pytest.mark.parametrize("safe_merge", [False, True])
    @pytest.mark.parametrize("already_merged", [False, True])
    @pytest.mark.parametrize(
        "requested",
        [
            None,
            [],
            ["adapter1"],
            ["adapter0", "adapter1"],
            ["adapter1", "adapter0"],
            ["adapter0", "adapter1", "adapter2"],
        ],
    )
    def test_export_uses_its_own_selection(self, model, outputs, X, requested, already_merged, safe_merge):
        # adapter0 also affects lin1, which adapter1 does not target. Exporting only adapter1 must remove that
        # contribution too, even when adapter0 was already merged into both layers.
        model.set_adapter("adapter0")
        if already_merged:
            model.merge_adapter(["adapter0"])
        selected = ("adapter0",) if requested is None else tuple(requested)
        exported = model.merge_and_unload(adapter_names=requested, safe_merge=safe_merge)
        assert torch.allclose(exported(X), outputs[selected], atol=self.atol, rtol=self.rtol)
        assert not any(isinstance(layer, BaseTunerLayer) for layer in exported.modules())

    def test_export_defaults_to_multiple_active_adapters(self, model, outputs, X):
        model.base_model.set_adapter(["adapter0", "adapter1"])
        exported = model.merge_and_unload()
        assert torch.allclose(exported(X), outputs[("adapter0", "adapter1")], atol=self.atol, rtol=self.rtol)
        assert not any(isinstance(layer, BaseTunerLayer) for layer in exported.modules())

    @pytest.mark.parametrize("requested", [[], ["adapter1"]])
    def test_export_selects_modules_to_save(self, base_model, base_output, X, requested):
        config = LoraConfig(target_modules=["lin0"], modules_to_save=["lin1"], init_lora_weights=False)
        model = get_peft_model(copy.deepcopy(base_model), config, adapter_name="adapter0")
        model.add_adapter("adapter1", copy.deepcopy(config))
        # ensure modules_to_save layer is not identical
        for parameter in model.base_model.model.lin1.modules_to_save["adapter1"].parameters():
            nn.init.normal_(parameter, std=0.1)

        model.eval()
        model.set_adapter("adapter1")
        with torch.inference_mode():
            expected = model(X) if requested else base_output

        model.set_adapter("adapter0")
        model.merge_adapter()
        exported = model.merge_and_unload(adapter_names=requested)
        assert torch.allclose(exported(X), expected, atol=self.atol, rtol=self.rtol)
        assert not any(isinstance(layer, AuxiliaryTrainingWrapper) for layer in exported.modules())
