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

# State dict regression testing: check that adapter checkpoints can be saved and restored consistently across PEFT
# versions. In contrast to test_regression.py, which checks numerical outputs of specific methods, this suite covers
# (almost) all PEFT methods and focuses on the serialization contract: the set of keys in the saved state dict,
# restoration of the model from the checkpoint, independence of the adapter name, and roundtrip stability of
# save -> load -> save.
#
# Run this only if there is a change affecting the saving and loading logic that could invalidate existing
# checkpoints. There is no need to run it on a regular basis. Remember to add new PEFT methods to the test cases if they
# should be covered.
#
# To verify the current code against the stored artifacts, run:
#
# `pytest tests/regression/test_state_dict.py --regression`
#
# The artifacts are downloaded from the Hub on a per-test-case basis, so `-k` can be used to only download and check a
# subset, e.g. `-k lora`. The artifact of each case is a `save_pretrained` output plus a manifest with the expected
# state dict keys and metadata, and the model output on a fixed input.
#
# To create and upload new regression artifacts (this will overwrite the existing ones, so only do this when the
# current state dict format is considered correct), run:
#
# `HF_TOKEN=<token> REGRESSION_CREATION_MODE=True pytest tests/regression/test_state_dict.py --regression`
#
# This will fail if the git worktree is dirty, to ensure that possibly buggy states are not "blessed" as the reference;
# override with REGRESSION_FORCE_MODE=True if you know what you're doing. The commit that created the artifacts is
# recorded in their manifest.json. Tip: A fake HF_TOKEN can be used to test the creation mode without actually uploading
# anything.
#
# The token requires write access to the repo below. With `-k`, only the selected cases are created and uploaded,
# leaving the other artifacts on the Hub untouched. This is also the way to go when a change to PEFT intentionally
# alters the saved state dict of a method (e.g. a bug fix that removes keys that were never needed): once the new
# format is considered correct, re-create the artifacts of the affected cases.
#
# Some artifacts can't be created with the installed versions, e.g. checkpoints in the layout of an older Transformers
# version. Their cases use variant="external": their notes say how the artifact was created, and creation mode only
# checks that it exists.

import json
import os
import shutil
import subprocess
import sys
import tempfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import pytest
import torch
import transformers
from huggingface_hub import file_exists, snapshot_download, upload_folder
from safetensors.torch import load_file as safe_load_file
from safetensors.torch import save_file as safe_save_file
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoModelForSeq2SeqLM

import peft
from peft import (
    AdaLoraConfig,
    AdamssConfig,
    AdaptionPromptConfig,
    BeftConfig,
    BOFTConfig,
    C3AConfig,
    CartridgeConfig,
    CPTConfig,
    DeftConfig,
    DeloraConfig,
    FourierFTConfig,
    FrodConfig,
    GloraConfig,
    GraloraConfig,
    HiraConfig,
    HRAConfig,
    IA3Config,
    LilyConfig,
    LNTuningConfig,
    LoHaConfig,
    LoKrConfig,
    LoraConfig,
    MissConfig,
    MultitaskPromptTuningConfig,
    OFTConfig,
    OSFConfig,
    PeanutConfig,
    PeftModel,
    PolyConfig,
    PrefixTuningConfig,
    PromptEncoderConfig,
    PromptTuningConfig,
    PsoftConfig,
    PveraConfig,
    RandLoraConfig,
    RoadConfig,
    ShiraConfig,
    TinyLoraConfig,
    TrainableTokensConfig,
    UniLoraConfig,
    VBLoRAConfig,
    VeraConfig,
    WaveFTConfig,
    get_peft_model,
)
from peft.tuners.tuners_utils import BaseTunerLayer


def strtobool(val):
    """Copied from distutils.util"""
    val = val.lower()
    if val in ("y", "yes", "t", "true", "on", "1"):
        return 1
    elif val in ("n", "no", "f", "false", "off", "0"):
        return 0
    else:
        raise ValueError(f"invalid truth value {val!r}")


# the repo has to be created manually once, it is not automatically created
HF_REPO = "peft-internal-testing/regression-tests-state-dict"
HF_TOKEN = os.environ.get("HF_TOKEN")
CREATION_MODE = strtobool(os.environ.get("REGRESSION_CREATION_MODE", "0"))
FORCE_MODE = strtobool(os.environ.get("REGRESSION_FORCE_MODE", "0"))
REGRESSION_DIR = tempfile.mkdtemp(prefix="peft_state_dict_regression_")


def check_clean_git_status(force):
    """Ensure that the worktree is not dirty and that we're on main, so that possibly buggy code states are not
    "blessed" as the reference.

    In contrast to test_regression.py, there is no check for a tagged release, as the artifacts are typically created
    from a clean main commit right before a refactoring, not from a release. The manifest records the exact commit.
    """
    try:
        subprocess.check_output(["git", "diff", "--quiet", "HEAD"])
    except subprocess.CalledProcessError as exc:
        if force:
            print("Overriding despite dirty git worktree", file=sys.stderr)
        else:
            raise RuntimeError("Git worktree is dirty") from exc

    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    if branch != "main":
        if force:
            print(f"Overriding despite being on branch '{branch}' instead of main", file=sys.stderr)
        else:
            raise RuntimeError(f"Not on main branch (currently on '{branch}')")


def get_git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


MANIFEST_NAME = "manifest.json"
MODEL_OUTPUT_FILENAME = "output.safetensors"
ADAPTER_WEIGHTS_NAME = "adapter_model.safetensors"

MODEL_OPT = "peft-internal-testing/tiny-random-OPTForCausalLM"
MODEL_LLAMA = "peft-internal-testing/tiny-random-LlamaForCausalLM"
MODEL_T5 = "peft-internal-testing/tiny-random-T5ForConditionalGeneration-calibrated"
# decoder model with a more exotic architecture than opt
MODEL_GEMMA4 = "peft-internal-testing/tiny-random-gemma4-E2B"
# model for targeting MoE parameters
MODEL_GPTOSS = "peft-internal-testing/tiny-GptOssForCausalLM"
# vision-language model whose language model and vision tower were moved in Transformers v4.52
MODEL_QWEN2_5_VL = "peft-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration"
# local model used to exercise LoRA's special MultiheadAttention wrapper
MODEL_MHA = "custom-multihead-attention-model"


class MhaModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(8, 8)
        self.mha = torch.nn.MultiheadAttention(8, 2, batch_first=True)
        self.lm_head = torch.nn.Linear(8, 8)

    @classmethod
    def from_pretrained(cls, model_id):
        return cls()

    def forward(self, input_ids, attention_mask=None):
        hidden_states = self.embed(input_ids)
        hidden_states, _ = self.mha(hidden_states, hidden_states, hidden_states, need_weights=False)
        return SimpleNamespace(logits=self.lm_head(hidden_states))


MODEL_CLASSES = {
    "AutoModelForCausalLM": AutoModelForCausalLM,
    "AutoModelForImageTextToText": AutoModelForImageTextToText,
    "AutoModelForSeq2SeqLM": AutoModelForSeq2SeqLM,
    "MhaModel": MhaModel,
}

INPUTS_DECODER = {"input_ids": [[1, 2, 3], [6, 5, 4]], "attention_mask": [[1, 1, 1], [1, 1, 1]]}
INPUTS_SEQ2SEQ = {**INPUTS_DECODER, "decoder_input_ids": [[0, 1, 2], [2, 0, 1]]}


@pytest.fixture(scope="session", autouse=True)
def setup_teardown():
    if FORCE_MODE and not CREATION_MODE:
        raise RuntimeError("REGRESSION_FORCE_MODE can only be used together with REGRESSION_CREATION_MODE")

    if CREATION_MODE:
        check_clean_git_status(FORCE_MODE)
        if HF_TOKEN is None:
            raise RuntimeError("HF_TOKEN environment variable must be set in creation mode")

    yield

    # optionally upload the created regression artifacts at the end of the test session, then delete the local copies
    if CREATION_MODE and os.listdir(REGRESSION_DIR):
        upload_folder(repo_id=HF_REPO, folder_path=REGRESSION_DIR, token=HF_TOKEN)
    shutil.rmtree(REGRESSION_DIR)


@dataclass
class Case:
    name: str
    config_cls: type
    config_kwargs: dict
    model_id: str = MODEL_OPT
    model_cls: str = "AutoModelForCausalLM"
    inputs: dict = field(default_factory=lambda: dict(INPUTS_DECODER))
    # special creation flows that go beyond get_peft_model + save_pretrained; "external" artifacts can't be created
    # with the installed versions (e.g. checkpoints in the layout of an older Transformers version), so they are
    # created separately, as described in the notes, and creation mode only checks that they exist
    variant: None | Literal["multi_adapter", "pissa_conversion", "external"] = None
    # for checkpoints in an outdated layout: maps their key prefixes to the ones of the current layout, which is the
    # layout of the keys after loading and thus also after saving again
    renamed_key_prefixes: dict[str, str] = field(default_factory=dict)
    notes: str = ""


# Qwen2-VL and Qwen2.5-VL checkpoints from before Transformers v4.52 have the decoder layers under "model.layers" and
# the vision tower under "visual"; Transformers v4.52 moved them to "model.language_model.layers" and "model.visual"
QWEN2_5_VL_PRE_TRANSFORMERS_4_52_KEY_PREFIXES = {
    "base_model.model.model.layers.": "base_model.model.model.language_model.layers.",
    "base_model.model.visual.": "base_model.model.model.visual.",
}
QWEN2_5_VL_PRE_TRANSFORMERS_4_52_NOTES = (
    "created with Transformers 4.51.3 and PEFT 0.15.2 by the script in #4333, i.e. in the layout from before "
    "Transformers v4.52; the inputs don't reach the vision tower, so its adapter weights (qkv) are only checked by "
    "test_save_load_roundtrip"
)

CASES = [
    Case("adalora", AdaLoraConfig, {"task_type": "CAUSAL_LM", "total_step": 1}),
    Case(
        "adamss",
        AdamssConfig,
        {"target_modules": ["q_proj", "v_proj"], "r": 8, "num_subspaces": 4, "subspace_rank": 1, "use_asa": False},
    ),
    Case(
        "adaption_prompt",
        AdaptionPromptConfig,
        {"task_type": "CAUSAL_LM", "adapter_layers": 1, "adapter_len": 4},
        model_id=MODEL_LLAMA,
    ),
    Case("beft", BeftConfig, {"task_type": "CAUSAL_LM"}),
    Case("boft", BOFTConfig, {"task_type": "CAUSAL_LM"}),
    Case("c3a", C3AConfig, {"task_type": "CAUSAL_LM", "block_size": 1}),
    Case("cartridge", CartridgeConfig, {"task_type": "CAUSAL_LM", "num_virtual_tokens": 4, "num_frozen_tokens": 1}),
    Case(
        "cpt",
        CPTConfig,
        {
            "task_type": "CAUSAL_LM",
            "cpt_token_ids": [0, 1, 2, 3, 4, 5, 6, 7],
            "cpt_mask": [1, 1, 1, 1, 1, 1, 1, 1],
            "cpt_tokens_type_mask": [1, 2, 2, 2, 3, 3, 4, 4],
        },
    ),
    Case("deft", DeftConfig, {"task_type": "CAUSAL_LM"}),
    Case("delora", DeloraConfig, {"task_type": "CAUSAL_LM", "r": 2}),
    Case("fourierft", FourierFTConfig, {"task_type": "CAUSAL_LM", "n_frequency": 10}),
    Case("frod", FrodConfig, {"task_type": "CAUSAL_LM", "sparse_rate": 0.01}),
    Case("glora", GloraConfig, {"task_type": "CAUSAL_LM", "init_weights": True}),
    Case(
        "gralora",
        GraloraConfig,
        {"task_type": "CAUSAL_LM", "r": 8, "alpha": 16, "gralora_k": 2, "hybrid_r": 0},
    ),
    Case(
        "gralora_hybrid",
        GraloraConfig,
        {"task_type": "CAUSAL_LM", "r": 16, "alpha": 32, "gralora_k": 4, "hybrid_r": 4},
    ),
    Case("hira", HiraConfig, {"task_type": "CAUSAL_LM"}),
    Case("hra", HRAConfig, {"task_type": "CAUSAL_LM"}),
    Case("ia3", IA3Config, {"task_type": "CAUSAL_LM"}),
    Case(
        "ia3_feedforward_suffix",
        IA3Config,
        {"task_type": "SEQ_2_SEQ_LM", "target_modules": ["k", "v", "o", "wo"], "feedforward_modules": ["o"]},
        model_id=MODEL_T5,
        model_cls="AutoModelForSeq2SeqLM",
        inputs=dict(INPUTS_SEQ2SEQ),
        notes=(
            "feedforward_modules entries used to be matched with endswith, so 'wo' was saved as a feedforward module, "
            "see 4118"
        ),
    ),
    Case("lily", LilyConfig, {"target_modules": ["q_proj", "v_proj"], "r": 8, "stride_A": 1, "num_B": 2}),
    Case(
        "ln_tuning",
        LNTuningConfig,
        {"task_type": "CAUSAL_LM", "target_modules": ["self_attn_layer_norm", "final_layer_norm"]},
    ),
    Case("loha", LoHaConfig, {"target_modules": ["q_proj", "v_proj"]}),
    Case("lokr", LoKrConfig, {"target_modules": ["q_proj", "v_proj"]}),
    Case("lora", LoraConfig, {"task_type": "CAUSAL_LM", "r": 8, "lora_alpha": 16}),
    Case(
        "lora_mha",
        LoraConfig,
        {"target_modules": ["mha"], "r": 4},
        model_id=MODEL_MHA,
        model_cls="MhaModel",
    ),
    Case("lora_rslora", LoraConfig, {"task_type": "CAUSAL_LM", "r": 8, "use_rslora": True}),
    Case(
        "lora_rank_alpha_pattern",
        LoraConfig,
        {
            "task_type": "CAUSAL_LM",
            "r": 8,
            "rank_pattern": {"layers.1.self_attn.k_proj": 16, "layers.2.self_attn.k_proj": 32},
            "alpha_pattern": {"layers.2.self_attn.k_proj": 4, "layers.3.self_attn.k_proj": 16},
        },
    ),
    Case("lora_gemma4", LoraConfig, {"task_type": "CAUSAL_LM"}, model_id=MODEL_GEMMA4),
    Case(
        "lora_gptoss",
        LoraConfig,
        {"task_type": "CAUSAL_LM", "target_parameters": ["mlp.experts.down_proj", "mlp.experts.gate_up_proj"]},
        model_id=MODEL_GPTOSS,
    ),
    Case("lora_alora", LoraConfig, {"task_type": "CAUSAL_LM", "r": 8, "alora_invocation_tokens": [1]}),
    Case("lora_bias_all", LoraConfig, {"task_type": "CAUSAL_LM", "r": 8, "bias": "all"}),
    Case("lora_dora", LoraConfig, {"task_type": "CAUSAL_LM", "r": 8, "use_dora": True}),
    Case(
        "lora_modules_to_save",
        LoraConfig,
        {"task_type": "CAUSAL_LM", "r": 8, "modules_to_save": ["final_layer_norm"]},
    ),
    Case(
        "lora_modules_to_save_tied",
        LoraConfig,
        {"task_type": "CAUSAL_LM", "r": 8, "modules_to_save": ["lm_head"]},
        notes="lm_head is tied to embed_tokens in OPT, exercises the tied-weights handling of ModulesToSaveWrapper",
    ),
    Case("lora_multi_adapter", LoraConfig, {"task_type": "CAUSAL_LM", "r": 8}, variant="multi_adapter"),
    Case(
        "lora_pissa_conversion",
        LoraConfig,
        {"task_type": "CAUSAL_LM", "r": 8, "init_lora_weights": "pissa", "target_modules": ["q_proj", "v_proj"]},
        variant="pissa_conversion",
        notes="saved via path_initial_model_for_weight_conversion, loadable as a plain LoRA on the unmutated base",
    ),
    Case(
        "lora_qwen2_5_vl_dora_pre_transformers_4_52",
        LoraConfig,
        {"target_modules": ["q_proj", "v_proj", "qkv"], "r": 8, "use_dora": True},
        model_id=MODEL_QWEN2_5_VL,
        model_cls="AutoModelForImageTextToText",
        variant="external",
        renamed_key_prefixes=QWEN2_5_VL_PRE_TRANSFORMERS_4_52_KEY_PREFIXES,
        notes=QWEN2_5_VL_PRE_TRANSFORMERS_4_52_NOTES,
    ),
    Case(
        "lora_qwen2_5_vl_pre_transformers_4_52",
        LoraConfig,
        {"target_modules": ["q_proj", "v_proj", "qkv"], "r": 8},
        model_id=MODEL_QWEN2_5_VL,
        model_cls="AutoModelForImageTextToText",
        variant="external",
        renamed_key_prefixes=QWEN2_5_VL_PRE_TRANSFORMERS_4_52_KEY_PREFIXES,
        notes=QWEN2_5_VL_PRE_TRANSFORMERS_4_52_NOTES,
    ),
    Case(
        "lora_target_embedding",
        LoraConfig,
        {"task_type": "CAUSAL_LM", "r": 8, "target_modules": ["embed_tokens"]},
        notes="triggers the save_embedding_layers='auto' path, the base embedding weight is part of the checkpoint",
    ),
    Case(
        "lora_trainable_tokens",
        LoraConfig,
        {"task_type": "CAUSAL_LM", "r": 8, "trainable_token_indices": [0, 1, 3]},
    ),
    Case("miss", MissConfig, {"task_type": "CAUSAL_LM", "r": 2}),
    Case(
        "multitask_prompt_tuning",
        MultitaskPromptTuningConfig,
        {"task_type": "CAUSAL_LM", "num_virtual_tokens": 10, "num_tasks": 2},
        model_id=MODEL_LLAMA,
        inputs={**INPUTS_DECODER, "task_ids": [0, 1]},
    ),
    Case("oft", OFTConfig, {"task_type": "CAUSAL_LM"}),
    Case("osf", OSFConfig, {"task_type": "CAUSAL_LM"}),
    Case(
        "peanut",
        PeanutConfig,
        {"target_modules": ["q_proj", "v_proj"], "r": 4, "depth": 1, "act_fn": "relu", "init_weights": True},
    ),
    Case(
        "poly",
        PolyConfig,
        {"task_type": "SEQ_2_SEQ_LM", "r": 2, "n_tasks": 2, "n_skills": 2, "n_splits": 1},
        model_id=MODEL_T5,
        model_cls="AutoModelForSeq2SeqLM",
        inputs={**INPUTS_SEQ2SEQ, "task_ids": [0, 1]},
    ),
    Case("prefix_tuning", PrefixTuningConfig, {"task_type": "CAUSAL_LM", "num_virtual_tokens": 10}),
    Case(
        "prefix_tuning_gemma4",
        PrefixTuningConfig,
        {"task_type": "CAUSAL_LM", "num_virtual_tokens": 10},
        model_id=MODEL_GEMMA4,
    ),
    Case(
        "prompt_encoder",
        PromptEncoderConfig,
        {"task_type": "CAUSAL_LM", "num_virtual_tokens": 10, "encoder_hidden_size": 32},
    ),
    Case("prompt_tuning", PromptTuningConfig, {"task_type": "CAUSAL_LM", "num_virtual_tokens": 10}),
    Case("psoft", PsoftConfig, {"task_type": "CAUSAL_LM", "r": 4, "psoft_alpha": 4}),
    Case("pvera", PveraConfig, {"task_type": "CAUSAL_LM", "r": 8}),
    Case("randlora", RandLoraConfig, {"target_modules": ["q_proj", "v_proj"], "r": 4}),
    Case("road", RoadConfig, {"task_type": "CAUSAL_LM", "group_size": 2}),
    Case("shira", ShiraConfig, {"task_type": "CAUSAL_LM", "r": 1, "init_weights": False}),
    Case("tinylora", TinyLoraConfig, {"task_type": "CAUSAL_LM"}),
    Case(
        "tinylora_no_projection",
        TinyLoraConfig,
        {"task_type": "CAUSAL_LM", "save_projection": False},
        notes="projection is regenerated from the projection seed on load, only exact on the same system configuration",
    ),
    Case("trainable_tokens", TrainableTokensConfig, {"task_type": "CAUSAL_LM", "token_indices": [0, 1, 3]}),
    Case("unilora", UniLoraConfig, {"task_type": "CAUSAL_LM", "theta_d_length": 257}),
    Case(
        "vblora",
        VBLoRAConfig,
        {"task_type": "CAUSAL_LM", "vector_length": 1, "num_vectors": 2},
    ),
    Case(
        "vblora_topk",
        VBLoRAConfig,
        {"task_type": "CAUSAL_LM", "vector_length": 1, "num_vectors": 2, "save_only_topk_weights": True},
        notes="topk saving is intentionally lossy, the logits are reconstructed from topk weights when loading",
    ),
    Case(
        "vera",
        VeraConfig,
        {"task_type": "CAUSAL_LM", "r": 8, "projection_prng_key": 0xFF, "d_initial": 0.1, "save_projection": True},
    ),
    Case(
        "vera_no_projection",
        VeraConfig,
        {"task_type": "CAUSAL_LM", "r": 8, "projection_prng_key": 0xFF, "d_initial": 0.1, "save_projection": False},
        notes="projection is regenerated from the PRNG key on load, only exact on the same system configuration",
    ),
    Case("waveft", WaveFTConfig, {"task_type": "CAUSAL_LM", "n_frequency": 8}),
    # Not covered:
    # - X-LoRA: its config references the sub-adapters by filesystem path, which makes the artifacts non-portable.
    # - LoftQ/EVA/LoRA-GA and other init methods that require calibration data or quantized weights.
    # - bias="lora_only"/"boft_only": these used to silently drop the trained biases (see PR #3457), so no valid
    #   artifact can be created before the fix; add cases once that is resolved.
]

CASE_IDS = [case.name for case in CASES]
MHA_CASES = [case for case in CASES if case.model_cls == "MhaModel"]


def download_artifact(case_name):
    """Download the artifact of a single test case from the Hub, so that with -k, only the needed artifacts are
    loaded."""
    snapshot_path = snapshot_download(repo_id=HF_REPO, allow_patterns=[f"{case_name}/*"])
    case_dir = Path(snapshot_path) / case_name
    if not (case_dir / MANIFEST_NAME).exists():
        pytest.fail(
            f"No regression artifact found for case '{case_name}' in {HF_REPO}. Create it first by running with "
            "REGRESSION_CREATION_MODE=1, or for an external case, as described in its notes."
        )
    return case_dir


def build_base_model(model_cls_name, model_id):
    torch.manual_seed(0)
    model_cls = MODEL_CLASSES[model_cls_name]
    model = model_cls.from_pretrained(model_id)
    model.eval()
    return model


def _deterministic_fill(tensor, name):
    # Even if the RNG is not stable between torch releases, this is fine, as we only test that the weights can be loaded
    # correctly, it doesn't really matter under which RNG they were created.
    generator = torch.Generator().manual_seed(zlib.crc32(name.encode("utf-8")))
    values = torch.rand(tensor.shape, generator=generator, dtype=torch.float32) * 0.2 - 0.1
    tensor.copy_(values.to(dtype=tensor.dtype))


def fill_trainable_params(model):
    """Overwrite all trainable parameters and persistent adapter buffers with deterministic values.

    The values are derived from the parameter name, so that they depend neither on the order of iteration nor on the
    global RNG state. Why this approach:

    - Initializing the adapter as a non-identity transform (à la set_init_weights_false): a dropped or unrestored
      checkpoint entry is only observable if the corresponding tensor differs from the value it has after a fresh load.
      This must also hold for tensors whose initial value would be identical after loading, e.g. the biases trained
      with bias="lora_only" or the module copies of modules_to_save, hence all trainable parameters need to be
      "trained". For the same reason, using a different RNG seed for creation vs. loading would not be reliable, as not
      all initial values are drawn from the RNG.
    - Filling all parameters with the same magic value: the tensors need to differ from each other, otherwise a tensor
      that is stored under the key of another, same-shaped tensor goes unnoticed (e.g. the keys of two layers being
      swapped, or the weights of a filtered-out adapter leaking into the saved one). Likewise, the elements within each
      tensor need to differ, otherwise layout mistakes (transposing, slicing, scattering) go unnoticed, as a constant
      tensor is invariant under these operations.
    """
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad:
                _deterministic_fill(param, name)

        # Additionally fill the adapter buffers declared in other_param_names, e.g. the shared projections of VeRA.
        # They are not trained, but if they are part of the checkpoint, their restoration needs to be verified as well:
        # they are typically generated from a fixed random seed, so on the same machine, a failure to restore them would
        # otherwise be masked by the identical re-generated values. Only persistent buffers are filled, as
        # non-persistent ones (e.g. projections with save_projection=False) are meant to be re-generated instead of
        # restored, and only float buffers, as integer buffers like indices cannot hold arbitrary values. Note that a
        # buffer shared between layers (like the VeRA projections, which each layer holds a reference to) is yielded
        # only once by named_buffers, which de-duplicates by storage, so it is filled exactly once, under a
        # deterministic name.
        buffer_prefixes = set()
        for module_name, module in model.named_modules():
            if not isinstance(module, BaseTunerLayer):
                continue
            for attr_name in module.other_param_names:
                buffer_prefixes.add(f"{module_name}.{attr_name}" if module_name else attr_name)

        # note: torch's state_dict is used to determine persistence, not get_peft_model_state_dict, so this check does
        # not depend on the very code that this test is supposed to verify
        state_dict_keys = set(model.state_dict().keys())
        for name, buffer in model.named_buffers():
            if not buffer.dtype.is_floating_point:
                # don't randomize tensors containing indices etc., as they cannot be safely randomized
                continue
            if name not in state_dict_keys:  # non-persistent
                continue
            if not any((name == prefix) or name.startswith(prefix + ".") for prefix in buffer_prefixes):
                # only include buffers listed in `other_param_names` as we assume those contain all relevant buffers; we
                # test elsewhere that `other_param_names` is complete
                continue
            _deterministic_fill(buffer, name)


def get_output(model, inputs):
    model.eval()
    inputs = {key: torch.tensor(val, dtype=torch.long) for key, val in inputs.items()}
    with torch.no_grad():
        output = model(**inputs)
    return output.logits.detach().to(torch.float32).cpu()


def create_artifact(case, case_dir, tmp_path):
    torch.manual_seed(0)
    base_model = build_base_model(case.model_cls, case.model_id)
    # record the base model output before creating the PEFT model, as some methods mutate the base weights
    base_inputs = {k: v for k, v in case.inputs.items() if k != "task_ids"}  # the base model accepts no task_ids
    base_logits = get_output(base_model, base_inputs)

    torch.manual_seed(0)
    config = case.config_cls(**case.config_kwargs)
    model = get_peft_model(base_model, config)

    save_kwargs = {}
    if case.variant == "pissa_conversion":
        # The PiSSA -> LoRA conversion requires the initial adapter as saved directly after initialization, before any
        # training. Its config needs init_lora_weights=True, otherwise loading it would mutate the base weights again.
        init_dir = os.path.join(tmp_path, "pissa_init")
        model.peft_config["default"].init_lora_weights = True
        model.save_pretrained(init_dir)
        model.peft_config["default"].init_lora_weights = case.config_kwargs["init_lora_weights"]
        save_kwargs["path_initial_model_for_weight_conversion"] = init_dir
    elif case.variant == "multi_adapter":
        # A second adapter is present in the model but not saved; its weights must not leak into the checkpoint.
        model.add_adapter("default2", case.config_cls(**case.config_kwargs))
        model.base_model.set_adapter(["default", "default2"])  # make both trainable so that their weights are altered
        save_kwargs["selected_adapters"] = ["default"]  # we're only interested in saving and loading 'default'

    fill_trainable_params(model)

    if case.variant == "multi_adapter":
        model.base_model.set_adapter(["default"])  # for generating outputs, switch back to 'default'

    logits = get_output(model, case.inputs)

    assert torch.isfinite(logits).all(), "the model output must be finite"
    # sanity check that the simulated training changed the model output, otherwise broken serialization would go
    # unnoticed, as the recorded output could be reproduced without restoring the adapter; a shape mismatch (prompt
    # learning methods insert virtual tokens) always implies a changed output
    if logits.shape == base_logits.shape:
        assert not torch.allclose(logits, base_logits), "the adapter must change the output of the base model"

    model.save_pretrained(str(case_dir), **save_kwargs)

    state_dict = safe_load_file(case_dir / ADAPTER_WEIGHTS_NAME)
    manifest = {
        "case_name": case.name,
        "peft_version": peft.__version__,
        "git_commit": get_git_commit(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "base_model_id": case.model_id,
        "model_cls": case.model_cls,
        "inputs": case.inputs,
        "state_dict_keys": sorted(state_dict.keys()),
        "notes": case.notes,
    }
    with open(case_dir / MANIFEST_NAME, "w") as f:
        json.dump(manifest, f, indent=2)
    safe_save_file({"logits": logits}, case_dir / MODEL_OUTPUT_FILENAME)
    return manifest


def load_model_from_artifact(case_dir, manifest, adapter_name="default"):
    base_model = build_base_model(manifest["model_cls"], manifest["base_model_id"])
    torch.manual_seed(0)
    model = PeftModel.from_pretrained(base_model, str(case_dir), adapter_name=adapter_name)
    model.eval()
    return model


def rename_key_prefix(key, renamed_key_prefixes):
    for old_prefix, new_prefix in renamed_key_prefixes.items():
        if key.startswith(old_prefix):
            return new_prefix + key.removeprefix(old_prefix)
    return key


@pytest.mark.regression
class TestCreateArtifacts:
    @pytest.mark.skipif(not CREATION_MODE, reason="Set REGRESSION_CREATION_MODE=1 to create regression artifacts")
    @pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
    def test_create_artifact(self, case, tmp_path):
        if case.variant == "external":
            # the artifact can't be created with the installed versions, so it must have been created separately
            assert file_exists(HF_REPO, f"{case.name}/{MANIFEST_NAME}"), (
                f"No artifact found for '{case.name}' in {HF_REPO}, create it as described in the notes: {case.notes}"
            )
            pytest.skip("this artifact can't be created with the installed versions, see the notes of the case")
        case_dir = Path(REGRESSION_DIR) / case.name
        case_dir.mkdir(parents=True)

        try:
            manifest = create_artifact(case, case_dir, tmp_path)

            # sanity check: the artifact must be restorable by the version that created it
            model = load_model_from_artifact(case_dir, manifest)
            expected = safe_load_file(case_dir / MODEL_OUTPUT_FILENAME)["logits"]
            logits = get_output(model, case.inputs)
            # defensively use small tolerances in case non-deterministic functions are used by the model
            torch.testing.assert_close(logits, expected)
        except Exception:
            # don't leave partial artifacts behind, they would be uploaded at the end of the session
            shutil.rmtree(case_dir, ignore_errors=True)
            raise


@pytest.mark.regression
@pytest.mark.skipif(CREATION_MODE, reason="Skipping tests in CREATION_MODE")
class TestStateDictRegression:
    def load_manifest(self, case_dir):
        with open(case_dir / MANIFEST_NAME) as f:
            return json.load(f)

    def get_tolerances_for_model(self, model) -> tuple[float | None, float | None]:
        # bfloat16 has only 8 mantissa bits, so the same computation can differ by a few units in the last
        # place (ULP) between CPU kernels, e.g. between ATEN_CPU_CAPABILITY=avx512 and avx2. The recorded
        # logits were created on an avx512 machine, so a ULP-level tolerance fails for reasons unrelated to
        # serialization; real serialization bugs shift the output far more than 1e-2. (#4019)
        if getattr(model, "dtype", None) == torch.bfloat16:
            atol, rtol = 1e-2, 1e-2
        else:
            atol, rtol = None, None
        return atol, rtol

    @pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
    def test_load_and_forward(self, case):
        # the checkpoint must load into the current version and produce the recorded output
        case_dir = download_artifact(case.name)
        manifest = self.load_manifest(case_dir)
        model = load_model_from_artifact(case_dir, manifest)
        logits = get_output(model, manifest["inputs"])
        expected = safe_load_file(case_dir / MODEL_OUTPUT_FILENAME)["logits"]
        atol, rtol = self.get_tolerances_for_model(model)
        torch.testing.assert_close(logits, expected, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
    def test_load_with_different_adapter_name(self, case):
        # the checkpoint format is independent of the adapter name, so loading under any name must work
        case_dir = download_artifact(case.name)
        manifest = self.load_manifest(case_dir)
        model = load_model_from_artifact(case_dir, manifest, adapter_name="other")
        logits = get_output(model, manifest["inputs"])
        expected = safe_load_file(case_dir / MODEL_OUTPUT_FILENAME)["logits"]
        atol, rtol = self.get_tolerances_for_model(model)
        torch.testing.assert_close(logits, expected, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
    def test_save_load_roundtrip(self, case, tmp_path):
        # saving the loaded model must reproduce the checkpoint: same keys and same tensor values
        if case.model_cls == "MhaModel":
            # the out_proj weights of MHA checkpoints from PEFT < 0.22.0 are adjusted when loading, see #3774
            pytest.skip("MHA is covered by test_save_load_roundtrip_mha")
        case_dir = download_artifact(case.name)
        manifest = self.load_manifest(case_dir)
        model = load_model_from_artifact(case_dir, manifest)
        model.save_pretrained(str(tmp_path))

        old_state_dict = safe_load_file(case_dir / ADAPTER_WEIGHTS_NAME)
        new_state_dict = safe_load_file(tmp_path / ADAPTER_WEIGHTS_NAME)
        if case.renamed_key_prefixes:
            # the checkpoint is in an outdated layout: loading converts its keys to the current layout, so the model is
            # saved in the current layout, too; convert the keys of the checkpoint in the same way to compare them
            old_state_dict = {
                rename_key_prefix(key, case.renamed_key_prefixes): val for key, val in old_state_dict.items()
            }
        assert set(new_state_dict.keys()) == set(old_state_dict.keys())

        atol, rtol = self.get_tolerances_for_model(model)
        for key in sorted(new_state_dict.keys()):
            torch.testing.assert_close(
                new_state_dict[key],
                old_state_dict[key],
                atol=atol,
                rtol=rtol,
                msg=lambda m, key=key: f"Mismatch in key {key}:\n{m}",
            )

    @pytest.mark.parametrize("case", MHA_CASES, ids=[case.name for case in MHA_CASES])
    def test_save_load_roundtrip_mha(self, case, tmp_path):
        # The out_proj weights of MHA checkpoints from PEFT < 0.22.0 are adjusted when loading (see #3774), so the
        # saved checkpoint differs from the original one. Instead, check that saving and loading it again doesn't
        # change it, e.g. because the adjustment is applied a second time.
        case_dir = download_artifact(case.name)
        manifest = self.load_manifest(case_dir)
        model = load_model_from_artifact(case_dir, manifest)
        model.save_pretrained(str(tmp_path / "first"))

        model = load_model_from_artifact(tmp_path / "first", manifest)
        model.save_pretrained(str(tmp_path / "second"))

        first_state_dict = safe_load_file(tmp_path / "first" / ADAPTER_WEIGHTS_NAME)
        second_state_dict = safe_load_file(tmp_path / "second" / ADAPTER_WEIGHTS_NAME)
        assert set(first_state_dict.keys()) == set(second_state_dict.keys()) == set(manifest["state_dict_keys"])

        for key in sorted(first_state_dict.keys()):
            torch.testing.assert_close(
                second_state_dict[key],
                first_state_dict[key],
                msg=lambda m, key=key: f"Mismatch in key {key}:\n{m}",
            )
