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

import json
import math
import os
import re
import shutil
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import IncompleteSnapshotError, LocalEntryNotFoundError
from huggingface_hub.utils import validate_repo_id
from torch.nn.functional import cross_entropy
from torch.nn.utils import clip_grad_norm_
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList
from transformers.utils import CONFIG_NAME

from peft import (
    PEFT_TYPE_TO_CONFIG_MAPPING,
    ActivationSteeringConfig,
    LoraConfig,
    PeftConfig,
    PeftModel,
    PeftType,
    TaskType,
    get_peft_config,
    get_peft_model,
)
from peft.helpers import rescale_adapter_scale
from peft.tuners.activation_steering import calibrate_activation_steering, select_neurons
from peft.tuners.activation_steering.layer import ActivationSteeringLayer
from peft.utils.other import infer_device


DEFAULT_MODEL = "Qwen/Qwen3.5-0.8B"
DEFAULT_NEGATIVE_LOSS_WEIGHT = 0.1
ADAPTER_DIR = Path(os.environ.get("STEERING_ADAPTER_DIR", Path(__file__).with_name("adapters")))
ADAPTER_LABELS = {peft_type: peft_type.value for peft_type in PEFT_TYPE_TO_CONFIG_MAPPING}
ADAPTER_LABELS.update({PeftType.ACTIVATION_STEERING: "Activation Steering", PeftType.LORA: "LoRA"})
OTHER_PEFT_METHODS = tuple(
    peft_type
    for peft_type in PEFT_TYPE_TO_CONFIG_MAPPING
    if peft_type not in (PeftType.LORA, PeftType.ACTIVATION_STEERING)
)

# The default reference text from the Qwen calibration example (qwen3_5.py).
CALIBRATION_TEXT = (
    "The history of the region is long and varied. Farmers settled the river valley first, then traders arrived, "
    "and by the twelfth century the town had a market, a bridge, and a quarrel with its neighbours over tolls. "
    "def merge(a, b):\n    out = []\n    while a and b:\n        out.append(a.pop(0) if a[0] < b[0] else b.pop(0))\n"
    "    return out + a + b\nShe asked me what I thought of the plan, and I told her honestly that it seemed rushed. "
)


@dataclass(frozen=True)
class Sample:
    prompt: str
    reply: str
    label: str
    chat_template: bool

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("Enter a prompt.")

        if not isinstance(self.reply, str) or not self.reply.strip():
            raise ValueError("Enter or generate a reply.")

        if self.label not in ("positive", "negative") or not isinstance(self.chat_template, bool):
            raise ValueError("A sample needs a positive or negative label and a true or false chat_template setting.")


@dataclass(frozen=True)
class AdapterCheckpoint:
    path: Path
    peft_type: PeftType


class PresencePenaltyLogitsProcessor(LogitsProcessor):
    """Subtract a fixed penalty from every token already generated in the reply."""

    def __init__(self, penalty: float, prompt_length: int):
        self.penalty = penalty
        self.prompt_length = prompt_length

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        generated_ids = input_ids[:, self.prompt_length :]
        if not generated_ids.numel():
            return scores

        # Repeated indices gather the same score, so each token receives the penalty once.
        return scores.scatter(1, generated_ids, scores.gather(1, generated_ids) - self.penalty)


def read_samples(path: str | Path | None) -> list[Sample]:
    if not path:
        raise ValueError("Choose a sample text file.")

    samples = []
    with Path(path).open(encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                samples.append(Sample(**json.loads(line)))
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid sample on line {line_number}. {error}") from error

    if not samples:
        raise ValueError("The file contains no samples.")

    return samples


@contextmanager
def rescale_activation_steering(model, multiplier: float):
    """Temporarily multiply steering scales and restore their original values on exit.

    Based on peft.helpers.rescale_adapter_scale, which only works with LoRA.
    """
    if not math.isfinite(multiplier):
        raise ValueError("The steering multiplier must be finite.")

    layers = {layer: layer.scaling.copy() for layer in model.modules() if isinstance(layer, ActivationSteeringLayer)}
    if not layers:
        raise ValueError("Load an Activation Steering adapter before rescaling.")

    try:
        for layer, scaling in layers.items():
            for name, scale in scaling.items():
                layer.set_scale(name, scale * multiplier)
        yield
    finally:
        for layer, scaling in layers.items():
            for name, scale in scaling.items():
                layer.set_scale(name, scale)


def adapter_name(name: str) -> str:
    name = name.strip()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name):
        raise ValueError("Use 1–64 letters, numbers, hyphens, or underscores, starting with a letter or number.")
    return name


def parse_lora_targets(value: str | list[str] | None, *, allow_empty_list: bool = False) -> str | list[str] | None:
    if isinstance(value, str):
        value = value.strip()
        if not value.startswith("["):
            return value or None

        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            # A regex can also start with a character class.
            return value

    if value is None:
        return None
    if any(not isinstance(module, str) or not module.strip() for module in value):
        raise ValueError("Enter a JSON list of non-empty module names.")

    targets = [module.strip() for module in value]
    return targets if allow_empty_list else targets or None


def generic_peft_config(method: str, target_modules: str | None, config_json: str | None) -> PeftConfig:
    if method not in OTHER_PEFT_METHODS:
        raise ValueError("Choose a PEFT method from the dropdown.")

    kwargs = json.loads((config_json or "").strip() or "{}")
    if not isinstance(kwargs, dict):
        raise TypeError("Enter the PEFT configuration as a JSON object.")

    config_cls = PEFT_TYPE_TO_CONFIG_MAPPING[method]
    if "target_modules" in config_cls.__dataclass_fields__ and "target_modules" not in kwargs:
        kwargs["target_modules"] = parse_lora_targets(
            target_modules, allow_empty_list=bool(kwargs.get("target_parameters"))
        )

    kwargs.setdefault("task_type", TaskType.CAUSAL_LM)
    kwargs["peft_type"] = method
    return get_peft_config(kwargs)


def load_weights(source: str | Path, *, revision: str | None = None):
    device = torch.device(infer_device())
    device_module = getattr(torch, device.type, torch.cuda)
    if device.type == "cpu":
        dtype = torch.float32
    else:
        dtype = torch.float16 if not device_module.is_bf16_supported() else torch.bfloat16

    return AutoModelForCausalLM.from_pretrained(
        source,
        revision=revision,
        local_files_only=revision is None,
        dtype=dtype,
        device_map={"": device},
        use_safetensors=True,
        trust_remote_code=False,
        # Transformers can fetch optional GPU kernels even when loading local weights.
        use_kernels=False,
    ).eval()


class SteeringSession:
    def __init__(self):
        self.model = self.tokenizer = None
        self.model_id: str | None = None
        self.model_snapshot: Path | None = None
        self.pending_model_id: str | None = None

        self.active_checkpoint: Path | None = None
        self.samples: list[Sample] = []
        self.trained_adapters: dict[tuple[str, str], AdapterCheckpoint] = {}
        self.temp_dir = None

    @property
    def workspace(self) -> Path:
        if self.temp_dir is None:
            self.temp_dir = TemporaryDirectory(prefix="peft-steering-")
        return Path(self.temp_dir.name)

    def close(self) -> None:
        self.model = None
        if self.temp_dir is not None:
            self.temp_dir.cleanup()

    def load_model(self, model_id: str, *, allow_download: bool = False) -> bool:
        """Load a model and return False if the offline attempt needs more files."""
        validate_repo_id(model_id)
        if Path(model_id).exists():
            raise ValueError("Enter a Hugging Face Hub model ID.")

        if self.model_id == model_id and self.model is not None:
            return True

        if allow_download:
            snapshot = Path(hf_hub_download(model_id, CONFIG_NAME)).parent
            source, revision = model_id, snapshot.name
        else:
            try:
                snapshot = Path(snapshot_download(model_id, local_files_only=True))
            except IncompleteSnapshotError as error:
                # The snapshot may only be missing files that Transformers does not need.
                snapshot = Path(error.snapshot_path)
            except LocalEntryNotFoundError:
                return False

            if not (snapshot / CONFIG_NAME).is_file():
                return False

            # Use the cache directory directly. Some Hub lookups ignore local_files_only for repo IDs.
            source, revision = snapshot, None

        try:
            # A snapshot can be partial. Resolve both the tokenizer and the weights at the same commit.
            tokenizer = AutoTokenizer.from_pretrained(
                source, revision=revision, local_files_only=not allow_download, trust_remote_code=False
            )
            if not tokenizer.vocab_size:
                raise OSError(f"No tokenizer vocabulary was found for {model_id}.")

            # Release the old weights before allocating the new ones. Keep its snapshot until the switch succeeds.
            self.model = self.active_checkpoint = None
            self.model = load_weights(source, revision=revision)
        except OSError:
            if allow_download:
                raise
            return False

        self.model_snapshot = snapshot
        self.model_id, self.tokenizer = model_id, tokenizer
        return True

    def get_model(self):
        if self.model_snapshot is None:
            raise ValueError("Load a base model first.")

        if self.model is None:
            self.model = load_weights(self.model_snapshot)

        return self.model

    def has_chat_template(self) -> bool:
        try:
            self.tokenizer.get_chat_template()
        except ValueError:
            return False
        return True

    def prompt_inputs(self, prompt: str | None, use_template: bool, instruction: str | None = None):
        if not prompt or not prompt.strip():
            raise ValueError("Enter a prompt.")

        if not use_template:
            return self.tokenizer(prompt, return_tensors="pt")

        if not self.has_chat_template():
            raise ValueError("This tokenizer has no default chat template. Turn off the chat template to continue.")

        messages = []
        if instruction and instruction.strip():
            messages.append({"role": "system", "content": instruction})
        messages.append({"role": "user", "content": prompt})
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def unload_adapter(self) -> None:
        if isinstance(self.model, PeftModel):
            if self.model.peft_type in (PeftType.LORA, PeftType.ACTIVATION_STEERING):
                self.model = self.model.unload()
            else:
                # Arbitrary PEFT methods can modify base weights or have no unload implementation.
                self.model = None
        self.active_checkpoint = None

    def activate(self, checkpoint: Path | None) -> None:
        self.get_model()
        if self.active_checkpoint == checkpoint:
            return

        self.unload_adapter()
        if checkpoint is None:
            self.get_model()
            return

        try:
            self.model = PeftModel.from_pretrained(self.get_model(), str(checkpoint)).eval()
        except Exception:
            # A failed load may have already injected layers into the underlying model.
            self.model = None
            raise

        self.active_checkpoint = checkpoint

    def generate(
        self,
        prompt: str | None,
        use_template: bool,
        instruction: str | None,
        max_new_tokens: int,
        checkpoint: Path | None,
        scale: float,
        *,
        do_sample: bool = False,
        presence_penalty: float | None = 0.0,
        **generation_kwargs,
    ) -> str:
        self.activate(checkpoint)
        inputs = self.prompt_inputs(prompt, use_template, instruction).to(self.model.device)
        prompt_length = inputs.input_ids.shape[1]

        if presence_penalty:
            if not math.isfinite(presence_penalty):
                raise ValueError("The presence penalty must be finite.")

            processors = LogitsProcessorList(generation_kwargs.get("logits_processor") or [])
            processors.append(PresencePenaltyLogitsProcessor(presence_penalty, prompt_length))
            generation_kwargs["logits_processor"] = processors
            generation_kwargs.setdefault("renormalize_logits", True)

        scaling = nullcontext()
        if checkpoint is not None:
            if self.model.peft_type == PeftType.LORA:
                if not math.isfinite(scale):
                    raise ValueError("The adapter multiplier must be finite.")
                scaling = rescale_adapter_scale(self.model, scale)
            elif self.model.peft_type == PeftType.ACTIVATION_STEERING:
                scaling = rescale_activation_steering(self.model, scale)
            elif scale != 1.0:
                raise ValueError("Use an adapter multiplier of 1 for this PEFT method.")

        pad_token = self.tokenizer.pad_token_id
        if pad_token is None:
            pad_token = self.tokenizer.eos_token_id

        with torch.inference_mode(), scaling:
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                pad_token_id=pad_token,
                **generation_kwargs,
            )
        return self.tokenizer.decode(output[0, prompt_length:], skip_special_tokens=True)

    def sample_batch(self, sample: Sample) -> dict[str, torch.Tensor]:
        prompt_ids = self.prompt_inputs(sample.prompt, sample.chat_template).input_ids
        reply_ids = self.tokenizer(sample.reply, add_special_tokens=False, return_tensors="pt").input_ids
        if not prompt_ids.numel() or not reply_ids.numel():
            raise ValueError("The prompt and reply must each contain tokens.")

        # Mask the context so only the completion contributes to the causal LM loss.
        return {
            "input_ids": torch.cat([prompt_ids, reply_ids], dim=1),
            "labels": torch.cat([torch.full_like(prompt_ids, -100), reply_ids], dim=1),
        }

    def training_examples(self, negative_loss_weight: float):
        if not self.samples:
            raise ValueError("Add at least one positive or negative sample.")
        if negative_loss_weight < 0:
            raise ValueError("Set a negative loss weight >= 0.")

        examples = [
            (self.sample_batch(sample), 1.0 if sample.label == "positive" else -negative_loss_weight)
            for sample in self.samples
            if negative_loss_weight > 0 or sample.label == "positive"
        ]
        if not examples:
            raise ValueError("Add a positive sample or set a negative loss weight above 0.")

        return examples

    def training_key(self, name: str) -> tuple[str, str]:
        if self.model_id is None:
            raise ValueError("Load a base model first.")

        key = (self.model_id, adapter_name(name))
        if key in self.trained_adapters:
            raise ValueError("An adapter with that name already exists in this session.")

        return key

    @contextmanager
    def training_adapter(self, config):
        self.unload_adapter()
        try:
            self.model = get_peft_model(self.get_model(), config).eval()
        except Exception:
            # A failed injection can leave the base model partially adapted.
            self.model = None
            raise

        try:
            yield self.model
        finally:
            self.model.eval()
            self.unload_adapter()

    def save_trained_adapter(self, model: PeftModel, key: tuple[str, str]) -> AdapterCheckpoint:
        path = self.workspace / uuid4().hex
        config = model.peft_config["default"]
        # A checkpoint trained from a cache directory still belongs to the Hub model.
        config.base_model_name_or_path = key[0]
        model.save_pretrained(path, save_embedding_layers=False)
        return AdapterCheckpoint(path, config.peft_type)

    def train(
        self,
        name: str,
        num_neurons: int,
        init_val: float,
        target_modules: str,
        skip_last: int,
        progress,
        *,
        negative_loss_weight: float = DEFAULT_NEGATIVE_LOSS_WEIGHT,
        multiplier: float = 1.0,
    ) -> str:
        self.get_model()
        key = self.training_key(name)

        if not math.isfinite(init_val) or init_val <= 0 or num_neurons <= 0:
            raise ValueError("Set a positive number of neurons and initial dose.")
        if multiplier is None or not math.isfinite(multiplier):
            raise ValueError("The adapter multiplier must be finite.")

        targets = [target.strip() for target in target_modules.split(",") if target.strip()]
        if not targets:
            raise ValueError("Enter at least one target module suffix.")

        num_layers = self.model.config.get_text_config().num_hidden_layers
        if not 0 <= skip_last < num_layers:
            raise ValueError(f"Choose how many final layers to skip, from 0 to {num_layers - 1}.")

        examples = self.training_examples(negative_loss_weight)
        config = ActivationSteeringConfig(
            task_type=TaskType.CAUSAL_LM,
            target_modules=targets,
            layers_to_transform=list(range(num_layers - skip_last)) if skip_last else None,
        )

        base_losses = {1.0: [], -negative_loss_weight: []}
        steered_losses = {weight: [] for weight in base_losses}

        # Selection needs a fresh adapter whose doses start at zero on every target.
        with self.training_adapter(config) as model:
            progress(0.1, desc="Calibrating doses")
            inputs = self.tokenizer(CALIBRATION_TEXT, return_tensors="pt").to(model.device)
            calibrate_activation_steering(model, {**inputs, "use_cache": False})

            def reply_loss(batch):
                device_batch = {key: value.to(model.device) for key, value in batch.items()}
                return model(**device_batch, use_cache=False).loss

            def train_step():
                for index, (batch, weight) in enumerate(examples):
                    progress(0.2 + 0.4 * index / len(examples), desc=f"Scoring sample {index + 1} of {len(examples)}")
                    loss = reply_loss(batch)
                    # The doses are zero here, so reuse this forward pass as the base comparison.
                    base_losses[weight].append(loss.detach())
                    # Descending the negative loss makes unwanted replies less likely.
                    (weight * loss).backward()

            select_neurons(model, train_step, num_neurons=num_neurons, init_val=init_val)

            with torch.no_grad(), rescale_activation_steering(model, multiplier):
                for index, (batch, weight) in enumerate(examples):
                    progress(
                        0.6 + 0.3 * index / len(examples),
                        desc=f"Evaluating steered sample {index + 1} of {len(examples)}",
                    )
                    steered_losses[weight].append(reply_loss(batch))

            checkpoint = self.save_trained_adapter(model, key)

        self.trained_adapters[key] = checkpoint

        diagnostics = [
            f"Training samples {len(base_losses[1.0])} positive and {len(base_losses[-negative_loss_weight])} negative",
            f"Negative loss weight {negative_loss_weight:g}",
            f"Mean reply loss at adapter multiplier {multiplier:g}",
        ]
        for weight, label in ((1.0, "Positive"), (-negative_loss_weight, "Negative")):
            if not base_losses[weight]:
                continue

            before = torch.stack(base_losses[weight]).float().mean().item()
            after = torch.stack(steered_losses[weight]).float().mean().item()
            diagnostics.append(f"{label} | base {before:.4f} => {after:.4f} (change {after - before:+.4f})")

        diagnostics.extend(["", "Selected neurons and saved doses"])
        for projection, spec in config.steering_pattern.items():
            diagnostics.extend(
                f"{projection} | neuron {index} | dose {dose:+g}"
                for index, dose in zip(spec["indices"], spec["init_val"])
            )

        return "\n".join(diagnostics)

    def collate_training_batch(self, examples):
        batches, loss_weights = zip(*examples)
        inputs = [batch["input_ids"].squeeze(0) for batch in batches]
        labels = [batch["labels"].squeeze(0) for batch in batches]
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id or 0

        return {
            "input_ids": pad_sequence(inputs, batch_first=True, padding_value=pad_id),
            "attention_mask": pad_sequence([torch.ones_like(ids) for ids in inputs], batch_first=True),
            "labels": pad_sequence(labels, batch_first=True, padding_value=-100),
            "loss_weights": torch.tensor(loss_weights, dtype=torch.float32),
        }

    def train_lora(
        self,
        name: str,
        epochs: int,
        learning_rate: float,
        rank: int,
        lora_alpha: int,
        batch_size: int,
        activation_checkpointing: bool,
        negative_loss_weight: float,
        progress,
        *,
        target_modules: str | list[str] | None = "all-linear",
        target_parameters: str | list[str] | None = None,
    ) -> str:
        if min(rank, lora_alpha) < 1:
            raise ValueError("Set positive values for rank and LoRA alpha.")

        parameter_targets = parse_lora_targets(target_parameters)
        if isinstance(parameter_targets, str):
            raise TypeError("Target parameters must be a JSON list of parameter names or blank.")

        # With parameter targets, an explicit empty module list selects only the parameters.
        targets = parse_lora_targets(target_modules, allow_empty_list=bool(parameter_targets))
        config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=rank,
            lora_alpha=lora_alpha,
            target_modules=targets,
            target_parameters=parameter_targets,
        )
        return self.train_peft(
            name, config, epochs, learning_rate, batch_size, activation_checkpointing, negative_loss_weight, progress
        )

    def train_peft(
        self,
        name: str,
        config: PeftConfig,
        epochs: int,
        learning_rate: float,
        batch_size: int,
        activation_checkpointing: bool,
        negative_loss_weight: float,
        progress,
    ) -> str:
        self.get_model()
        key = self.training_key(name)
        if min(epochs, batch_size) < 1:
            raise ValueError("Set positive values for epochs and batch size.")
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Set a finite, positive learning rate.")

        examples = self.training_examples(negative_loss_weight)
        batches = DataLoader(examples, batch_size=batch_size, shuffle=True, collate_fn=self.collate_training_batch)
        positive = sum(weight > 0 for _, weight in examples)
        diagnostics = [
            f"Training on {positive} positive and {len(examples) - positive} negative samples.",
            f"Negative loss weight: {negative_loss_weight:g}",
        ]

        with self.training_adapter(config) as model:
            base_model = model.get_base_model()
            try:
                if activation_checkpointing:
                    base_model.activation_checkpointing_enable()

                model.train()
                parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
                optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0)

                for epoch in range(1, epochs + 1):
                    loss_sum = grad_norm_sum = 0.0
                    for step, batch in enumerate(batches, start=1):
                        batch = {key: value.to(model.device) for key, value in batch.items()}
                        loss_weights = batch.pop("loss_weights")
                        # The logit at each position predicts the token at the next position.
                        labels = batch.pop("labels")[:, 1:]
                        reply_mask = labels != -100

                        optimizer.zero_grad(set_to_none=True)
                        # Prompt-learning methods may prepend virtual tokens to the logits.
                        sequence_length = batch["input_ids"].shape[1]
                        reply_logits = model(**batch, use_cache=False).logits[:, -sequence_length:-1][reply_mask]
                        token_losses = cross_entropy(reply_logits.float(), labels[reply_mask], reduction="none")
                        # Normalize by reply length before applying each example's loss weight.
                        token_weights = loss_weights / reply_mask.sum(dim=1)
                        weighted_losses = token_losses * token_weights[:, None].expand_as(labels)[reply_mask]
                        loss = weighted_losses.sum() / len(loss_weights)
                        loss_value = loss.item()
                        if not math.isfinite(loss_value):
                            raise ValueError(
                                "Training produced a non-finite loss. Try other hyper-parameters like lower lr."
                            )

                        loss.backward()
                        grad_norm = clip_grad_norm_(parameters, max_norm=1.0, error_if_nonfinite=True).item()
                        optimizer.step()

                        loss_sum += loss_value * len(loss_weights)
                        grad_norm_sum += grad_norm
                        progress(
                            ((epoch - 1) * len(batches) + step) / (epochs * len(batches)),
                            desc=f"Epoch {epoch}/{epochs}, step {step}/{len(batches)} | "
                            f"loss {loss_value:.4f} | grad norm {grad_norm:.4f}",
                        )

                    diagnostics.append(
                        f"Epoch {epoch}/{epochs} | train loss {loss_sum / len(examples):.4f} | "
                        f"mean grad norm {grad_norm_sum / len(batches):.4f}"
                    )

                checkpoint = self.save_trained_adapter(model, key)
            finally:
                if activation_checkpointing:
                    base_model.activation_checkpointing_disable()
                    base_model.disable_input_require_grads()

        self.trained_adapters[key] = checkpoint
        return "\n".join(diagnostics)

    def saved_adapters(self) -> dict[str, AdapterCheckpoint]:
        if self.model_id is None or not ADAPTER_DIR.is_dir():
            return {}

        saved = {}
        for checkpoint in sorted(ADAPTER_DIR.iterdir()):
            if not (checkpoint / "adapter_model.safetensors").is_file():
                continue

            try:
                config = json.loads((checkpoint / "adapter_config.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(config, dict) or config.get("base_model_name_or_path") != self.model_id:
                continue

            peft_type = config.get("peft_type")
            if isinstance(peft_type, str) and peft_type in ADAPTER_LABELS:
                saved[checkpoint.name] = AdapterCheckpoint(checkpoint, PeftType(peft_type))

        return saved

    def checkpoint_for(self, selection: str) -> Path | None:
        if selection == "base":
            return None

        source, _, name = selection.partition(":")
        if source == "session":
            checkpoint = self.trained_adapters.get((self.model_id, name))
        else:
            checkpoint = self.saved_adapters().get(name)

        if checkpoint is None:
            raise ValueError("Choose an adapter for the loaded model.")
        return checkpoint.path

    def save_adapter(self, selection: str, name: str) -> Path:
        checkpoint = self.checkpoint_for(selection)
        if checkpoint is None:
            raise ValueError("Select an adapter to save.")

        destination = ADAPTER_DIR / adapter_name(name)
        ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise ValueError(f"An adapter named {destination.name} is already saved.")

        # Publish only after the entire checkpoint has been copied.
        with TemporaryDirectory(dir=ADAPTER_DIR) as staging:
            copy = Path(staging) / "checkpoint"
            shutil.copytree(checkpoint, copy)
            copy.rename(destination)
        return destination

    def export_samples(self) -> str:
        if not self.samples:
            raise ValueError("Add samples before exporting.")

        directory = self.workspace / uuid4().hex
        directory.mkdir()
        path = directory / "samples.txt"
        with path.open("w", encoding="utf-8") as file:
            for sample in self.samples:
                file.write(json.dumps(asdict(sample), ensure_ascii=False) + "\n")
        return str(path)
