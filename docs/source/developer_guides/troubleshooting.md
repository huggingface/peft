<!--Copyright 2023 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->

# Troubleshooting

If you encounter any issue when using PEFT, please check the following list of common issues and their solutions.

## Examples don't work

Examples often rely on the most recent package versions, so please ensure they're up-to-date. In particular, check the following package versions:

- `peft`
- `transformers`
- `accelerate`
- `torch`

In general, you can update the package version by running this command inside your Python environment:

```bash
python -m pip install -U <package_name>
```

Installing PEFT from source is useful for keeping up with the latest developments:

```bash
python -m pip install git+https://github.com/huggingface/peft
```

## Dtype-related issues

### ValueError: Attempting to unscale FP16 gradients

This error probably occurred because the model was loaded with `dtype=torch.float16` and then used in an automatic mixed precision (AMP) context, e.g. by setting `fp16=True` in the [`~transformers.Trainer`] class from 🤗 Transformers. The reason is that when using AMP, trainable weights should never use fp16. To make this work without loading the whole model in fp32, add the following to your code:

```python
peft_model = get_peft_model(...)

# add this:
for param in model.parameters():
    if param.requires_grad:
        param.data = param.data.float()

# proceed as usual
trainer = Trainer(model=peft_model, fp16=True, ...)
trainer.train()
```

Alternatively, you can use the [`~utils.cast_mixed_precision_params`] function to correctly cast the weights:

```python
from peft import cast_mixed_precision_params

peft_model = get_peft_model(...)
cast_mixed_precision_params(peft_model, dtype=torch.float16)

# proceed as usual
trainer = Trainer(model=peft_model, fp16=True, ...)
trainer.train()
```

> [!TIP]
> Starting from PEFT version v0.12.0, PEFT automatically promotes the dtype of adapter weights from `torch.float16` and `torch.bfloat16` to `torch.float32` where appropriate. To _prevent_ this behavior, you can pass `autocast_adapter_dtype=False` to [`~get_peft_model`], to [`~PeftModel.from_pretrained`], and to [`~PeftModel.load_adapter`].

### Selecting the dtype of the adapter

Most PEFT methods, like LoRA, work by adding trainable adapter weights. By default, those weights are stored in float32 dtype (fp32), i.e. at a relatively high precision. Therefore, even if the base model is loaded in float16 (fp16) or bfloat16 (bf16), the adapter weights are float32. When the adapter results are calculated during the forward pass, the input will typically be in the dtype of the base model, thus it will be upcast to float32 if necessary, then cast back to the original dtype.

If you prefer to have the adapter weights in the lower precision of the base model, i.e. in float16 or bfloat16, you can pass `autocast_adapter_dtype=False` when creating the model ([`~get_peft_model`]) or loading the model ([`~PeftModel.from_pretrained`]). There are some advantages and disadvantages to this:

Advantages of half precision adapter:
- computation slightly faster
- slightly less memory
- smaller file size of checkpoint (half the size)

Disadvantages of half precision adapter:
- slightly worse loss
- higher risk of overflow or underflow

Note that for most use cases, overall runtime and memory cost will be determined by the size of the base model and by the dataset, while the dtype of the PEFT adapter will only have a small impact.

### LoRA weight tying with float16 or bfloat16 models

When targeting tied layers like `embed_tokens` and `lm_head` with `ensure_weight_tying=True` (see the [weight tying section](../package_reference/lora#weight-tying)), the LoRA weights of `lm_head` are views of the LoRA weights of `embed_tokens`. With PEFT <= v0.22, upcasting the adapter weights of a float16 or bfloat16 model to float32 (the default, see above) silently untied these weights, so both layers were trained separately. Since PEFT v1.0, the weights stay tied.

If you load an adapter that was trained this way, PEFT warns that the LoRA weights of `lm_head` "have diverged" from those of `embed_tokens`. To reproduce the outputs of the trained adapter, these weights are then loaded untied. If you need them to be tied, train the adapter again with a recent PEFT version.

Untied weights do not necessarily round-trip to bitwise-identical logits. For example, a weight may retain transposed strides after it stops sharing storage, whereas safetensors stores it contiguously. Different layouts can change floating-point rounding even when the weight values are the same. Low-memory loading can also round adapter weights through the base model's dtype before upcasting them again.

Please note the following limitations of LoRA weight tying:

- Since the LoRA weights of `lm_head` are views of the LoRA weights of `embed_tokens`, they are separate `nn.Parameter`s that share the same storage. Optimizers that keep a state per parameter, like Adam or AdamW, therefore keep two states for the same weights and update them twice per step. As a result, training is not exactly equivalent to training a single tied weight. Optimizers without state, like plain SGD, are not affected.
- Only `init_lora_weights=True`, `False`, `"gaussian"`, and `"nora"` are supported. Other initialization methods would untie the LoRA weights or modify the shared base weight, so they raise an error.

### Running a model in float16 on CPU can be much slower

If you run a model that was loaded in float16 (fp16) on the CPU, the forward pass can be much slower than for the same model loaded in float32 (fp32). How large the difference is depends on the ops the model uses, as PyTorch's CPU kernels are not equally well optimized for all dtypes. For a Mixtral model with LoRA on the fused expert parameters, for instance, a forward pass took 18 s in fp16 but 0.8 s in fp32 on the same CPU. The time there is spent in `baddbmm`, which folds the low-rank product into the full expert weights on every forward pass and is about 20x slower in fp16 than in fp32 or bfloat16 (bf16); ops like `linear` or elementwise additions are barely affected.

This can also happen implicitly: if the checkpoint on the Hub stores `torch_dtype: float16`, then loading it without passing a dtype gives you an fp16 model, even on CPU. Pass the dtype explicitly to avoid this:

```python
import torch
from transformers import AutoModelForCausalLM

# implicitly fp16 on CPU if the checkpoint is stored in fp16 -> slow
model = AutoModelForCausalLM.from_pretrained(model_id)

# explicitly fp32 -> much faster on CPU
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
```

If you want to save memory and bfloat16 (bf16) is precise enough for your use case, use that instead -- bf16 is the reduced precision dtype for which PyTorch has optimized CPU kernels.

## Training runs but the model does not improve

If training appears healthy (the loss goes down, checkpoints are saved without errors) but the resulting model performs no better than the base model, check whether the trainable parameters actually changed during training:

```python
# before training
sample_param = next(p for p in model.parameters() if p.requires_grad)
before = sample_param.detach().clone()

# ... train for at least three optimizer steps ...

after = next(p for p in model.parameters() if p.requires_grad)
print("weights updated:", not torch.allclose(before, after.detach().cpu()))
```

### Missing forward or backward hooks

If the weights did not move, a likely cause is that parameter references were captured before the parameters were materialized on their target device. This can happen when the base model is wrapped with [`get_peft_model`] while its parameters have not yet been moved to the target device, and a third-party library then registers forward/backward hooks (for example, per-sample gradient hooks from a differential privacy framework) or an optimizer is created before the first forward call. When the parameters are materialized later, those hooks and optimizer references point at stale tensors and every update becomes a silent no-op.

To avoid this, use the following order:

1. Load the base model and move it to the target device (e.g. `model.to(device)`).
2. Wrap it with [`get_peft_model`].
3. Only then register hooks or create the optimizer.

### Target modules don't match the model

If training runs without errors but the loss barely moves — or the model shows no improvement after fine-tuning — the configured `target_modules` (or the default `target_modules` if not specified otherwise by the user) may not match the actual module names in the model. This is common with hybrid architectures such as Mamba, Jamba, or NemotronH, which use different layer names than standard Transformer models.

PEFT raises an error only when *none* of the configured `target_modules` match any module in the model. If *some* match and *some* do not, the non-matching entries are silently skipped — there is no warning. A large fraction of the model can remain frozen without any indication.

The first diagnostic is to check the trainable parameter count:

```python
from peft import LoraConfig, get_peft_model

config = LoraConfig(target_modules=["q_proj", "v_proj", "gate_proj"])
model = get_peft_model(base_model, config)
model.print_healthcheck()
```

If the reported number is much lower than expected, inspect the adapter layers in the model:

```python
print(model.get_layer_status())
```

This returns a list of `TunerLayerStatus` entries showing each adapter layer's name, module type, enabled state, and active adapters. Alternatively, printing the model repr (`print(model)`) gives an overview of the full module hierarchy, which is useful for identifying the correct layer names on unfamiliar architectures.

Any `target_modules` entry that does not correspond to a module in the model is silently skipped. Update `target_modules` to match the actual module names.

> [!TIP]
> This issue affects all PEFT methods that use `target_modules` (LoRA, LoHa, IA³, etc.), not just LoRA. The diagnostic steps are the same regardless of the method. If you are unsure which module names a given architecture uses, check the model's documentation or inspect `model.named_modules()` before configuring the adapter.

### The model never learns to generate a special token

Some checkpoints contain special tokens that were never trained, for instance the tags of a chat template like `<tool_call>`. Their input embedding rows are often, but not always, zero: untrained tokens may keep a random initialization. Their output embedding (`lm_head`) rows are often identical to those of many other untrained tokens. Most PEFT methods keep both layers frozen, so the model cannot learn to generate such a token: tokens with identical output embedding rows always receive identical logits. The training loss still decreases, because the rest of the sequence is learned. For an example of near-zero input rows, see the tool-call tags in Qwen2.5-Coder-7B-Instruct.

By passing `runtime_checks="warn"` (or `"raise"`) to [`get_peft_model`], PEFT can look for this during the first training batches and report the affected token ids. The check only works if the input embedding rows of these tokens are (near) zero. It is off by default and adds a small runtime overhead to the first training batches only. To fix it, make the rows of these tokens trainable with `trainable_token_indices`. Since the trainable rows start from the current values, initialize them first, e.g. with the mean embedding of a related text:

```python
tokens = ["<tool_call>", "</tool_call>"]
token_ids = tokenizer.convert_tokens_to_ids(tokens)

input_embeddings = base_model.get_input_embeddings().weight
output_embeddings = base_model.get_output_embeddings().weight
with torch.no_grad():
    for token_id, text in zip(token_ids, ["tool call", "end of tool call"]):
        text_ids = tokenizer.encode(text, add_special_tokens=False)
        input_embeddings[token_id] = input_embeddings[text_ids].mean(0)
        output_embeddings[token_id] = output_embeddings[text_ids].mean(0)

lora_config = LoraConfig(..., trainable_token_indices={"embed_tokens": token_ids, "lm_head": token_ids})
peft_model = get_peft_model(base_model, lora_config)
```

The check treats an embedding output with `grad_fn` as trainable. However, a trainable transformation can preserve zero vectors: for example, an OFT rotation or HiRA elementwise scaling produces an output with `grad_fn`, yet a zero row stays zero. In general, trainable parameters do not guarantee that a zero input vector can become nonzero. For these zero-preserving transformations, the check skips inspection and removes itself without reporting when its batch budget expires.

The `lm_head` entry is only needed if the output embedding is not tied to the input embedding, otherwise trainable tokens keep the tied layer updated automatically. Alternatively, or if you're not using LoRA, add the embedding layers to `target_modules` or `modules_to_save` if the PEFT method supports it, see [Extending the vocabulary](#extending-the-vocabulary).

Some inference engines do not load trainable tokens from a LoRA checkpoint. In that case, merge the adapter into the base model with [`~LoraModel.merge_and_unload`] before serving it.

## Bad results from a loaded PEFT model

There can be several reasons for getting a poor result from a loaded PEFT model which are listed below. If you're still unable to troubleshoot the problem, see if anyone else had a similar [issue](https://github.com/huggingface/peft/issues) on GitHub, and if you can't find any, open a new issue.

When opening an issue, it helps a lot if you provide a minimal code example that reproduces the issue. Also, please report if the loaded model performs at the same level as the model did before fine-tuning, if it performs at a random level, or if it is only slightly worse than expected. This information helps us identify the problem more quickly.

### Random deviations

If your model outputs are not exactly the same as previous runs, there could be an issue with random elements. For example:

1. please ensure it is in `.eval()` mode, which is important, for instance, if the model uses dropout
2. if you use [`~transformers.GenerationMixin.generate`] on a language model, there could be random sampling, so obtaining the same result requires setting a random seed
3. if you used quantization and merged the weights, small deviations are expected due to rounding errors

### Incorrectly loaded model

Please ensure that you load the model correctly. A common error is trying to load a _trained_ model with [`get_peft_model`] which is incorrect. Instead, the loading code should look like this:

```python
from peft import PeftModel, PeftConfig

base_model = ...  # to load the base model, use the same code as when you trained it
config = PeftConfig.from_pretrained(peft_model_id)
peft_model = PeftModel.from_pretrained(base_model, peft_model_id)
```

### Optimized execution paths bypassing adapters

Some optimized execution paths read module weights directly instead of calling their `forward` methods. This can skip changes made by unmerged adapters without warning, even if the adapter is active. The problem can affect different modules and PEFT methods.

For example, PyTorch's native `torch.nn.TransformerEncoder` can use a fused path during evaluation with `torch.no_grad()` or `torch.inference_mode()`. This path can skip adapters in `TransformerEncoderLayer` submodules, such as LoRA adapters on `linear1` and `linear2`. Training may work correctly while evaluation ignores the adapter changes. See [issue #3976](https://github.com/huggingface/peft/issues/3976) for a reproduction.

If you suspect this problem, first check that the adapter is enabled and active with [`~PeftModel.get_layer_status`]. Compare outputs on the same inputs in evaluation mode with and without the adapter, and then with the optimization disabled. Use a trained adapter that changes the outputs, since newly initialized LoRA adapters usually have no effect. Small numerical differences are normal.

For an unmerged adapter on a native encoder in eager mode, compare the outputs for the same tensor input `x`:

```python
import torch

model.eval()
previous = torch.backends.mha.get_fastpath_enabled()
try:
    with torch.inference_mode():
        torch.backends.mha.set_fastpath_enabled(True)
        fast_output = model(x)

        torch.backends.mha.set_fastpath_enabled(False)
        reference_output = model(x)
finally:
    torch.backends.mha.set_fastpath_enabled(previous)

print((fast_output - reference_output).abs().max().item())
```

An enabled backend flag alone does not mean that the fused path runs; its use also depends on the model, inputs, and runtime conditions. Inspect the enclosing module's `forward` implementation for direct weight access or fused operator calls. Be careful when debugging with forward hooks: registering a hook can itself disable an optimization and change the behavior you are investigating.

For native encoders in eager mode, `torch.backends.mha.set_fastpath_enabled(False)` is a workaround that keeps adapters unmerged. This setting is process-wide, can affect other models and performance, and should not be toggled independently by concurrent requests. For other optimized paths, disable the affected optimization or use an implementation that calls the adapted modules. If the PEFT method and quantization setup allow it, you can also merge the adapters with [`~LoraModel.merge_and_unload`] and use the returned model for inference. The adapter changes are then included in the base weights. Merging removes the adapter wrappers, so keep your original checkpoints if you need to switch adapters or resume training.

### Randomly initialized layers

For some tasks, it is important to correctly configure `modules_to_save` in the config to account for randomly initialized layers.

As an example, this is necessary if you use LoRA to fine-tune a language model for sequence classification because 🤗 Transformers adds a randomly initialized classification head on top of the model. If you do not add this layer to `modules_to_save`, the classification head won't be saved. The next time you load the model, you'll get a _different_ randomly initialized classification head, resulting in completely different results.

PEFT tries to correctly guess the `modules_to_save` if you provide the `task_type` argument in the config. This should work for transformers models that follow the standard naming scheme. It is always a good idea to double check though because we can't guarantee all models follow the naming scheme.

When you load a transformers model that has randomly initialized layers, you should see a warning along the lines of:

```
Some weights of <MODEL> were not initialized from the model checkpoint at <ID> and are newly initialized: [<LAYER_NAMES>].
You should probably TRAIN this model on a down-stream task to be able to use it for predictions and inference.
```

The mentioned layers should be added to `modules_to_save` in the config to avoid the described problem.

[`~peft.PeftModel.healthcheck`] reports a `TASK_HEAD_NOT_SAVED` warning for the most common form of this mistake: a sequence classification, token classification or question answering head that was newly initialized when loading the base model but is not in `modules_to_save`, e.g. because `task_type` was not set. The check is skipped if the base model does not list its architectures in the config.

> [!TIP]
> As an example, when loading a model that is using the DeBERTa architecture for sequence classification, you'll see a warning that the following weights are newly initialized: `['classifier.bias', 'classifier.weight', 'pooler.dense.bias', 'pooler.dense.weight']`. From this, it follows that the `classifier` and `pooler` layers should be added to: `modules_to_save=["classifier", "pooler"]`.

### Extending the vocabulary

For many language fine-tuning tasks, extending the model's vocabulary is necessary since new tokens are being introduced. This requires extending the embedding layer to account for the new tokens and, depending on the fine-tuning method, also storing the embedding layer in addition to the adapter weights when saving the adapter. There are a few ways of achieving this ordered by parameter effectiveness:

- [trainable tokens](../package_reference/trainable_tokens), train only the specified tokens, optionally store only the updated values
- training an adapter on the embedding matrix, optionally store only the updated values
- full-finetuning of the embedding layer

#### Using trainable tokens

Let's start with trainable tokens, in this case its [LoRA integration](../package_reference/lora#efficiently-train-tokens-alongside-lora).  If you're interested in only training the new embeddings and nothing else, refer to the [standalone documentation](../package_reference/trainable_tokens).

To enable selective token training of the embedding layer, you'll need to supply the token ids of your newly added tokens via the `trainable_token_indices` parameter.  Optionally you can specify which layer to target if there is more than one embedding layer. For a Mistral model this could look like this:

```python
new_tokens = ['<think>', '</think>']
tokenizer.add_tokens(new_tokens)
base_model.resize_token_embeddings(len(tokenizer))

lora_config = LoraConfig(
    ...,
    trainable_token_indices={'embed_tokens': tokenizer.convert_tokens_to_ids(new_tokens)},
)
```

If your model uses tied weights (such as the `lm_head`), trainable tokens will try to resolve those and keep them updated as well, so in that case there should be no need for adding `modules_to_save=["lm_head"]`. This only works if the model uses the Transformers convention for tying weights.

Saving the model with `model.save_pretrained` may save the full embedding matrix instead of
only the difference as a precaution because the embedding matrix was resized. To save space you can disable this behavior by setting `save_embedding_layers=False` when calling `save_pretrained`. This is safe to do as long as you don't modify the embedding matrix through other means as well, as such changes will be not tracked by trainable tokens.

#### Using an adapter, e.g. LoRA

Prepare the embedding layer by adding it to the `target_modules` of your adapter config. For example, the Mistral config could look like this:

```python
config = LoraConfig(..., target_modules=["embed_tokens", "lm_head", "q_proj", "v_proj"])
```

Once added to `target_modules`, PEFT automatically stores the embedding layer when saving the adapter if the model has the [`~transformers.PreTrainedModel.get_input_embeddings`] and [`~transformers.PreTrainedModel.get_output_embeddings`]. This is generally the case for Transformers models.

If the model's embedding layer doesn't follow the Transformer's naming scheme but nevertheless implements `get_input_embeddings`, you can still save it by manually passing `save_embedding_layers=True` when saving the adapter:

```python
model = get_peft_model(...)
# train the model
model.save_pretrained("my_adapter", save_embedding_layers=True)
```

For inference, load the base model first and resize it the same way you did before you trained the model. After you've resized the base model, you can load the PEFT checkpoint.

For a complete example, please check out [this notebook](https://github.com/huggingface/peft/blob/main/examples/causal_language_modeling/peft_lora_clm_with_additional_tokens.ipynb).

#### Full fine-tuning

Full fine-tuning is more costly in terms of VRAM or storage space but if all else fails, you can fall back to this and see if it works for you. Achieve it by adding the name of the embedding layer to `modules_to_save`. Note that you need to add tied layers as well, e.g. `lm_head`. Example for a Mistral model with LoRA:

```python
config = LoraConfig(..., modules_to_save=["embed_tokens", "lm_head"], target_modules=["q_proj", "v_proj"])
```

### Getting a warning about "weights not being initialized from the model checkpoint"

When you load your PEFT model which has been trained on a task (for example, classification), you may get a warning like:

> Some weights of LlamaForSequenceClassification were not initialized from the model checkpoint at meta-llama/Llama-3.2-1B and are newly initialized: ['score.weight']. You should probably TRAIN this model on a down-stream task to be able to use it for predictions and inference.

Although this looks scary, it is most likely nothing to worry about. This warning comes from Transformers, and it isn't a PEFT specific warning. It lets you know that a randomly initialized classification head (`score`) is attached to the base model, and the head must be trained to produce sensible predictions.

When you get this warning _before_ training the model, PEFT automatically takes care of making the classification head trainable if you correctly passed the `task_type` argument to the PEFT config.

```python
from peft import LoraConfig, TaskType

lora_config = LoraConfig(..., task_type=TaskType.SEQ_CLS)
```

If your classification head does not follow the usual naming conventions from Transformers (which is rare), you have to explicitly tell PEFT the name of the head in `modules_to_save`.

```python
lora_config = LoraConfig(..., modules_to_save=["name-of-classification-head"])
```

To check the name of the classification head, print the model and it should be the last module.

If you get this warning from your inference code, i.e. _after_ training the model, when you load the PEFT model, you always have to load the Transformers model first. Since Transformers does not know that you will load PEFT weights afterwards, it still gives the warning.

As always, it is best practice to ensure the model works correctly for inference by running some validation on it.

### Run a training healthcheck

Before training, use [`~peft.PeftModel.print_healthcheck`] to get a compact, human readable summary of the state of the PEFT model. It is derived from the model and layer status APIs (see next section), and flags suspicious states such as inconsistent adapters, merged adapters, or a suspicious number trainable parameters.

```py
peft_model.print_healthcheck()
```

Pay special attention to the presence of "Findings" at the end of the report, which is included if irregularities were found.

If you prefer a dictionary output, which is JSON-serializable, use [`~peft.PeftModel.healthcheck`] instead:

```py
healthcheck = peft_model.healthcheck()
print(healthcheck.get("findings", "all good")
```

This check only inspects the model and its adapters. It does not validate your training loop, optimizer, or dataset. For prompt learning and adaption prompt, the report shows model information and parameter counts but omits layer status, which these methods do not support.

### Check layer and model status

Sometimes a PEFT model can end up in a bad state, especially when handling multiple adapters. There can be some confusion around what adapters exist, which one is active, which one is merged, etc. To help investigate this issue, call the [`~peft.PeftModel.get_layer_status`] and the [`~peft.PeftModel.get_model_status`] methods.

The [`~peft.PeftModel.get_layer_status`] method gives you a detailed overview of each targeted layer's active, merged, and available adapters.

```python
>>> from transformers import AutoModel
>>> from peft import get_peft_model, LoraConfig

>>> model_id = "google/flan-t5-small"
>>> model = AutoModel.from_pretrained(model_id)
>>> model = get_peft_model(model, LoraConfig())

>>> model.get_layer_status()
[TunerLayerStatus(name='model.encoder.block.0.layer.0.SelfAttention.q',
                  module_type='lora.Linear',
                  enabled=True,
                  active_adapters=['default'],
                  merged_adapters=[],
                  requires_grad={'default': True},
                  available_adapters=['default']),
 TunerLayerStatus(name='model.encoder.block.0.layer.0.SelfAttention.v',
                  module_type='lora.Linear',
                  enabled=True,
                  active_adapters=['default'],
                  merged_adapters=[],
                  requires_grad={'default': True},
                  available_adapters=['default']),
...]

>>> model.get_model_status()
TunerModelStatus(
    base_model_type='T5Model',
    adapter_model_type='LoraModel',
    peft_types={'default': 'LORA'},
    trainable_params=344064,
    total_params=60855680,
    num_adapter_layers=48,
    enabled=True,
    active_adapters=['default'],
    merged_adapters=[],
    requires_grad={'default': True},
    available_adapters=['default'],
)
```

In the model state output, you should look out for entries that say `"irregular"`. This means PEFT detected an inconsistent state in the model. For instance, if `merged_adapters="irregular"`, it means that for at least one adapter, it was merged on some target modules but not on others. The inference results will most likely be incorrect as a result.

The best way to resolve this issue is to reload the whole model and adapter checkpoint(s). Ensure that you don't perform any incorrect operations on the model, e.g. manually merging adapters on some modules but not others.

Convert the layer status into a pandas `DataFrame` for an easier visual inspection.

```python
from dataclasses import asdict
import pandas as pd

df = pd.DataFrame(asdict(layer) for layer in model.get_layer_status())
```

It is possible to get this information for non-PEFT models if they are using PEFT layers under the hood, but some information like the `base_model_type` or the `peft_types` cannot be determined in that case. As an example, you can call this on a [diffusers](https://huggingface.co/docs/diffusers/index) model like so:

```python
>>> import torch
>>> from diffusers import StableDiffusionPipeline
>>> from peft import get_model_status, get_layer_status

>>> path = "runwayml/stable-diffusion-v1-5"
>>> lora_id = "takuma104/lora-test-text-encoder-lora-target"
>>> pipe = StableDiffusionPipeline.from_pretrained(path, dtype=torch.float16)
>>> pipe.load_lora_weights(lora_id, adapter_name="adapter-1")
>>> pipe.load_lora_weights(lora_id, adapter_name="adapter-2")
>>> pipe.set_lora_device(["adapter-2"], "cuda")
>>> get_layer_status(pipe.text_encoder)
[TunerLayerStatus(name='text_model.encoder.layers.0.self_attn.k_proj',
                  module_type='lora.Linear',
                  enabled=True,
                  active_adapters=['adapter-2'],
                  merged_adapters=[],
                  requires_grad={'adapter-1': False, 'adapter-2': True},
                  available_adapters=['adapter-1', 'adapter-2'],
                  devices={'adapter-1': ['cpu'], 'adapter-2': ['cuda']}),
 TunerLayerStatus(name='text_model.encoder.layers.0.self_attn.v_proj',
                  module_type='lora.Linear',
                  enabled=True,
                  active_adapters=['adapter-2'],
                  merged_adapters=[],
                  requires_grad={'adapter-1': False, 'adapter-2': True},
                  devices={'adapter-1': ['cpu'], 'adapter-2': ['cuda']}),
...]

>>> get_model_status(pipe.unet)
TunerModelStatus(
    base_model_type='other',
    adapter_model_type='None',
    peft_types={},
    trainable_params=797184,
    total_params=861115332,
    num_adapter_layers=128,
    enabled=True,
    active_adapters=['adapter-2'],
    merged_adapters=[],
    requires_grad={'adapter-1': False, 'adapter-2': True},
    available_adapters=['adapter-1', 'adapter-2'],
    devices={'adapter-1': ['cpu'], 'adapter-2': ['cuda']},
)
```

## Speed

### Loading adapter weights is slow

Loading adapters like LoRA weights should generally be fast compared to loading the base model. However, there can be use cases where the adapter weights are quite large or where users need to load a large number of adapters -- the loading time can add up in this case. The reason for this is that the adapter weights are first initialized and then overridden by the loaded weights, which is wasteful. To speed up the loading time, you can pass the `low_cpu_mem_usage=True` argument to [`~PeftModel.from_pretrained`] and [`~PeftModel.load_adapter`].

> [!TIP]
> If this option works well across different use cases, it may become the default for adapter loading in the future.


## Reproducibility

### Models using batch norm

When loading a trained PEFT model where the base model uses batch norm (e.g. `torch.nn.BatchNorm1d` or `torch.nn.BatchNorm2d`), you may find that you cannot reproduce the exact same outputs. This is because the batch norm layers keep track of running stats during training, but these stats are not part of the PEFT checkpoint. Therefore, when you load the PEFT model, the running stats of the base model will be used (i.e. from before training with PEFT).

Depending on your use case, this may not be a big deal. If, however, you need your outputs to be 100% reproducible, you can achieve this by adding the batch norm layers to `modules_to_save`. Below is an example of this using resnet and LoRA. Notice that we set `modules_to_save=["classifier", "normalization"]`. We need the `"classifier"` argument because our task is image classification, and we add the `"normalization"` argument to ensure that the batch norm layers are saved in the PEFT checkpoint.

```python
from transformers import AutoModelForImageClassification
from peft import LoraConfig, get_peft_model

model_id = "microsoft/resnet-18"
base_model = AutoModelForImageClassification.from_pretrained(self.model_id)
config = LoraConfig(
    target_modules=["convolution"],
    modules_to_save=["classifier", "normalization"],
),
```

Depending on the type of model you use, the batch norm layers could have different names than `"normalization"`, so please ensure that the name matches your model architecture.

## Version mismatch

### Error while loading the config because of an unexpected keyword argument

When you encounter an error like the one shown below, it means the adapter you're trying to load was trained with a more recent version of PEFT than the version you have installed on your system.

```
TypeError: LoraConfig.__init__() got an unexpected keyword argument <argument-name>
```

The best way to resolve this issue is to install the latest PEFT version:

```sh
python -m pip install -U PEFT
```

If the adapter was trained from a source install of PEFT (an unreleased version of PEFT), then you also need to install PEFT from source.

```sh
python -m pip install -U git+https://github.com/huggingface/peft.git
```

If it is not possible for you to upgrade PEFT, there is a workaround you can try.

Assume the error message says that the unknown keyword argument is named `foobar`. Search inside the `adapter_config.json` of this PEFT adapter for the `foobar` entry and delete it from the file. Then save the file and try loading the model again.

This solution works most of the time. As long as it is the default value for `foobar`, it can be ignored. However, when it is set to some other value, you will get incorrect results. Upgrading PEFT is the recommended solution.

## Adapter handling

### Using multiple adapters at the same time

PEFT allows you to create more than one adapter on the same model. This can be useful in many situations. For example, for inference, you may want to serve two fine-tuned models from the same base model instead of loading the base model once for each fine-tuned model, which would cost more memory. However, multiple adapters can be activated at the same time. This way, the model may leverage the learnings from all those adapters at the same time. As an example, if you have a diffusion model, you may want to use one LoRA adapter to change the style and a different one to change the subject.

Activating multiple adapters at the same time is generally possible on all PEFT methods (LoRA, LoHa, IA³, etc.) except for prompt learning methods (p-tuning, prefix tuning, etc.). The following example illustrates how to achieve this:

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel

model_id = ...
base_model = AutoModelForCausalLM.from_pretrained(model_id)
model = PeftModel.from_pretrained(base_model, lora_path_0)  # default adapter_name is 'default'
model.load_adapter(lora_path_1, adapter_name="other")
# the 'other' adapter was loaded but it's not active yet, so to activate both adapters:
model.base_model.set_adapter(["default", "other"])
```

> [!TIP]
> In the example above, you can see that we need to call `model.base_model.set_adapter(["default", "other"])`. Why can we not call `model.set_adapter(["default", "other"])`? This is unfortunately not possible because, as explained earlier, some PEFT methods don't support activating more than one adapter at a time.

It is also possible to train two adapters at the same time, but you should be careful to ensure that the weights of both adapters are known to the optimizer. Otherwise, only one adapter will receive updates.

```python
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

model_id = ...
base_model = AutoModelForCausalLM.from_pretrained(model_id)
lora_config_0 = LoraConfig(...)
lora_config_1 = LoraConfig(...)
model = get_peft_model(base_model, lora_config_0)
model.add_adapter(adapter_name="other", peft_config=lora_config_1)
```

If we would now call:

```python
from transformers import Trainer

trainer = Trainer(model=model,  ...)
trainer.train()
```

or

```python
optimizer = torch.optim.AdamW([param for param in model.parameters() if param.requires_grad], ...)
```

then the second LoRA adapter (`"other"`) would not be trained. This is because it is inactive at this moment, which means the `requires_grad` attribute on its parameters is set to `False` and the optimizer will ignore it. Therefore, make sure to activate all adapters that should be trained _before_ initializing the optimizer:

```python
# activate all adapters
model.base_model.set_adapter(["default", "other"])
trainer = Trainer(model=model,  ...)
trainer.train()
```

> [!TIP]
> This section deals with using multiple adapters _of the same type_ on the same model, for example, using multiple LoRA adapters at the same time. It does not apply to using _different types_ of adapters on the same model, for example one LoRA adapter and one LoHa adapter. For this, please check [`PeftMixedModel`](https://huggingface.co/docs/peft/developer_guides/mixed_models).

### Merging only some of the active adapters

When adapter weights are merged into the base weights, the affected layers no longer apply any adapter during the forward pass, they only use the merged base weights. Therefore, if several adapters are active but only some of them are merged, the adapters that are still active but not merged are silently not applied:

```python
model = get_peft_model(base_model, lora_config_0, adapter_name="default")
model.add_adapter("other", lora_config_1)
model.base_model.set_adapter(["default", "other"])
output_both = model(**inputs)

model.merge_adapter(adapter_names=["default"])
output_merged = model(**inputs)  # this is *not* the same as output_both
```

Here, `output_merged` is the output of the `"default"` adapter alone, even though `"other"` is still listed as active:

```python
>>> model.get_layer_status()[0].active_adapters
['default', 'other']
>>> model.get_layer_status()[0].merged_adapters
['default']
```

The same applies when an adapter that is *not* active is merged: from then on, the model returns the output of the merged adapter and the active one is ignored. No error or warning is raised in either case. The adapter weights themselves are unaffected, so calling [`~LoraModel.unmerge_adapter`] restores the combined output.

To avoid this, either merge all active adapters, i.e. call `model.merge_adapter()` without `adapter_names`, or unmerge before changing which adapters are active.

This behavior is consistent across PEFT methods that support merging (LoRA, LoHa, LoKr, IA³, OFT, etc.), since they all share the same logic in the forward pass.

> [!WARNING]
> This behavior is confusing and is planned to change in the PEFT v1.0 release.

### Having PEFT model instances with different active adapters

Let's imagine some Python package provides a function that looks like this:

```python
def compare_model_outputs(model1, model2, inputs):
    torch.manual_seed(0)
    output1 = model1.generate(**inputs, max_new_tokens=5)
    torch.manual_seed(0)
    output2 = model2.generate(**inputs, max_new_tokens=5)
    if (output1 != output2).any():
        print("The models produce different outputs!")
    else:
        print("The outputs are identical")
```

Normally, this function expects you to pass two different models. But what if you want to pass the same PEFT model, first with one adapter being active, second with another adapter being active (or even no adapter being active), how would you achieve that? Generally, when we want to run tests with different adapters, we activate or deactivate the adapters by calling [`PeftModel.set_adapter`] or [`PeftModel.disable_adapter`]. But if the external function does not explicitly support that, as in this example, this is not an option. We could load the PEFT model twice, once with the first and once with the second adapter enabled, but that requires twice as much memory.

To achieve this goal without loading the model twice, PEFT provides a function that allows copying the base model while sharing the parameters and buffers, [`detached_copy`]. This way, you can create a copy of the base model with almost no extra memory. Use the original base model to load one adapter and the copied base model to load the other:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, detached_copy

model_id = "facebook/opt-125m"
tokenizer = AutoTokenizer.from_pretrained(model_id)
base_model = AutoModelForCausalLM.from_pretrained(model_id)

peft_model_1 = PeftModel.from_pretrained(detached_copy(base_model), path_to_adapter1)
peft_model_2 = PeftModel.from_pretrained(detached_copy(base_model), path_to_adapter2)

# parameters are shared:
assert (
    base_model.model.decoder.layers[0].self_attn.q_proj.weight.data_ptr() == 
    peft_model_2.base_model.model.model.decoder.layers[0].self_attn.q_proj.weight.data_ptr()
)
assert (
    peft_model_1.base_model.model.model.decoder.layers[0].self_attn.q_proj.weight.data_ptr() == 
    peft_model_2.base_model.model.model.decoder.layers[0].self_attn.q_proj.weight.data_ptr()
)

inputs = tokenizer("The capital of Australia is:", return_tensors="pt")
compare_model_outputs(peft_model_1, peft_model_2, inputs)
```

You can also make use of this function to prevent the base model from being mutated by PEFT. Normally, when you call [`get_peft_model`] or [`PeftModel.from_pretrained`], PEFT will mutate the base model in-place. If you pass `detached_copy(base_model)` to these functions, you can afterwards use your `base_model` without having to worry about mutations introduced by PEFT:

```python
import torch
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, detached_copy

model_id = "facebook/opt-125m"
base_model = AutoModelForCausalLM.from_pretrained(model_id)
inputs = torch.arange(10).view(1, -1)

with torch.inference_mode():
    output_before = base_model(inputs).logits

config = LoraConfig(init_lora_weights=False)  # <= init LoRA so that it's not a no-op
model = get_peft_model(detached_copy(base_model), config)

with torch.inference_mode():
    output_after = base_model(inputs).logits

# without detached_copy, this check would fail
assert torch.allclose(output_before, output_after)
```

In the example above, if we had used `model = get_peft_model(base_model, config)` without `detached_copy`, the assertion would have failed because the base model outputs would include the contribution of the LoRA adapter.

#### Caveats

Be aware that since the parameters are shared between the copies, mutating them will affect all copies of the model. This includes, but is not limited to, moving the device of the parameter, changing `requires_grad`, and merging PEFT weights into the base weights. Moreover, the [`detached_copy`] function requires the model to support `copy.deepcopy`. For instance, In the example above, it means that the weights of `base_model` are frozen after the [`get_peft_model`] call. Therefore, depending on what you intend to do with the different instances, you might run into issues.

Furthermore, by default, [`detached_copy`] also results in shared buffers. If you don't want that, pass `share_buffers=False`.
