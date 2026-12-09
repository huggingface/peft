<!--Copyright 2025 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->

# GraLoRA

[**Granular Low-Rank Adaptation (GraLoRA)**](https://huggingface.co/papers/2505.20355) is a PEFT method designed to enhance the **expressivity** of low-rank adaptation while improving **robustness to outlier** activations, based on insights from well-known issues in quantization.

![GraLoRA Overview](https://github.com/SqueezeBits/GraLoRA/raw/main/figure/gralora_overview.png)

Unlike standard LoRA, which applies a single low-rank adapter across the entire feature space, GraLoRA introduces a structured and fine-grained adaptation scheme. It divides the adaptation space into a grid of $k^2$ smaller, independent adapter pairs, each responsible for a localized subset of the input and output dimensions. As a result, each adapter operates on a subspace that is $k$ times smaller in both dimensions than the original LoRA adapter.

This granular decomposition enables spatially localized and context-aware updates, effectively increasing representational capacity without additional parameters or computational cost. By isolating the influence of extreme activations within smaller subspaces, GraLoRA mitigates gradient distortion and preserves inter-channel balance during adaptation.

---

The abstract from the paper is:

*Low-Rank Adaptation (LoRA) is a popular method for parameter-efficient fine-tuning (PEFT) of generative models, valued for its simplicity and effectiveness. Despite recent enhancements, LoRA still suffers from a fundamental limitation: overfitting when the bottleneck is widened. It performs best at ranks 32–64, yet its accuracy stagnates or declines at higher ranks, still falling short of full fine-tuning (FFT) performance. We identify the root cause as LoRA’s structural bottleneck, which introduces gradient entanglement to the unrelated input channels and distorts gradient propagation. To address this, we introduce a novel structure, Granular Low-Rank Adaptation (GraLoRA) that partitions weight matrices into sub-blocks, each with its own low-rank adapter. With negligible computational or storage cost, GraLoRA overcomes LoRA’s limitations, effectively increases the representational capacity, and more closely approximates FFT behavior. Experiments on code generation, commonsense reasoning, mathematical reasoning, general language understanding, and image generation benchmarks show that GraLoRA consistently outperforms LoRA and other baselines, achieving up to +8.5% absolute gain in Pass@1 on HumanEval+. These improvements hold across model sizes and rank settings, making GraLoRA a scalable and robust solution for PEFT.*

## When to use GraLoRA

GraLoRA can be used in place of [LoRA](./lora). For the same rank `r`, it has the same number of trainable parameters and the same number of FLOPs, but the weight update can have a rank of up to `gralora_k * r` instead of `r`. Cases where it may be worth trying:

- Training with a **higher rank**, such as 64 or 128. The paper reports that LoRA's accuracy stops improving or drops at these ranks on its benchmarks, and that the difference between GraLoRA and LoRA increases with the rank.
- Models with **outlier activations** in a few input channels. Because each block only sees a slice of the input, a large activation in one channel affects the gradients of the blocks that read that slice, instead of the whole adapter as in LoRA.
- Keeping a **LoRA-based workflow**. GraLoRA uses the same default target modules as LoRA, can be merged into the base weights with `merge_and_unload()`, and can be converted into a LoRA adapter with [`save_as_lora`] or [`convert_to_lora`] (see [LoRA conversion](./lora_conversion)).

For small ranks and quantized base models, see the sections below.

## Choosing `r`, `gralora_k` and `hybrid_r`

- **`gralora_k`** sets the number of blocks along each dimension, so each adapted layer has `gralora_k**2` blocks with a rank of `r / gralora_k` each. A larger `gralora_k` increases the total rank but reduces the rank of each block. In its experiments, the paper keeps `r / gralora_k**2` at about 8 or more, which leads to `gralora_k=2` (the default) for ranks 16 and 32, and `gralora_k=4` for ranks 64 and 128.
- **`hybrid_r`** adds a LoRA adapter of rank `hybrid_r` next to the GraLoRA blocks, which the paper calls Hybrid GraLoRA. The parameter count then matches a LoRA adapter of rank `r + hybrid_r`. The paper reports that giving up to half of the total rank to the LoRA part works better for total ranks of 16 or less, and that `hybrid_r=0` works better at higher ranks.
- **`alpha`** plays the role of LoRA's `lora_alpha`: the adapter output is scaled by `alpha / (r + hybrid_r)`. The defaults (`r=32`, `alpha=64`) correspond to `alpha = 2 * rank`, the setting used in the paper.
- `r` must be divisible by `gralora_k`, and so must the input and output dimensions of every targeted layer.
- The paper uses learning rates between 2e-4 and 4e-4, the same range as for LoRA in its experiments.

## Usage

Replace your [`LoraConfig`] with a [`GraloraConfig`]:

```python
from transformers import AutoModelForCausalLM
from peft import GraloraConfig, get_peft_model

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")

config = GraloraConfig(
    r=32,
    alpha=64,
    gralora_k=2,
    target_modules="all-linear",
)
model = get_peft_model(model, config)
model.print_trainable_parameters()
```

A Hybrid GraLoRA configuration for a total rank of 16:

```python
config = GraloraConfig(
    r=8,  # rank of the GraLoRA blocks, must be divisible by gralora_k
    hybrid_r=8,  # rank of the additional LoRA component
    alpha=32,  # 2 * (r + hybrid_r)
    gralora_k=2,
    target_modules="all-linear",
)
```

After training, you can save, load and merge the adapter like any other PEFT adapter. For a complete training script, see the [GraLoRA example](https://github.com/huggingface/peft/tree/main/examples/gralora_finetuning).

## Limitations

- GraLoRA supports `torch.nn.Linear` and `transformers.pytorch_utils.Conv1D` layers only. Embedding and convolutional layers are not supported.
- Quantized base layers, such as bitsandbytes 4-bit or 8-bit layers, are not supported. For QLoRA-style training, use [LoRA](./lora).
- The intermediate activations are `gralora_k` times larger than with LoRA, so training uses slightly more memory. For LLaMA3.1-8B, the paper reports 10.1 GB (`gralora_k=2`) and 10.2 GB (`gralora_k=4`) compared to 10.0 GB for LoRA, with no difference when gradient checkpointing is used. Its reported training times are 6–20% longer than LoRA's.

## Benchmark overview

<iframe
	src="https://peft-internal-testing-peft-method-comparison-embed.hf.space/?highlight[type]=GRALORA"
	frameborder="0"
	width="850"
	height="1000"
></iframe>

# API

## GraloraConfig

[[autodoc]] tuners.gralora.config.GraloraConfig

## GraloraModel

[[autodoc]] tuners.gralora.model.GraloraModel
