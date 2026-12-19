<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->

# PaCA: Partial Connection Adaptation and RAPA

[PaCA](https://huggingface.co/papers/2503.01905) (ICLR 2025) is a PEFT method that targets training speed and activation
memory. It fine-tunes `r` randomly selected input columns ("partial connections") of each targeted pretrained weight.
The only trainable parameters are the updates of these columns; unlike LoRA, PaCA adds no extra low-rank matrices.

Methods such as LoRA run a small low-rank branch next to every pretrained layer. The branch needs few FLOPs, but
it is executed sequentially with the pretrained layer and it keeps its own copy of the input activation for the backward
pass. PaCA avoids both:

- **One GEMM per layer.** The adapted columns are written into the pretrained weight right before its matmul and restored
  right after it, so forward and backward each run a single matmul, exactly like the frozen base layer.
- **Partial activations.** The gradient of the adapted columns only depends on the matching `r` input channels, so only
  those are saved for the backward pass instead of the full input.

In terms of the resulting weights, a PaCA adapter is equivalent to a LoRA adapter of rank `r` whose `A` matrix is a fixed
column selector: `W' = W + delta @ S`, where `S` selects the `r` columns. It can therefore be converted to a LoRA adapter
of rank `r` without loss via [`~tuners.lora.conversion.convert_to_lora`], e.g. to serve it with a LoRA inference stack.

When to use PaCA:

- You want LoRA-level accuracy but faster fine-tuning steps and lower activation memory, e.g. to fit longer sequences or
  larger batches on the same GPU.
- You want an adapter that merges exactly into the base weights (the update is a plain column update).

Current constraints:

- Only `nn.Linear` layers (including quantized linear layers) are supported.
- PaCA runs the matmul itself instead of calling the base layer's `forward`, so forward hooks registered on the base layer
  are not called (a warning is emitted). Register hooks on the PaCA layer instead.
- Mixed adapter batches (`adapter_names` argument) are not supported.
- Training with sharded weights (FSDP, DeepSpeed ZeRO-3) has not been tested yet.
- `torch.compile` is supported: under compilation the column swap, matmul and restore run as opaque custom ops (`torch.ops.peft.paca_linear_forward`/`_backward`), so the compiler does not copy the base weights. This requires `torch.library.custom_op` (PyTorch >= 2.4); otherwise the eager implementation is traced.
- `paca_alpha / r` scales the column update and therefore acts as a multiplier of the effective learning rate.
- For inference, merge the adapter (`merge_and_unload()`); the unmerged forward still swaps the columns in and out on every call.

## Usage

```python
from transformers import AutoModelForCausalLM
from peft import PacaConfig, get_peft_model

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-3B")
config = PacaConfig(r=16, paca_alpha=16, target_modules="all-linear", random_seed=0)
model = get_peft_model(model, config)
model.print_trainable_parameters()
```

By default, every targeted layer fine-tunes `r` randomly selected columns; in the paper, this performed on par with
selecting the columns by weight norm or by accumulated gradients. To choose the columns yourself, for example to try
another selection strategy or to use a different number of columns per layer, pass `paca_indices_pattern`. Its keys are
layer names or regular expressions, as in LoRA's `rank_pattern`:

```python
config = PacaConfig(
    r=16,
    paca_alpha=16,
    target_modules=["q_proj", "v_proj"],
    paca_indices_pattern={"layers.0.self_attn.q_proj": [0, 2, 4, 6], "layers.1.self_attn.v_proj": list(range(32))},
)
```

Layers that match a key fine-tune the given columns, all other targeted layers select `r` random columns. The scaling
is `paca_alpha / r` with the `r` of the config in every layer, so `paca_alpha` means the same for all layers.

The abstract from the paper is:

> Prior parameter-efficient fine-tuning (PEFT) algorithms reduce memory usage and computational costs of fine-tuning
> large neural network models by training only a few additional adapter parameters, rather than the entire model.
> However, the reduction in computational costs due to PEFT does not necessarily translate to a reduction in training
> time; although the computational costs of the adapter layers are much smaller than the pretrained layers, it is well
> known that those two types of layers are processed sequentially on GPUs, resulting in significant latency overhead.
> LoRA and its variants avoid this latency overhead by merging the low-rank adapter matrices with the pretrained weights
> during inference. However, those layers cannot be merged during training since the pretrained weights must remain
> frozen while the low-rank adapter matrices are updated continuously over the course of training. Furthermore, LoRA
> and its variants do not reduce activation memory, as the first low-rank adapter matrix still requires the input
> activations to the pretrained weights to compute weight gradients. To mitigate this issue, we propose Partial
> Connection Adaptation (PaCA), which fine-tunes randomly selected partial connections within the pretrained weights
> instead of introducing adapter layers in the model. PaCA not only enhances training speed by eliminating the time
> overhead due to the sequential processing of the adapter and pretrained layers but also reduces activation memory
> since only partial activations, rather than full activations, need to be stored for gradient computation. Compared to
> LoRA, PaCA reduces training time by 22% and total memory usage by 16%, while maintaining comparable accuracy across
> various fine-tuning scenarios, such as fine-tuning on the MMLU dataset and instruction tuning on the Oasst1 dataset.
> PaCA can also be combined with quantization, enabling the fine-tuning of large models such as LLaMA3.1-70B. In
> addition, PaCA enables training with 23% longer sequence and improves throughput by 16% on both NVIDIA A100 GPU and
> INTEL Gaudi2 HPU compared to LoRA.

## RAPA: Recursively Aligned Pathway Adaptation

[RAPA](https://aclanthology.org/2026.emnlp-main.2360/) (EMNLP 2026) is a variant of PaCA that is enabled with
`use_rapa=True`. It keeps the efficiency of PaCA, i.e. one GEMM per layer and only the selected input channels saved for
the backward pass, but changes which weights are fine-tuned:

- **Balanced submatrices.** Instead of `r` full columns, RAPA fine-tunes a submatrix of selected rows and columns of each
  targeted weight: `r` indices along its shorter dimension and `int(r * long / short)` along the longer one. For a Llama
  model with hidden size `h` and intermediate size `i`, the attention projections thus train `r x r` submatrices, the
  MLP gate and up projections `int(r * i / h) x r` and the down projection `r x int(r * i / h)`. Layers between the
  hidden size and a smaller dimension, like the key and value projections with grouped query attention, select `r`
  indices along both dimensions, so that all layers select `r` indices of the hidden size. The hidden size is read from
  the model config; without it, all layers use the ratio of their dimensions.
- **Recursive alignment.** Selecting random indices independently in every layer fragments the trainable weights: the
  selected outputs of one layer mostly don't feed into the selected inputs of the next one. RAPA selects the indices of a
  dimension of size `n` as the first ones of the same random permutation of `range(n)` in all layers. This aligns the
  output indices of a layer with the input indices of the next one (e.g. the MLP up and down projections), the input and
  output indices of a residual block, and the indices of the hidden (residual) dimension across all blocks. The
  trainable weights therefore form consistent pathways through the network, which the paper found to improve gradient
  flow, convergence and accuracy compared to random selection.

```python
# about the same number of trainable parameters as the PaCA config above (r=16) for Llama-3.2-3B
config = PacaConfig(r=192, paca_alpha=192, target_modules="all-linear", use_rapa=True, random_seed=0)
model = get_peft_model(model, config)
```

Compared to PaCA with the same `r`, RAPA trains fewer parameters per layer (`r x r` instead of `out_features x r` for a
square weight), so it is typically used with a larger `r`. For example, `r=384` gives about the same number of trainable
parameters as LoRA with `r=43` or PaCA with `r=80` on Qwen3-4B. The
[PaCA example](https://github.com/huggingface/peft/tree/main/examples/paca_finetuning) has a function that returns the
RAPA rank with about the same number of trainable parameters as a given PaCA config. Without a `random_seed`, a seed is
drawn from the global torch random number generator and used for all layers. As for PaCA, the selected indices are
stored in the adapter checkpoint, the adapter can be merged exactly and converted to LoRA (with the smaller side of the
submatrix as rank, which is `r` for the usual transformer layers). `paca_indices_pattern` cannot be combined with RAPA.

The abstract from the RAPA paper is:

> Parameter-Efficient Fine-Tuning (PEFT) adapts large language models (LLMs) by training only a small fraction of
> parameters. Adapter-based approaches reduce the number of trainable parameters, but introduce practical overhead from
> the additional adapter path (e.g., extra kernel launches and activation storage). Adapter-free approaches avoid this
> structural overhead by directly updating pretrained weights; however, random index selection can fragment the
> trainable subspace, while calibrated weight selection incurs extra cost, limiting accuracy or efficiency. We propose
> Recursively Aligned Pathway Adaptation (RAPA), an adapter-free PEFT method that forms index-consistent pathways
> through depth. RAPA follows two principles: (i) selecting balanced submatrices that maximize the number of weights
> alignable across layers, and (ii) recursively aligning these indices across layers and residual connections. In
> experiments, RAPA matches or surpasses strong PEFT baselines across most benchmarks while preserving adapter-free
> efficiency with minimal memory and compute overhead.

## Benchmark overview

<iframe
	src="https://peft-internal-testing-peft-method-comparison-embed.hf.space/?highlight[type]=PACA"
	frameborder="0"
	width="850"
	height="1000"
></iframe>

# API

## PacaConfig

[[autodoc]] tuners.paca.config.PacaConfig

## PacaModel

[[autodoc]] tuners.paca.model.PacaModel
