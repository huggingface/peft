# PaCA: Partial Connection Adaptation and RAPA

## Introduction

[PaCA](https://huggingface.co/papers/2503.01905) (ICLR 2025) fine-tunes `r` randomly selected input columns ("partial
connections") of each targeted pretrained weight. The only trainable parameters are the updates of these columns;
unlike LoRA, PaCA adds no extra low-rank matrices. Each adapted layer still runs a single matmul in forward and
backward, and only the `r` input channels that belong to the trainable columns are kept for the backward pass. This
makes training steps faster and reduces activation memory compared to methods such as LoRA, which run an extra low-rank
branch next to every layer and keep the full input activation.

## Quick start

```python
import torch
from peft import PacaConfig, get_peft_model
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer
from datasets import load_dataset

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-3B", dtype=torch.bfloat16, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B")
dataset = load_dataset("timdettmers/openassistant-guanaco", split="train")
paca_config = PacaConfig(r=16, paca_alpha=16, target_modules="all-linear", random_seed=0)
peft_model = get_peft_model(model, paca_config)
peft_model.print_trainable_parameters()

training_args = SFTConfig(dataset_text_field="text", max_length=512)
trainer = SFTTrainer(model=peft_model, train_dataset=dataset, processing_class=tokenizer, args=training_args)
trainer.train()
peft_model.save_pretrained("paca-llama-3.2-3b")
```

To run the example script:

```bash
python examples/paca_finetuning/paca_finetuning.py --base_model meta-llama/Llama-3.2-3B --rank 16 --paca_alpha 16
```

`paca_alpha / rank` scales the update of the selected columns and thus acts as a multiplier of the effective learning
rate.

### RAPA

[RAPA](https://aclanthology.org/2026.emnlp-main.2360/) (EMNLP 2026) is available as a variant of PaCA. Instead of `r`
full columns, it fine-tunes a balanced submatrix of selected rows and columns of each targeted weight, and aligns the
selected indices across layers and residual connections so that the trainable weights form consistent pathways through
the network. Enable it with `use_rapa=True`.

With RAPA, `r` is the number of selected indices along the hidden size. A RAPA adapter trains fewer parameters than a
PaCA adapter of the same rank, so it is usually trained with a larger rank. `get_rapa_rank_matching_paca` in the example
script returns the RAPA rank with about the same number of trainable parameters as a PaCA config, e.g. the one above:

```python
from paca_finetuning import get_rapa_rank_matching_paca

rapa_rank = get_rapa_rank_matching_paca(model, PacaConfig(r=16, target_modules="all-linear"))  # 192 for Llama-3.2-3B
# keep paca_alpha / r of the PaCA config
paca_config = PacaConfig(r=rapa_rank, paca_alpha=rapa_rank, target_modules="all-linear", use_rapa=True, random_seed=0)
```

The example script does this by default when `--use_rapa` is passed: `--rank` and `--paca_alpha` are the PaCA settings,
and the script uses the RAPA rank with about the same number of trainable parameters, keeping `paca_alpha / rank`.

```bash
python examples/paca_finetuning/paca_finetuning.py --base_model meta-llama/Llama-3.2-3B --rank 16 --paca_alpha 16 --use_rapa
```

To set the RAPA rank directly, pass `--no-match_paca_rank`. The saved adapter config contains the RAPA rank (192 here),
so loading the adapter needs no option. To train with the same rank again, pass the same PaCA settings, or the RAPA rank
with `--no-match_paca_rank`.

## Use the model

You can load and use the model as any other 🤗 PEFT model:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-3B")
paca_model = PeftModel.from_pretrained(model, "paca-llama-3.2-3b")
```

The selected column indices are stored in the adapter checkpoint. The adapter can be merged exactly into the base
weights with `merge_and_unload()`. Since the update is non-zero in `r` columns only, it can also be converted without
loss into a LoRA adapter of rank `r`:

```python
from peft import convert_to_lora

# use the `r` of the PaCA adapter as rank: the update has at most this rank, so the conversion is exact
lora_config, lora_state_dict = convert_to_lora(paca_model, rank=16)
```

## Citation

```
@inproceedings{woo2025paca,
  title={PaCA: Partial Connection Adaptation for Efficient Fine-Tuning},
  author={Woo, Sunghyeon and Namkung, Sol and Lee, Sunwoo and Jeong, Inho and Kim, Beomseok and Jeon, Dongsuk},
  booktitle={The Thirteenth International Conference on Learning Representations},
  year={2025}
}
```

```
@inproceedings{namkung2026rapa,
  title={RAPA: Recursively Aligned Pathway Adaptation of Large Language Models},
  author={Namkung, Sol and Woo, Sunghyeon and Jeong, Inho and Jeon, Dongsuk},
  booktitle={Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  pages={53591--53618},
  year={2026}
}
```
