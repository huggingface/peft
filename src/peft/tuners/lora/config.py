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

from __future__ import annotations

import dataclasses
import importlib
import warnings
from dataclasses import dataclass, field
from typing import Literal, Optional, Union

from torch import nn

from peft.config import PeftConfig
from peft.utils import PeftType


def _get_lora_subconfig(value, config_cls):
    """Convert a nested sub-config that was loaded as a plain dict back into its dataclass type.

    `save_pretrained` serializes nested sub-configs recursively (via `asdict`), so after loading from
    `adapter_config.json` they arrive as plain dicts. Fields declared with `init=False` are serialized but not accepted
    by `__init__`, so they are filtered out here. The value for a sub-config should always be `None` or an instance of
    the class (or a dict when loading), otherwise a `TypeError` is raised.
    """
    if value is None:
        return None
    if isinstance(value, config_cls):
        return value
    if isinstance(value, dict):
        init_keys = {f.name for f in dataclasses.fields(config_cls) if f.init}
        return config_cls(**{k: v for k, v in value.items() if k in init_keys})
    raise TypeError(f"`{config_cls.__name__}` must be a `{config_cls.__name__}`, a dict, or None.")


@dataclass
class LoraRuntimeConfig:
    """
    This is the sub-configuration class to store the runtime configurations for the model.

    Args:
        ephemeral_gpu_offload (`bool`):
            Whether to use ephemeral GPU offloading for models partially kept in CPU memory.
    """

    ephemeral_gpu_offload: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether to use ephemeral GPU offloading for models partially kept in CPU memory. Ephemeral GPU offloading result in "
                "the data involved in intense operations being momentarily copied over to the GPU, and the results copied "
                "back to CPU. There is a momentary VRAM overhead, but operations are generally orders of magnitude faster "
                "compared to performing them on the CPU. This is useful when parts of the model and/or components (such "
                "as adapters) are kept in CPU memory until they are needed. Rather than perform expensive operations on "
                "small data, the data is transferred to the GPU on-demand, the operation(s) performed, and the results "
                "moved back to CPU memory. Currently only affects DoRA initialization."
            )
        },
    )


@dataclass
class VeloraConfig:
    """
    This is the sub-configuration class to store the configuration for VeLoRA. Original paper can be found
    [here](https://arxiv.org/abs/2405.17991).

    Args:
        num_groups (`int`):
            Number of feature groups used by VeLoRA to split the input activation depth before compression. Increase
            this parameter to reduce the reconstruction error of input activations at the cost of increased memory
            consumption.
        scale (`float`):
            Scale applied to the reconstructed activations in the VeLoRA backward pass.
        init_type (`str`):
            Projection initialization strategy for VeLoRA. Supported values are `'batch_average_once'`,
            `'batch_average'`, and `'random'`.
    """

    num_groups: int = field(
        default=64,
        metadata={
            "help": "Number of feature groups used by VeLoRA to split the input activation depth before compression."
        },
    )
    scale: float = field(
        default=1.0,
        metadata={"help": "Scale applied to the reconstructed activations in the VeLoRA backward pass."},
    )
    init_type: Literal["batch_average", "batch_average_once", "random"] = field(
        default="batch_average",
        metadata={
            "help": "Projection initialization strategy for VeLoRA. Supported values are "
            "`'batch_average_once'`, `'batch_average'`, and `'random'`."
            "batch_average uses the batch statistics during each forward pass for the projection."
            "batch_average_once only updates the projection weights once in the first pass to reduce training time at the cost of less exact gradient approximations."
        },
    )

    def __post_init__(self):
        if self.num_groups <= 0:
            raise ValueError(f"`num_groups` should be positive, got {self.num_groups}.")
        if self.scale <= 0:
            raise ValueError(f"`scale` should be positive, got {self.scale}.")
        if self.init_type not in {"batch_average_once", "batch_average", "random"}:
            raise ValueError(
                "Unsupported `init_type` "
                f"{self.init_type!r}. Supported values are 'batch_average_once', "
                "'batch_average', and 'random'."
            )


@dataclass
class LoftQConfig:
    """
    This is the sub-configuration class to store the configuration of a [`LoraModel`].

    Args:
        loftq_bits (`int`): Quantization bits for LoftQ.
        loftq_iter (`int`): Alternating iterations for LoftQ.
    """

    loftq_bits: int = field(default=4, metadata={"help": "Quantization bits for LoftQ"})
    loftq_iter: int = field(default=1, metadata={"help": "Alternating iterations for LoftQ"})


@dataclass
class ArrowConfig:
    """
    This is the sub-configuration class to store the configuration for Arrow and GenKnowSub algorithm. Arrow is a
    routing algorithm to combine the trained LoRA modules to solve new tasks, proposed in
    'https://huggingface.co/papers/2405.11157'. GenKnowSub is a refinement on the trained modules before being combined
    via Arrow, introduced in 'https://aclanthology.org/2025.acl-short.54/'
    """

    top_k: int = field(
        default=3,
        metadata={"help": "Number of top LoRA modules to combine in Arrow routing."},
    )

    router_temperature: float = field(
        default=1.0,
        metadata={"help": "Softmax temperature for computing Arrow expert coefficients."},
    )

    use_gks: bool = field(
        default=False,
        metadata={"help": "Enable GenKnowSub."},
    )

    task_adapter_names: Optional[list[str]] = field(
        default=None,
        init=False,
        metadata={"help": "list of task-specific LoRA adapter names. It will be set in create_arrow_model()."},
    )

    gks_adapter_names: Optional[list[str]] = field(
        default=None,
        init=False,
        metadata={
            "help": "list of general LoRA adapter names for GenKnowSub. It will be set in create_arrow_model()."
        },
    )

    rng_seed: Optional[int] = field(
        default=None,
        metadata={"help": "Optional RNG seed for reproducibility. If None, sampling is non-deterministic."},
    )

    def __post_init__(self):
        if self.top_k <= 0:
            raise ValueError("top_k cannot be negative.")
        if self.router_temperature <= 0:
            raise ValueError("router_temperature must be greater than 0.")


@dataclass
class BdLoraConfig:
    """
    Configuration for BD-LoRA (Block-Diagonal LoRA). BD-LoRA is a LoRA variant that can be used for efficient
    multi-LoRA serving in inference engines. The speedup results from reduced inter-GPU communication by setting
    certain LoRA modules to be block-diagonal.

    To determine which LoRA factors should be set as block-diagonal, follow these guidelines:
    - For attention, set
      - Q,K,V projections to be LoRA-B block-diagonal
      - Out projection to be LoRA-A block-diagonal
    - For MLPs, set
      - Up, Gate projection to be LoRA-B block-diagonal
      - Down projection to be LoRA-A block-diagonal

    For other modules and/or architectures, look into the code of your target inference engine. Modules that are
    row-sharded should have LoRA-A block-diagonal, modules that are column-sharded should have LoRA-B block-diagonal.

    Args:
        target_modules_bd_a:
            Modules where the LoRA-A is block-diagonal. Matches each pattern in the list against the module name via
            `pattern is in target_name`. Example: ['up_proj', 'q_proj', 'v_proj', 'k_proj']
        target_modules_bd_b:
            Modules where the LoRA-B is block-diagonal. Matches each pattern in the list against the module name via
            `pattern is in target_name`. Example: ['out_proj', 'down_proj']
        nblocks: Number of blocks in block-diagonal matrices
        match_strict:
            If set to true, requires each target_module to have either a block-diagonal LoRA-A or LoRA-B, and raises an
            error otherwise. You can set this to False to mix LoRA and BD-LoRA training, e.g. if some layers in your
            module do not benefit from BD-LoRA.
    """

    target_modules_bd_a: Optional[list[str]] = field(
        default=None,
        metadata={
            "help": "Modules where the LoRA-A is block-diagonal. Matches each pattern in the list against the "
            "module name via `pattern is in target_name`. "
            "Usually one should specify the q,k,v,up and gate projections here. "
            "Example: ['up_proj', 'q_proj', 'v_proj', 'k_proj']"
        },
    )
    target_modules_bd_b: Optional[list[str]] = field(
        default=None,
        metadata={
            "help": "Modules where the LoRA-B is block-diagonal. Matches each pattern in the list against the module "
            "name via `pattern is in target_name`. Usually, one should specify out and down projections here. "
            "Example: ['out_proj', 'down_proj']"
        },
    )
    nblocks: int = field(
        default=1,
        metadata={
            "help": "Number of blocks each block-diagonal matrix has. If using BD-LoRA to speed up inference, "
            "set it to be equal to the desired sharding degree during serving."
        },
    )
    match_strict: bool = field(
        default=True,
        metadata={
            "help": "If set to true, requires each target_module to have either a block-diagonal LoRA-A or LoRA-B, "
            "and raises an error otherwise. You can set this to False to mix LoRA and BD-LoRA training, "
            "e.g. if some layers in your module do not benefit from BD-LoRA."
        },
    )

    def __post_init__(self):
        overlap = set(self.target_modules_bd_a or []) & set(self.target_modules_bd_b or [])
        if overlap:
            raise ValueError(
                "Found overlapping modules in target_modules_bd lists:"
                f"{self.target_modules_bd_a} (A) and {self.target_modules_bd_b} (B)."
            )


@dataclass
class EvaConfig:
    """
    This is the sub-configuration class to store the configuration for a data-driven initialization via EVA. EVA was
    introduced in <a href='https://huggingface.co/papers/2410.07170'>Explained Variance Adaptation</a>.

    Args:
        rho (`float`):
            Rho value for EVA redistribution (>= 1.0). The maximum rank for a layer is lora_r * rho. Default is 2.0,
            meaning the maximum rank allowed for a layer is 2r. Increasing rho will allow for a higher degree of
            redistribution of ranks across layers. Some pre-trained models might be more sensitive to a rank
            redistribution. It can therefore be beneficial to try rho=1.0 (no redistribution) if the performance is
            lower than expected.
        tau (`float`):
            Cosine similarity threshold for early stopping. Compares the cosine similarity of right-singular vectors
            between two consecutive SVD steps. If the cosine similarity is above this threshold, the SVD iteration is
            stopped. Default is 0.99.
        use_label_mask (`bool`):
            Use label mask for EVA initialization. This means that positions where labels=label_mask_value are ignored
            for the SVD computation. Setting use_label_mask=True is preferred in most cases and can be especially
            beneficial for multi-turn conversations. The default value is True. Filtering out items based on the label
            mask can sometimes lead to a small batch size and as a result instabilities in the SVD computation. For
            cases where a large share of batch items would be filtered out, set use_label_mask=False.
        label_mask_value (`int`):
            If use_label_mask=True the value to look for to mask out ignored tokens. Default is -100.
        whiten (`bool`): Apply whitening to singular vectors. Default is False.
            Whitening has been shown to be beneficial for EVA in the vision domain.
        adjust_scaling_factors (`bool`):
            Adjust LoRA scaling factors after the rank redistribution. Setting this to True means the scaling factors
            are adjusted so that all LoRA gradients have the same scale regardless of their rank. Default is True.
    """

    rho: float = field(default=2.0, metadata={"help": "Rho value for EVA redistribution"})
    tau: float = field(default=0.99, metadata={"help": "Cosine similarity threshold for early stopping"})
    use_label_mask: bool = field(default=True, metadata={"help": "Use label mask for EVA initialization"})
    label_mask_value: int = field(
        default=-100, metadata={"help": "if use_label_mask=True the value to look for to mask out ignored tokens"}
    )
    whiten: bool = field(default=False, metadata={"help": "Apply whitening to singular vectors"})
    adjust_scaling_factors: bool = field(
        default=True,
        metadata={"help": "Adjust LoRA scaling factors after the rank redistribution"},
    )

    def __post_init__(self):
        if self.rho < 1.0:
            raise ValueError("`rho` must be >= 1.0")
        if self.tau < 0.0 or self.tau > 1.0:
            raise ValueError("`tau` must be between 0.0 and 1.0.")


@dataclass
class KasaConfig:
    """
    This is the sub-configuration class to store the configuration for KaSA (Knowledge-aware Singular-value Adaptation,
    [arXiv:2412.06071](https://huggingface.co/papers/2412.06071)).

    KaSA is a LoRA variant that (1) refines the frozen base weight by discarding its `r` smallest ("noisy"/long-tail)
    singular components via a one-time SVD truncation, and (2) parametrizes the trainable update in SVD form, inserting
    a learnable diagonal of singular values `lora_diag` (`ΔΣ`) between the LoRA `A` and `B` factors, i.e. `ΔW = scaling
    * B @ diag(ΔΣ) @ A`.

    Important notes on behavior:

    - The base-weight truncation is destructive: adding a KaSA adapter permanently changes the layer's base weight.
      Disabling or unloading the adapter does not restore the original weight, and `merge` followed by `unmerge`
      round-trips to the truncated weight, not the original one. This is inherent to the method; keep the original
      checkpoint if you need to recover the unmodified base model. For the same reason, KaSA adapters cannot be
      combined with non-KaSA adapters on the same model, and `convert_to_lora` is not supported.
    - The KaSA paper trains with two auxiliary regularizers (an L2 penalty on `lora_diag` and an orthogonal
      regularization on `A`/`B`). These cannot be injected into the training loop by PEFT, so they are exposed through
      `LoraModel._get_kasa_loss`, which the user should add to their task loss. Without them, the SVD interpretation of
      the update is only approximate.

    Args:
        beta (`float`):
            Coefficient `β` for the L2 (singular-value) regularization `||ΔΣ||_F^2 = sum(lora_diag ** 2)` (paper Eq.
            9-10). Only takes effect if the user adds `LoraModel._get_kasa_loss` to their loss. Defaults to `1e-4` (the
            value used in the reference GLUE configs).
        gamma (`float`):
            Coefficient `γ` for the orthogonal regularization `||B^T B - I||_F + ||A A^T - I||_F` (paper Eq. 11), which
            softly enforces the semi-orthogonality of `ΔU`/`ΔV` assumed by the SVD parametrization. Only takes effect
            if the user adds `LoraModel._get_kasa_loss` to their loss. Defaults to `1e-3` (the reference GLUE value).
    """

    beta: float = field(
        default=1e-4,
        metadata={
            "help": (
                "Coefficient `β` for the L2 (singular-value) regularization `sum(lora_diag ** 2)` (KaSA paper "
                "Eq. 9-10). Only takes effect if the user adds `LoraModel._get_kasa_loss` to their training loss. "
                "Defaults to 1e-4 (the reference GLUE value)."
            )
        },
    )
    gamma: float = field(
        default=1e-3,
        metadata={
            "help": (
                "Coefficient `γ` for the orthogonal regularization `||B^T B - I||_F + ||A A^T - I||_F` (KaSA paper "
                "Eq. 11), which softly enforces the semi-orthogonality of the adapter factors assumed by the SVD "
                "parametrization. Only takes effect if the user adds `LoraModel._get_kasa_loss` to their training "
                "loss. Defaults to 1e-3 (the reference GLUE value)."
            )
        },
    )

    def __post_init__(self):
        if self.beta < 0:
            raise ValueError(f"`beta` must be non-negative, got {self.beta}.")
        if self.gamma < 0:
            raise ValueError(f"`gamma` must be non-negative, got {self.gamma}.")


@dataclass
class CordaConfig:
    """
    This is the sub-configuration class to store the configuration of a [`LoraModel`].

    Args:
        cache_file (`Optional[str]`):
            File to store the SVD cache. The SVD cache is much smaller than the residual model (for example, residual
            model of Llama-3-8b is 15GB, while SVD cache is 1.4GB), but with SVD cache and original model weights,
            residual model weights can be built quickly. If you need to reuse residual model weights with limited
            storage, you can store the SVD cache instead.
        covariance_file (`Optional[str]`):
            File to store the covariance matrix. If you wish to train multiple models with different ranks, but they
            sample from the same dataset, you can store the covariance matrix and reuse it for different ranks. Note
            that covariance file is usually large (comparable to model size), so you will need sufficient storage.
        corda_method (`Literal["ipm", "kpm"]`):
            Method to build adapter. The KPM (Knowledge-Preserved Mode) not only achieves better performance than LoRA
            on fine-tuning tasks, but also mitigates the catastrophic forgetting of pre-trained world knowledge. When
            preserving pre-trained knowledge is not a concern, the IPM (Instruction-Previewed Mode) is favored because
            it can further accelerate convergence and enhance the fine-tuning performance. Defaults to `'ipm'`.
        verbose (`bool`):
            If true, prints the progress of CorDA initialization. Defaults to `False`.
        use_float16_for_covariance (`bool`):
            If true, uses float16 for the covariance matrix. This can reduce the memory usage of the covariance matrix
            by half, but may lead to numerical instability. Defaults to `False`.
        prune_temporary_fields (`bool`):
            If true, temporary fields generated in CorDA preprocessing will be pruned. Defaults to `True`.
    """

    cache_file: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "File to store the SVD cache. The SVD cache is much smaller than the residual model (for example, "
                "residual model of Llama-3-8b is 15GB, while SVD cache is 1.4GB), but with SVD cache and original model "
                "weights, residual model weights can be built quickly. If you need to reuse residual model weights with "
                "limited storage, you can store the SVD cache instead."
            )
        },
    )
    covariance_file: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "File to store the covariance matrix. If you wish to train multiple models with different ranks, but "
                "they sample from the same dataset, you can store the covariance matrix and reuse it for different ranks. "
                "Note that covariance file is usually large (comparable to model size), so you will need sufficient storage."
            )
        },
    )
    corda_method: Literal["ipm", "kpm"] = field(
        default="ipm",
        metadata={
            "help": (
                "Method to build adapter. The KPM not only achieves better performance than LoRA on fine-tuning tasks, but "
                "also mitigates the catastrophic forgetting of pre-trained world knowledge. When preserving pre-trained "
                "knowledge is not a concern, the IPM is favored because it can further accelerate convergence and enhance "
                "the fine-tuning performance."
            )
        },
    )
    verbose: bool = field(default=False, metadata={"help": "If true, prints the progress of CorDA initialization."})
    use_float16_for_covariance: bool = field(
        default=False,
        metadata={
            "help": (
                "If true, uses float16 for the covariance matrix. This can reduce the memory usage of the covariance matrix "
                "by half, but may lead to numerical instability."
            )
        },
    )
    prune_temporary_fields: bool = field(
        default=True, metadata={"help": "If true, temporary fields generated in CorDA preprocessing will be pruned."}
    )


@dataclass
class AstraConfig:
    """
    This is the sub-configuration class to store the configuration of a [`LoraModel`] when using Astra.

    Args:
        cache_file (`Optional[str]`):
            File to store the eigendecomposition cache. The cache is much smaller than the residual model (for example,
            residual model of Llama-3-8b is 15GB, while the cache is 1.4GB), but with cache and original model weights,
            residual model weights can be built quickly. If you need to reuse residual model weights with limited
            storage, you can store the cache instead.
        covariance_file (`Optional[str]`):
            File to store the covariance matrix. If you wish to train multiple models with different ranks, but they
            sample from the same dataset, you can store the covariance matrix and reuse it for different ranks. Note
            that covariance file is usually large (comparable to model size), so you will need sufficient storage.
        verbose (`bool`):
            If true, prints the progress of Astra initialization. Defaults to `False`.
        use_float16_for_covariance (`bool`):
            If true, uses float16 for the covariance matrix. This can reduce the memory usage of the covariance matrix
            by half, but may lead to numerical instability. Defaults to `False`.
        prune_temporary_fields (`bool`):
            If true, temporary fields generated in Astra preprocessing will be pruned. Defaults to `True`.
    """

    cache_file: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "File to store the eigendecomposition cache. The cache is much smaller than the residual model (for "
                "example, residual model of Llama-3-8b is 15GB, while the cache is 1.4GB), but with cache and original "
                "model weights, residual model weights can be built quickly. If you need to reuse residual model "
                "weights with limited storage, you can store the cache instead."
            )
        },
    )
    covariance_file: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "File to store the covariance matrix. If you wish to train multiple models with different ranks, but "
                "they sample from the same dataset, you can store the covariance matrix and reuse it for different "
                "ranks. Note that covariance file is usually large (comparable to model size), so you will need "
                "sufficient storage."
            )
        },
    )
    verbose: bool = field(default=False, metadata={"help": "If true, prints the progress of Astra initialization."})
    use_float16_for_covariance: bool = field(
        default=False,
        metadata={
            "help": (
                "If true, uses float16 for the covariance matrix. This can reduce the memory usage of the covariance "
                "matrix by half, but may lead to numerical instability."
            )
        },
    )
    prune_temporary_fields: bool = field(
        default=True, metadata={"help": "If true, temporary fields generated in Astra preprocessing will be pruned."}
    )


@dataclass
class BayesianLoraConfig:
    """
    This is the sub-configuration class to store the configuration for Bayesian-LoRA
    (https://huggingface.co/papers/2601.21003).

    Bayesian-LoRA keeps the low-rank structure of LoRA, but treats both LoRA factors A and B as random variables. Each
    factor is parametrized by a small matrix of inducing weights with a variational posterior; the factor itself is
    drawn from the conditional of a matrix-normal prior given the inducing weights. This yields calibrated predictive
    uncertainty when averaging the predictions of several weight samples.

    Usage:
        - In training mode, the factors are sampled in every forward pass, and the KL divergence returned by
          `peft_model.base_model._get_bayesian_lora_loss()` must be added to the loss (typically scaled by the inverse
          of the number of training batches per epoch).
        - In eval mode, a deterministic point estimate of the factors is used, so the adapter behaves like a regular
          LoRA adapter and can be merged.
        - To obtain Monte Carlo predictions, sample in eval mode with `with
          peft.helpers.enable_probabilistic_sampling(model): ...` and average the outputs of several forward passes.

    The initialization is controlled by `LoraConfig.init_lora_weights`: if `True` (default), the point estimate of B is
    zero, so that the adapter does not change the output at initialization; if `False`, the inducing weights of both
    factors are initialized randomly, as in the experiments of the paper.

    The defaults work well in most cases. To make the predictions more diverse (more uncertain), increase `max_lambda`
    and `max_inducing_sd`; to make the adapter behave more like a regular LoRA adapter, decrease them.

    Args:
        inducing_rows (`int`, defaults to 9):
            Number of rows of the inducing weight matrix of each factor. Together with `inducing_cols`, this determines
            the capacity of the adapter, similar to the rank of LoRA: increase both for a more expressive posterior,
            decrease them for fewer trainable parameters. For a layer with `in_features` inputs and `out_features`
            outputs, the number of trainable parameters grows with `inducing_rows * out_features + inducing_cols *
            in_features`. Values slightly above the LoRA rank `r` are a good starting point.
        inducing_cols (`int`, defaults to 9):
            Number of columns of the inducing weight matrix of each factor, see `inducing_rows`.
        prior_sd (`float`, defaults to 1.0):
            Standard deviation of the prior over the adapter weights. It scales the adapter weights: with larger
            values, the adapter changes the output of the base model faster during training, similar to a larger
            learning rate; with smaller values, the adapter stays closer to the base model.

            The recommended setting is the default of 1.0 together with `sqrt_width_scaling=False` (also the default)
            and the default initialization of PEFT (`init_lora_weights=True`, i.e. the adapter does not change the
            output at initialization). In our tests, the adapter then trains at a similar pace to LoRA and gives good
            accuracy and calibration.

            The experiments of the paper used a different setting: `prior_sd=0.1` together with
            `sqrt_width_scaling=True` and a random initialization of both factors (`init_lora_weights=False`). To
            replicate it, set all three. Do not combine these values of `prior_sd` and `sqrt_width_scaling` with the
            default initialization, as the adapter then stays nearly frozen. Note that this setting is provided for
            reproducibility; in a quick test with the recipe of the PEFT example, it performed worse than the defaults.
        sqrt_width_scaling (`bool`, defaults to `False`):
            Whether to divide `prior_sd` by the square root of the input dimension of each factor, as is common for
            priors of Bayesian neural networks. The default of `False` is recommended, see `prior_sd`. If you enable
            this, the effective standard deviation becomes much smaller.
        max_lambda (`Optional[float]`, defaults to 0.03):
            Upper bound of lambda, the scale of the noise of the weights that is not explained by the inducing weights.
            Lambda is learned and starts at a small value. A larger bound allows for noisier weights, i.e. more diverse
            Monte Carlo predictions, but can make training less stable and reduce accuracy; a smaller bound keeps the
            adapter closer to a deterministic LoRA adapter. `None` means no bound.
        max_inducing_sd (`Optional[float]`, defaults to 0.1):
            Upper bound of the standard deviation of the variational posterior over the inducing weights. The standard
            deviation is learned and starts at a small value. As for `max_lambda`, a larger bound allows for more
            diverse predictions and a smaller bound for more stable training. `None` means no bound.
        use_flow (`bool`, defaults to `True`):
            Whether to transform the inducing weights with a masked autoregressive flow, which makes the posterior
            non-Gaussian and thus more expressive. Disable it to save a few parameters and some computation, at the
            cost of a slightly less flexible posterior.
        num_flow_layers (`Optional[int]`):
            Number of layers of the flow, i.e. the number of masked autoregressive transforms that are applied one
            after the other. A single layer gives the best accuracy in the experiments of the paper. More layers make
            the posterior more expressive, which can improve the calibration, in particular on larger datasets, at the
            cost of more trainable parameters and a longer training time. Defaults to 1 if `use_flow=True`; must not be
            set if `use_flow=False`.
        flow_hidden_features (`Optional[int]`):
            Hidden size of the autoregressive network of each flow layer. Increase it for a more expressive flow.
            Defaults to 16 if `use_flow=True`; must not be set if `use_flow=False`.
    """

    inducing_rows: int = field(
        default=9, metadata={"help": "Number of rows of the inducing weight matrix of each factor."}
    )
    inducing_cols: int = field(
        default=9, metadata={"help": "Number of columns of the inducing weight matrix of each factor."}
    )
    prior_sd: float = field(
        default=1.0, metadata={"help": "Standard deviation of the prior over the adapter weights."}
    )
    sqrt_width_scaling: bool = field(
        default=False,
        metadata={"help": "Whether to divide `prior_sd` by the square root of the input dimension of each factor."},
    )
    max_lambda: Optional[float] = field(
        default=0.03,
        metadata={
            "help": (
                "Upper bound of lambda, the scale of the noise of the weights that is not explained by the inducing "
                "weights. `None` means no bound."
            )
        },
    )
    max_inducing_sd: Optional[float] = field(
        default=0.1,
        metadata={
            "help": (
                "Upper bound of the standard deviation of the variational posterior over the inducing weights. `None` "
                "means no bound."
            )
        },
    )
    use_flow: bool = field(
        default=True,
        metadata={"help": "Whether to transform the inducing weights with a masked autoregressive flow."},
    )
    num_flow_layers: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "Number of masked autoregressive transforms of the flow. Defaults to 1 if `use_flow=True`; must not "
                "be set if `use_flow=False`."
            )
        },
    )
    flow_hidden_features: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "Hidden size of the autoregressive network of each flow layer. Defaults to 16 if `use_flow=True`; "
                "must not be set if `use_flow=False`."
            )
        },
    )

    def __post_init__(self):
        if self.inducing_rows <= 0 or self.inducing_cols <= 0:
            raise ValueError(
                "`inducing_rows` and `inducing_cols` must be positive integers; got "
                f"{self.inducing_rows} and {self.inducing_cols}."
            )
        if self.prior_sd <= 0:
            raise ValueError(f"`prior_sd` must be positive; got {self.prior_sd}.")
        if self.max_lambda is not None and self.max_lambda <= 0:
            raise ValueError(f"`max_lambda` must be positive or `None`; got {self.max_lambda}.")
        if self.max_inducing_sd is not None and self.max_inducing_sd <= 0:
            raise ValueError(f"`max_inducing_sd` must be positive or `None`; got {self.max_inducing_sd}.")

        # the defaults of the arguments of the flow are `None`, so that setting them without the flow can be detected
        if not self.use_flow:
            if self.num_flow_layers is not None:
                raise ValueError(
                    "`num_flow_layers` is only used by the flow, but `use_flow=False`; got "
                    f"`num_flow_layers={self.num_flow_layers}`."
                )
            if self.flow_hidden_features is not None:
                raise ValueError(
                    "`flow_hidden_features` is only used by the flow, but `use_flow=False`; got "
                    f"`flow_hidden_features={self.flow_hidden_features}`."
                )
        else:
            if self.num_flow_layers is None:
                self.num_flow_layers = 1
            elif self.num_flow_layers <= 0:
                raise ValueError(f"`num_flow_layers` must be a positive integer; got {self.num_flow_layers}.")
            if self.flow_hidden_features is None:
                self.flow_hidden_features = 16
            elif self.flow_hidden_features <= 0:
                raise ValueError(
                    f"`flow_hidden_features` must be a positive integer; got {self.flow_hidden_features}."
                )


@dataclass
class LoraConfig(PeftConfig):
    """
    This is the configuration class to store the configuration of a [`LoraModel`].

    Args:
        r (`int`):
            Lora attention dimension (the "rank").
        target_modules (`Optional[Union[List[str], str]]`):
            The names of the modules to apply the adapter to. If this is specified, only the modules with the specified
            names will be replaced. When passing a string, a regex match will be performed. When passing a list of
            strings, either an exact match will be performed or it is checked if the name of the module ends with any
            of the passed strings. If this is specified as 'all-linear', then all linear/Conv1D modules are chosen (if
            the model is a PreTrainedModel, the output layer excluded). If this is not specified, modules will be
            chosen according to the model architecture. If the architecture is not known, an error will be raised -- in
            this case, you should specify the target modules manually. To avoid targeting any modules (because you want
            to apply `target_parameters`), set `target_modules=[]`.
        exclude_modules (`Optional[Union[List[str], str]]`):
            The names of the modules to not apply the adapter. When passing a string, a regex match will be performed.
            When passing a list of strings, either an exact match will be performed or it is checked if the name of the
            module ends with any of the passed strings.
        lora_alpha (`int`):
            The alpha parameter for Lora scaling. For experimentation you will probably not experience errors when
            passing floats here but note that this is in violation of the type signature, not expected and may break
            with other tools in the ecosystem.
        lora_dropout (`float`):
            The dropout probability for Lora layers.
        fan_in_fan_out (`bool`):
            Set this to True if the layer to replace stores weight like (fan_in, fan_out). For example, gpt-2 uses
            `Conv1D` which stores weights like (fan_in, fan_out) and hence this should be set to `True`.
        bias (`str`):
            Bias type for LoRA. Can be 'none', 'all' or 'lora_only'. If 'all' or 'lora_only', the corresponding biases
            will be updated during training. Be aware that this means that, even when disabling the adapters, the model
            will not produce the same output as the base model would have without adaptation.
        use_rslora (`bool`):
            When set to True, uses [Rank-Stabilized LoRA](https://huggingface.co/papers/2312.03732) which sets the
            adapter scaling factor to `lora_alpha/math.sqrt(r)`, since it was proven to work better. Otherwise, it will
            use the original default value of `lora_alpha/r`.
        modules_to_save (`List[str]`):
            List of modules apart from adapter layers to be set as trainable and saved in the final checkpoint.
        init_lora_weights (`bool` | `Literal["gaussian", "eva", "olora", "pissa", "pissa_niter_[number of iters]", "corda", "astra", "loftq", "orthogonal", "mica", "nora"]`):
            How to initialize the weights of the adapter layers. Passing True (default) results in the default
            initialization from the reference implementation from Microsoft, with the LoRA B weight being set to 0.
            This means that without further training, the LoRA adapter will be a no-op. Setting the initialization to
            False leads to random initialization of LoRA A and B, meaning that LoRA is not a no-op before training;
            this setting is intended for debugging purposes. Passing 'gaussian' results in Gaussian initialization
            scaled by the LoRA rank for linear and layers. Pass `'loftq'` to use LoftQ initialization. Passing `'eva'`
            results in a data-driven initialization of <a href='https://huggingface.co/papers/2410.07170' >Explained
            Variance Adaptation</a>. EVA initializes LoRA based on the SVD of layer input activations and achieves SOTA
            performance due to its ability to adapt to the finetuning data. Pass `'olora'` to use OLoRA initialization.
            Passing `'pissa'` results in the initialization of <a href='https://huggingface.co/papers/2404.02948'
            >Principal Singular values and Singular vectors Adaptation (PiSSA)</a>, which converges more rapidly than
            LoRA and ultimately achieves superior performance. Moreover, PiSSA reduces the quantization error compared
            to QLoRA, leading to further enhancements. Passing `'pissa_niter_[number of iters]'` initiates
            Fast-SVD-based PiSSA initialization, where `[number of iters]` indicates the number of subspace iterations
            to perform FSVD, and must be a nonnegative integer. When `[number of iters]` is set to 16, it can complete
            the initialization of a 7B model within seconds, and the training effect is approximately equivalent to
            using SVD. Passing `'corda'` results in the initialization of <a
            href='https://huggingface.co/papers/2406.05223' >Context-Oriented Decomposition Adaptation</a>, which
            converges even more rapidly than PiSSA in Instruction-Previewed Mode, and preserves world knowledge better
            than LoRA in Knowledge-Preserved Mode. Passing `'astra'` results in the initialization of <a
            href='https://huggingface.co/papers/2602.19111' >Activation-Space Tail-Eigenvector Low-Rank Adaptation</a>,
            which projects the base weight onto the eigenspace of the output activations estimated from a small
            calibration dataset. Passing `"orthogonal"` results in LoRA A and B being initialized orthogonally; in
            this, it resembles `"olora"`, but the base weights are left untouched (requires `r` to be even, only
            supported for linear layers for now). Passing `"mica"` results in the initialization of <a
            href='https://arxiv.org/abs/2604.01694' >Minor Component Adaptation (MiCA)</a>, which initializes B from
            the r left singular vectors of the base weight associated with the smallest singular values, sets A to
            zero, and freezes B during training; only A is updated. Currently supported for linear and embedding
            layers. Passing `"nora"` results in the initialization of <a
            href='https://huggingface.co/papers/2608.31036' >Normalized Low-Rank Adaptation (NoRA)</a>, which
            normalizes each column of the randomly initialized LoRA A weight to unit L2 norm and sets the LoRA B weight
            to zero. Normalization is applied only at initialization; the base weights are unchanged and both A and B
            remain trainable. The recommended setting is `lora_alpha` equal to `r` with `use_rslora=False`, which keeps
            a 1:1 ratio and a scaling factor of 1. Currently supported for linear layers and for `nn.Parameter`s
            targeted with `target_parameters`.
        layers_to_transform (`Union[List[int], int]`):
            The layer indices to transform. If a list of ints is passed, it will apply the adapter to the layer indices
            that are specified in this list. If a single integer is passed, it will apply the transformations on the
            layer at this index.
        layers_pattern (`Optional[Union[List[str], str]]`):
            The layer pattern name, used only if `layers_to_transform` is different from `None`. This should target the
            `nn.ModuleList` of the model, which is often called `'layers'` or `'h'`.
        rank_pattern (`dict`):
            The mapping from layer names or regexp expression to ranks which are different from the default rank
            specified by `r`. For example, `{'^model.decoder.layers.0.encoder_attn.k_proj': 16}`.
        alpha_pattern (`dict`):
            The mapping from layer names or regexp expression to alphas which are different from the default alpha
            specified by `lora_alpha`. For example, `{'^model.decoder.layers.0.encoder_attn.k_proj': 16}`.
        megatron_config (`Optional[dict]`):
            The TransformerConfig arguments for Megatron. It is used to create LoRA's parallel linear layer. You can
            get it like this, `core_transformer_config_from_args(get_args())`, these two functions being from Megatron.
            The arguments will be used to initialize the TransformerConfig of Megatron. You need to specify this
            parameter when you want to apply LoRA to the ColumnParallelLinear and RowParallelLinear layers of megatron.
        megatron_core (`Optional[str]`):
            The core module from Megatron to use, defaults to `"megatron.core"`.
        trainable_token_indices (`Optional[Union[List[int], dict[str, List[int]]]]`)
            Lets you specify which token indices to selectively fine-tune without requiring to re-train the whole
            embedding matrix using the `peft.TrainableTokensModel` method. You can specify token indices in two ways.
            Either you specify a list of indices which will then target the model's input embedding layer (or, if not
            found, `embed_tokens`). Alternatively, you can specify a dictionary where the key is the name of the
            embedding module and the values are the list of token indices, e.g. `{'embed_tokens': [0, 1, ...]}`. Note
            that training with FSDP requires `use_orig_params=True` to avoid issues with non-uniform `requires_grad`.
        loftq_config (`Optional[LoftQConfig]`):
            The configuration of LoftQ. If this is not None, then LoftQ will be used to quantize the backbone weights
            and initialize Lora layers. Also pass `init_lora_weights='loftq'`. Note that you should not pass a
            quantized model in this case, as LoftQ will quantize the model itself. LoftQ is only applied to linear
            layers, including those targeted via `target_parameters`. Embedding and convolutional layers are not
            supported and use the default LoRA initialization instead. `nn.MultiheadAttention` layers are not supported
            and raise an error.
        eva_config (`Optional[EvaConfig]`):
            The configuration of EVA. At a minimum the dataset argument needs to be set (use the same dataset as for
            finetuning).
        corda_config (`Optional[CordaConfig]`):
            The configuration of CorDA. If this is not None, then CorDA will be used to build the adapter layers. Also
            pass `init_lora_weights='corda'`.
        astra_config (`Optional[AstraConfig]`):
            The configuration of Astra. If this is not None, then Astra will be used to build the adapter layers. Also
            pass `init_lora_weights='astra'`, and call `preprocess_astra` before `get_peft_model` in this case.
        lora_ga_config (`Optional[LoraGAConfig]`):
            The configuration of LoRA-GA. If this is passed, then LoRA-GA will be used to initialize the adapter
            layers. Also set `init_lora_weights='lora_ga'` in this case.
        use_dora (`bool`):
            Enable 'Weight-Decomposed Low-Rank Adaptation' (DoRA). This technique decomposes the updates of the weights
            into two parts, magnitude and direction. Direction is handled by normal LoRA, whereas the magnitude is
            handled by a separate learnable parameter. This can improve the performance of LoRA especially at low
            ranks. Right now, DoRA only supports linear and Conv2D layers. DoRA introduces a bigger overhead than pure
            LoRA, so it is recommended to merge weights for inference. For more information, see
            https://huggingface.co/papers/2402.09353.
        use_bora (`bool`):
            Enable 'Bi-dimensional Weight-Decomposed Low-Rank Adaptation' (BoRA). BoRA extends DoRA with two learnable
            magnitude vectors, one per row and one per column of the weight matrix. Right now, BoRA only supports
            linear layers and cannot be combined with `use_dora`. For more information, see
            https://huggingface.co/papers/2412.06441.
        velora_config (`Optional[VeloraConfig]`):
            Enable VeLoRA by providing a VeloraConfig. VeLoRA swaps in a custom backward pass for the LoRA A projection
            that stores compressed activations instead of the full input activations.
        kasa_config (`Optional[KasaConfig]`):
            Enable KaSA (Knowledge-aware Singular-value Adaptation) by providing a KasaConfig. KaSA truncates the `r`
            smallest singular components of the frozen base weight via a one-time SVD and inserts a learnable diagonal
            of singular values between the LoRA A and B factors. Currently only linear layers are supported.
        alora_invocation_tokens (`List[int]`):
            If not None, enable <a href='https://huggingface.co/papers/2504.12397'>'Activated LoRA' (aLoRA)</a>, with
            alora_invocation_tokens being the tokenized invocation string for the adapter (must be present in all model
            input strings). This technique selectively activates the adapter weights only on tokens during and after
            the alora_invocation_tokens. When used in a CausalLM, this means that the KV cache prior to invocation is
            interchangeable with that of the base model (and other aLoRA adapters operating this way). As a result, in
            inference pipelines involving switching between base model inference and adapter inference (e.g. agentic
            pipelines, see paper for examples), significant savings are realized (relative to LoRA) by saving prefill
            operations. Overall adapter inference speedups of an order of magnitude or more can occur on vLLM,
            depending on the length of the shared context. Note that merging is not possible due to the selective
            application of the weights.
        use_qalora (`bool`):
            It is only implemented in GPTQ for now. Enable <a
            href='https://huggingface.co/papers/2309.14717'>Quantization-Aware Low-Rank Adaptation (QALoRA)</a>. This
            technique combines quantization-aware training with LoRA to improve performance for quantized models. This
            can improve the performance of LoRA, especially at low ranks. Right now, QALoRA only supports linear
            layers.
        qalora_group_size (`int`):
            Group size parameter for QALoRA pooling, controlling the dimension reduction factor. Input dimensions are
            pooled into groups of this size, reducing the computational cost. Higher values provide more compression
            but may reduce model quality. This parameter determines how many original features are averaged together to
            create one pooled feature. Only used when `use_qalora=True`.
        monteclora_config (`Optional[MontecloraConfig]`):
            The configuration of Monteclora (Monte Carlo Low-Rank Adaptation). If passed, Monteclora will be used to
            add variational Monte Carlo sampling on top of the LoRA adapters. See `MontecloraConfig` for details on the
            individual hyperparameters.
        bayesian_lora_config (`Optional[BayesianLoraConfig]`):
            The configuration of Bayesian-LoRA. If passed, the LoRA factors are treated as random variables with a
            variational posterior based on inducing weights, see `BayesianLoraConfig` for details. Only supported for
            linear layers.
        layer_replication (`List[Tuple[int, int]]`):
            Build a new stack of layers by stacking the original model layers according to the ranges specified. This
            allows expanding (or shrinking) the model without duplicating the base model weights. The new layers will
            all have separate LoRA adapters attached to them.
        runtime_config (`LoraRuntimeConfig`):
            Runtime configurations (which are not saved or restored).
        lora_bias (`bool`):
            Defaults to `False`. Whether to enable the bias term for the LoRA B parameter. Typically, this should be
            disabled. The main use case for this is when the LoRA weights were extracted from fully fine-tuned
            parameters so the bias of those parameters can be taken into account.
        target_parameters (`List[str]`, *optional*)
            List of parameter names of the parameter names to replace with LoRA. This argument behaves similarly to
            `target_modules`, except that the parameter name should be passed. Generally, you should use
            `target_modules` to target the module (e.g. `nn.Linear`). However, in some circumstances, this is not
            possible. E.g., in many mixture of expert (MoE) layers in HF Transformers, instead of using `nn.Linear`, an
            `nn.Parameter` is used. PEFT normally overwrites the `forward` method for LoRA, but for `nn.Parameter`,
            there is none. Therefore, to apply LoRA to that parameter, it needs to be targeted with
            `target_parameters`. As an example, for Llama4, you can pass:
            `target_parameters=['feed_forward.experts.gate_up_proj', 'feed_forward.experts.down_proj]`. Passing a
            string for regex matching is not implemented yet. Note that when the model is compiled and uses
            `target_parameters`, re-compilation and/or graph breaks are expected. It is recommended not to use both at
            the same time.
        use_bdlora (`Optional[BdLoraConfig]`):
            Enable BD-LoRA (Block-Diagonal LoRA) by providing a BdLoraConfig. This technique uses block-diagonal
            matrices for LoRA-A or LoRA-B factors to enable faster multi-LoRA serving by eliminating communication
            overheads in distributed settings.
        arrow_config (`Optional[ArrowConfig]`):
            The necessary config to apply arrow routing on the model.
        ensure_weight_tying (`bool`, *optional*)
            Whether to tie weights or not after peft initialization. This will ensure that the adapters added to the
            tied layers are also tied. This is only applicable for layers passed via `modules_to_save` and
            `target_modules`.

    """

    r: int = field(default=8, metadata={"help": "Lora attention dimension"})
    target_modules: Optional[Union[list[str], str]] = field(
        default=None,
        metadata={
            "help": (
                "List of module names of the module names to replace with LoRA. "
                "For example, ['q', 'v'] or '.*decoder.*(SelfAttention|EncDecAttention).*(q|v)$'. "
                "This can also be a wildcard 'all-linear' which matches all linear/Conv1D "
                "(if the model is a PreTrainedModel, the output layer excluded). "
                "If not specified, modules will be chosen according to the model architecture, If the architecture is "
                "not known, an error will be raised -- in this case, you should specify the target modules manually. "
                "To avoid targeting any modules (because you want to apply `target_parameters`), set "
                "`target_modules=[]`."
            ),
        },
    )
    exclude_modules: Optional[Union[list[str], str]] = field(
        default=None,
        metadata={"help": "List of module names or regex expression of the module names to exclude from Lora."},
    )
    lora_alpha: int = field(default=8, metadata={"help": "Lora alpha"})
    lora_dropout: float = field(default=0.0, metadata={"help": "Lora dropout"})
    fan_in_fan_out: bool = field(
        default=False,
        metadata={"help": "Set this to True if the layer to replace stores weight like (fan_in, fan_out)"},
    )
    bias: Literal["none", "all", "lora_only"] = field(
        default="none", metadata={"help": "Bias type for Lora. Can be 'none', 'all' or 'lora_only'"}
    )
    use_rslora: bool = field(
        default=False,
        metadata={
            "help": (
                "When set to True, uses [Rank-Stabilized LoRA](https://huggingface.co/papers/2312.03732)"
                " which sets the adapter scaling factor to `lora_alpha/math.sqrt(r)`, since it"
                " was proven to work better. Otherwise, it will use the original default"
                " value of `lora_alpha/r`."
            )
        },
    )
    modules_to_save: Optional[list[str]] = field(
        default=None,
        metadata={
            "help": "List of modules apart from LoRA layers to be set as trainable and saved in the final checkpoint. "
            "For example, in Sequence Classification or Token Classification tasks, "
            "the final layer `classifier/score` are randomly initialized and as such need to be trainable and saved."
        },
    )
    init_lora_weights: (
        bool
        | Literal[
            "gaussian",
            "eva",
            "olora",
            "pissa",
            "pissa_niter_[number of iters]",
            "corda",
            "astra",
            "loftq",
            "orthogonal",
            "mica",
            "nora",
        ]
    ) = field(
        default=True,
        metadata={
            "help": (
                "How to initialize the weights of the LoRA layers. "
                "Passing True (default) results in the default initialization from the reference implementation from "
                "Microsoft, with the LoRA B weight being set to 0. This means that without further training, the LoRA "
                "adapter will be a no-op. "
                "Setting the initialization to False leads to random initialization of LoRA A and B, meaning that LoRA "
                "is not a no-op before training; this setting is intended for debugging purposes. "
                "Passing `'gaussian'` results in Gaussian initialization scaled by the LoRA rank for linear and layers. "
                "Passing `'eva'` results in a data-driven initialization of Explained Variance Adaptation. "
                "Passing `'olora'` results in OLoRA initialization. "
                "Passing `'pissa'` results in PiSSA initialization. "
                "Passing `'pissa_niter_[number of iters]'` initiates Fast-SVD-based PiSSA initialization, where "
                "[number of iters] indicates the number of subspace iterations to perform fsvd, and must be a "
                "nonnegative integer. "
                "Passing `'corda'` results in CorDA initialization. "
                "Passing `'astra'` results in Astra initialization. "
                "Pass `'loftq'` to use LoftQ initialization. "
                "Pass `'orthogonal'` for orthogonal initialization of LoRA A and B. "
                "Pass `'mica'` to use MiCA initialization, where B is set to the r left singular vectors of the "
                "base weight associated with the smallest singular values, A is set to zero, and B is frozen during "
                "training (only A is updated). "
                "Pass 'nora' to use NoRA initialization, which normalizes each column of the randomly initialized "
                "LoRA A weight to unit L2 norm and sets the LoRA B weight to zero. Normalization is applied only at "
                "initialization; the base weights are unchanged and both A and B remain trainable. The recommended "
                "setting is lora_alpha equal to r with use_rslora=False, which keeps a 1:1 ratio and a scaling "
                "factor of 1. Currently supported for linear layers and for nn.Parameters targeted with "
                "target_parameters."
            ),
            # lora_variants: lists the string values (or prefixes) of init_lora_weights
            # that activate a LoRA variant (e.g. "mica" activates MiCALinearVariant).
            "lora_variants": ["mica"],
        },
    )
    layers_to_transform: Optional[Union[list[int], int]] = field(
        default=None,
        metadata={
            "help": "The layer indexes to transform, is this argument is specified, PEFT will transform only the layers indexes that are specified inside this list. If a single integer is passed, PEFT will transform only the layer at this index. "
            "This only works when target_modules is a list of str."
        },
    )
    layers_pattern: Optional[Union[list[str], str]] = field(
        default=None,
        metadata={
            "help": "The layer pattern name, used only if `layers_to_transform` is different to None and if the layer pattern is not in the common layers pattern."
            "This only works when target_modules is a list of str. This should target the `nn.ModuleList` of the "
            "model, which is often called `'layers'` or `'h'`."
        },
    )
    rank_pattern: Optional[dict] = field(
        default_factory=dict,
        metadata={
            "help": (
                "The mapping from layer names or regexp expression to ranks which are different from the default rank specified by `r`. "
                "For example, `{'^model.decoder.layers.0.encoder_attn.k_proj': 16}`."
            )
        },
    )
    alpha_pattern: Optional[dict] = field(
        default_factory=dict,
        metadata={
            "help": (
                "The mapping from layer names or regexp expression to alphas which are different from the default alpha specified by `lora_alpha`. "
                "For example, `{'^model.decoder.layers.0.encoder_attn.k_proj': 16}`."
            )
        },
    )
    megatron_config: Optional[dict] = field(
        default=None,
        metadata={
            "help": (
                "The TransformerConfig from Megatron. It is used to create LoRA's parallel linear layer."
                "You can get it like this, `core_transformer_config_from_args(get_args())`, "
                "these two functions being from Megatron."
                "You need to specify this parameter when you want to apply LoRA to the ColumnParallelLinear and "
                "RowParallelLinear layers of megatron."
                "It should be noted that we may not be able to use the `save_pretrained` and `from_pretrained` "
                "functions, because TransformerConfig may not necessarily be serialized."
                "But when using megatron, we can use `get_peft_model_state_dict` function and "
                "megatron's framework, they can also save and load models and configurations."
            )
        },
    )
    megatron_core: Optional[str] = field(
        default="megatron.core",
        metadata={
            "help": (
                "The core module from Megatron, it is used to create LoRA's parallel linear layer. "
                "It only needs to be passed in when you need to use your own modified megatron core module. "
                "Otherwise, it will use the default value `megatron.core`. "
            )
        },
    )
    trainable_token_indices: Optional[Union[list[int], dict[str, list[int]]]] = field(
        default=None,
        metadata={
            "help": (
                "Lets you specify which token indices to selectively fine-tune without requiring to re-train the "
                "whole embedding matrix using the `peft.TrainableTokensModel` method. You can specify token indices "
                "in two ways. Either you specify a list of indices which will then target the model's input embedding "
                "layer (or, if not found, `embed_tokens`). Alternatively, you can specify a dictionary where the key "
                "is the name of the embedding module and the values are the list of token indices, e.g. "
                "`{'embed_tokens': [0, 1, ...]}`. Note that training with FSDP requires `use_orig_params=True` to "
                "avoid issues with non-uniform `requires_grad`."
            )
        },
    )
    # dict type is used when loading config.json
    loftq_config: Union[LoftQConfig, dict] = field(
        default_factory=dict,
        metadata={
            "help": (
                "The configuration of LoftQ. If this is passed, then LoftQ will be used to quantize the backbone "
                "weights and initialize Lora layers. Also set `init_lora_weights='loftq'` in this case. "
                "LoftQ is only applied to linear layers, including those targeted via `target_parameters`. Embedding "
                "and convolutional layers are not supported and use the default LoRA initialization instead. "
                "`nn.MultiheadAttention` layers are not supported and raise an error."
            )
        },
    )
    eva_config: Optional[EvaConfig] = field(
        default=None,
        metadata={
            "help": (
                "The configuration of EVA. If this is passed, then EVA will be used to initialize the LoRA layers. "
                "Also set `init_lora_weights='eva'` in this case. "
            )
        },
    )
    corda_config: Optional[CordaConfig] = field(
        default=None,
        metadata={
            "help": (
                "The configuration of CorDA. If this is passed, then CorDA will be used to build the adapter layers. "
                "Also set `init_lora_weights='corda'` in this case."
            )
        },
    )
    astra_config: Optional[AstraConfig] = field(
        default=None,
        metadata={
            "help": (
                "The configuration of Astra. If this is passed, then Astra will be used to build the adapter layers. "
                "Also set `init_lora_weights='astra'` and call `preprocess_astra` before `get_peft_model` in this "
                "case."
            )
        },
    )
    lora_ga_config: Optional[LoraGAConfig] = field(
        default=None,
        metadata={
            "help": (
                "The configuration of LoRA-GA. If this is passed, then LoRA-GA will be used to initialize the adapter layers. "
                "Also set `init_lora_weights='lora_ga'` in this case."
            )
        },
    )
    use_dora: bool = field(
        default=False,
        metadata={
            "help": (
                "Enable <a href='https://huggingface.co/papers/2402.09353'>'Weight-Decomposed Low-Rank Adaptation' (DoRA)</a>. This technique decomposes the updates of the "
                "weights into two parts, magnitude and direction. Direction is handled by normal LoRA, whereas the "
                "magnitude is handled by a separate learnable parameter. This can improve the performance of LoRA, "
                "especially at low ranks. Right now, DoRA only supports linear and Conv2D layers. DoRA introduces a bigger"
                "overhead than pure LoRA, so it is recommended to merge weights for inference."
            ),
            "is_lora_variant": True,
        },
    )
    use_bora: bool = field(
        default=False,
        metadata={
            "help": (
                "Enable <a href='https://huggingface.co/papers/2412.06441'>'Bi-dimensional Weight-Decomposed "
                "Low-Rank Adaptation' (BoRA)</a>. This technique extends DoRA by learning two magnitude vectors, one "
                "for the rows and one for the columns of the weight matrix. Right now, BoRA only supports linear "
                "layers and cannot be combined with `use_dora`."
            ),
            "is_lora_variant": True,
        },
    )
    velora_config: Optional[Union[VeloraConfig, dict]] = field(
        default=None,
        metadata={
            "help": (
                "Enable VeLoRA as a LoRA variant by providing a VeloraConfig. VeLoRA swaps in a custom backward pass "
                "for the LoRA A projection that stores compressed activations instead of the full input activations."
            ),
            "is_lora_variant": True,
        },
    )
    alora_invocation_tokens: Optional[list[int]] = field(
        default=None,
        metadata={
            "help": (
                "If not None, enable <a href='https://huggingface.co/papers/2504.12397'>'Activated LoRA' (aLoRA)</a>, with "
                "alora_invocation_tokens being the tokenized invocation string for the adapter (must be present in all model "
                "input strings). This technique selectively activates the adapter weights only on tokens during and after "
                "the alora_invocation_tokens. When used in a CausalLM, this means that the KV cache prior to invocation is "
                "interchangeable with that of the base model (and other aLoRA adapters operating this way). As a result, in "
                "inference pipelines involving switching between base model inference and adapter inference (e.g. agentic "
                "pipelines, see paper for examples), significant savings are realized (relative to LoRA) by saving prefill "
                "operations. Overall adapter inference speedups of an order of magnitude or more can occur on vLLM, "
                "depending on the length of the shared context. Note that merging is not possible due to the selective "
                "application of the weights."
            ),
            "is_lora_variant": True,
        },
    )
    use_qalora: bool = field(
        default=False,
        metadata={
            "help": (
                "It is only implemented in GPTQ for now. Enable <a href='https://huggingface.co/papers/2309.14717'>Quantization-Aware Low-Rank Adaptation (QALoRA)</a>."
                "This technique combines quantization-aware training "
                "with LoRA to improve performance for quantized models. This can improve the performance of LoRA, "
                "especially at low ranks. Right now, QALoRA only supports linear layers."
            )
        },
    )
    qalora_group_size: int = field(
        default=16,
        metadata={
            "help": (
                "Group size parameter for QALoRA pooling, controlling the dimension reduction factor. "
                "Input dimensions are pooled into groups of this size, reducing the computational cost. "
                "Higher values provide more compression but may reduce model quality. "
                "This parameter determines how many original features are averaged together to create "
                "one pooled feature. Only used when `use_qalora=True`."
            )
        },
    )

    monteclora_config: Optional[MontecloraConfig] = field(
        default=None,
        metadata={
            "help": (
                "The configuration of Monteclora (Monte Carlo Low-Rank Adaptation). If passed, Monteclora will be "
                "used to add variational Monte Carlo sampling on top of the LoRA adapters. See `MontecloraConfig` "
                "for details on the individual hyperparameters."
            ),
            "is_lora_variant": True,
        },
    )
    bayesian_lora_config: Optional[BayesianLoraConfig] = field(
        default=None,
        metadata={
            "help": (
                "The configuration of Bayesian-LoRA. If passed, the LoRA factors are treated as random variables with "
                "a variational posterior based on inducing weights, see `BayesianLoraConfig` for details. Only "
                "supported for linear layers."
            ),
            "is_lora_variant": True,
        },
    )
    # Enables replicating layers in a model to expand it to a larger model.
    layer_replication: Optional[list[tuple[int, int]]] = field(
        default=None,
        metadata={
            "help": (
                "This enables using LoRA to effectively expand a transformer model to a larger size by repeating some layers. "
                "The transformation handles models (currently Llama, Bert or Falcon compatible architectures) with "
                "a module list in the model which it modifies to expand the number of modules. "
                "Base weights are shared so the memory usage is close to the original model. The intended use is these base weights "
                "remain fixed during finetuning but each layer has a separate LoRA adapter so the layers can be specialed via "
                "the adapter layers fit during fine tuning."
                "The format is a list of [start, end) pairs which specify the layer ranges to stack. For example:\n"
                "   Original model has 5 layers labelled by their position in the model: `[0, 1, 2, 3, 4]`\n"
                "   layer_replication: `[[0, 4], [2, 5]]`\n"
                "   Final model will have this arrangement of original layers: `[0, 1, 2, 3, 2, 3, 4]`\n"
                "This format is based on what is used for pass-through merges in mergekit. It makes it simple to select sequential "
                "ranges of a model and stack them while reusing layers at either end of each sequence."
            )
        },
    )
    runtime_config: LoraRuntimeConfig = field(
        default_factory=LoraRuntimeConfig, metadata={"help": "Runtime configurations"}
    )
    lora_bias: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether to enable the bias term for the LoRA B parameter. Typically, this should be disabled. The "
                "main use case for this is when the LoRA weights were extracted from fully fine-tuned parameters so "
                "the bias of those parameters can be taken into account."
            )
        },
    )
    target_parameters: Optional[list[str]] = field(
        default=None,
        metadata={
            "help": (
                "List of parameter names or regex expression of the parameter names to replace with LoRA. "
                "This argument behaves similarly to `target_modules`, except that the parameter name should be passed. "
                "Generally, you should use `target_modules` to target the module (e.g. `nn.Linear`). However, in some "
                "circumstances, this is not possible. E.g., in many mixture of expert (MoE) layers in HF Transformers, "
                "instead of using `nn.Linear`, an `nn.Parameter` is used. PEFT normally overwrites the `forward` "
                "method for LoRA, but for `nn.Parameter`, there is none. Therefore, to apply LoRA to that parameter, "
                "it needs to be targeted with `target_parameters`. As an example, for Llama4, you can pass: "
                "`target_parameters=['feed_forward.experts.gate_up_proj', 'feed_forward.experts.down_proj]`. Passing a "
                "string for regex matching is not implemented yet. Note that when the model is compiled and uses "
                "`target_parameters`, re-compilation and/or graph breaks are expected. It is recommended not to use "
                "both at the same time."
            )
        },
    )
    use_bdlora: Optional[BdLoraConfig] = field(
        default=None,
        metadata={
            "help": (
                "Enable BD-LoRA (Block-Diagonal LoRA) by providing a BdLoraConfig. This technique uses block-diagonal matrices for LoRA-A or LoRA-B "
                "factors to enable faster multi-LoRA serving by eliminating communication overheads in distributed settings."
            ),
            "is_lora_variant": True,
        },
    )
    arrow_config: Optional[ArrowConfig] = field(
        default=None,
        metadata={
            "help": "The necessary config to apply arrow routing on the model.",
            "is_lora_variant": True,
        },
    )
    kasa_config: Optional[KasaConfig] = field(
        default=None,
        metadata={
            "help": (
                "Enable KaSA (Knowledge-aware Singular-value Adaptation) as a LoRA variant by providing a "
                "`KasaConfig`. KaSA truncates the `r` smallest singular components of the frozen base weight via a "
                "one-time SVD and parametrizes the trainable update with a learnable diagonal of singular values "
                "(`lora_diag`) inserted between the LoRA A and B factors. Currently only linear layers are "
                "supported. See `KasaConfig` for details on the individual hyperparameters."
            ),
            "is_lora_variant": True,
        },
    )
    ensure_weight_tying: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether to tie weights or not after peft initialization. "
                "This will ensure that the adapters added to the tied layers "
                "are also tied. This is only applicable for layers passed via "
                "`modules_to_save`, `target_modules` and `trainable_token_indices`."
            )
        },
    )

    def to_dict(self):
        """
        Returns the configuration for your adapter model as a dictionary. Removes runtime configurations.
        """
        rv = super().to_dict()
        rv.pop("runtime_config")
        return rv

    def __post_init__(self):
        super().__post_init__()
        self.peft_type = PeftType.LORA
        if isinstance(self.monteclora_config, dict):
            self.monteclora_config = MontecloraConfig(**self.monteclora_config)
        if isinstance(self.bayesian_lora_config, dict):
            self.bayesian_lora_config = BayesianLoraConfig(**self.bayesian_lora_config)
        if self.bayesian_lora_config is not None and not isinstance(self.init_lora_weights, bool):
            raise ValueError(
                "Bayesian-LoRA only supports `init_lora_weights=True` (point estimate of B is zero) or "
                f"`init_lora_weights=False` (random initialization), got {self.init_lora_weights!r}."
            )
        self.target_modules = (
            set(self.target_modules) if isinstance(self.target_modules, list) else self.target_modules
        )
        self.exclude_modules = (
            set(self.exclude_modules) if isinstance(self.exclude_modules, list) else self.exclude_modules
        )

        if self.ensure_weight_tying:
            self.modules_to_tie = None
            self.target_modules_to_tie = None

        # Nested sub-configs: save_pretrained serializes them via asdict, so after loading from a checkpoint they
        # arrive as plain dicts and must be converted back (see issue #3583). Unified handling for all variants
        # via _get_lora_subconfig — it also validates that the value is None, an instance, or a dict.
        self.velora_config = _get_lora_subconfig(self.velora_config, VeloraConfig)
        self.kasa_config = _get_lora_subconfig(self.kasa_config, KasaConfig)
        self.eva_config = _get_lora_subconfig(self.eva_config, EvaConfig)
        self.corda_config = _get_lora_subconfig(self.corda_config, CordaConfig)
        self.astra_config = _get_lora_subconfig(self.astra_config, AstraConfig)
        self.lora_ga_config = _get_lora_subconfig(self.lora_ga_config, LoraGAConfig)
        self.arrow_config = _get_lora_subconfig(self.arrow_config, ArrowConfig)
        self.use_bdlora = _get_lora_subconfig(self.use_bdlora, BdLoraConfig)

        if isinstance(self.target_parameters, str):
            raise TypeError("`target_parameters` must be a list of strings or None.")
        if self.target_parameters and self.init_lora_weights == "astra":
            raise ValueError("`target_parameters` is not supported with Astra, please use `target_modules` instead.")

        # if target_modules is a regex expression, then layers_pattern should be None
        if isinstance(self.target_modules, str) and self.layers_pattern is not None:
            raise ValueError("`layers_pattern` cannot be used when `target_modules` is a str.")

        # check for layers_to_transform and layers_pattern
        if self.layers_pattern and self.layers_to_transform is None:
            raise ValueError("When `layers_pattern` is specified, `layers_to_transform` must also be specified. ")

        if self.use_dora and self.megatron_config:
            raise ValueError("DoRA does not support megatron_core, please set `use_dora=False`.")

        # handle init_lora_weights and loftq_config
        if self.init_lora_weights == "loftq":
            if not importlib.util.find_spec("scipy"):
                raise ImportError("The required package 'scipy' is not installed. Please install it to continue.")
            if not self.loftq_config:
                raise ValueError("`loftq_config` must be specified when `init_lora_weights` is 'loftq'.")
            if not isinstance(self.loftq_config, dict):
                # convert loftq_config to dict
                self.loftq_config = vars(self.loftq_config)
        elif self.loftq_config:
            self.loftq_config = {}
            warnings.warn("`loftq_config` specified but will be ignored when `init_lora_weights` is not 'loftq'.")

        elif self.init_lora_weights == "eva" and self.eva_config is None:
            warnings.warn("`init_lora_weights` is 'eva' but `eva_config` is not specified. Using default EVA config.")
            self.eva_config = EvaConfig()
        elif self.init_lora_weights != "eva" and self.eva_config is not None:
            warnings.warn("`eva_config` specified but will be ignored when `init_lora_weights` is not 'eva'.")

        elif self.init_lora_weights == "corda" and self.corda_config is None:
            warnings.warn(
                "`init_lora_weights` is 'corda' but `corda_config` is not specified. Using default CorDA config."
            )
            self.corda_config = CordaConfig()
        elif self.init_lora_weights != "corda" and self.corda_config is not None:
            warnings.warn("`corda_config` specified but will be ignored when `init_lora_weights` is not 'corda'.")

        elif self.init_lora_weights == "astra" and self.astra_config is None:
            warnings.warn(
                "`init_lora_weights` is 'astra' but `astra_config` is not specified. Using default Astra config."
            )
            self.astra_config = AstraConfig()
        elif self.init_lora_weights != "astra" and self.astra_config is not None:
            warnings.warn("`astra_config` specified but will be ignored when `init_lora_weights` is not 'astra'.")

        if self.lora_bias:
            if self.init_lora_weights not in (True, False):
                raise ValueError(
                    f"The argument lora_bias=True is only supported with init_lora_weights=True or False, got "
                    f"init_lora_weights={self.init_lora_weights} instead."
                )
            if self.use_dora:
                raise ValueError("The argument lora_bias=True is not supported for DoRA, please pass use_dora=False")

        if self.alora_invocation_tokens is not None and self.task_type != "CAUSAL_LM":
            warnings.warn("aLoRA is currently only supported for CAUSAL_LM task.")

        # Using post training conversion of modified base weights to restore their initial values PiSSA/CorDA/OLoRA/LoRA-GA cannot
        # be correctly done when using rslora + rank_pattern/alpha_pattern. We can't really know if the user intends
        # this when they'll eventually call save_pretrained (i.e. if they'll pass
        # path_initial_model_for_weight_conversionl). Therefore, we only warn but don't raise an error here.
        if (
            self.use_rslora
            and (self.rank_pattern or self.alpha_pattern)
            and (
                (isinstance(self.init_lora_weights, str) and (self.init_lora_weights.startswith("pissa")))
                or (self.init_lora_weights == "olora")
                or (self.init_lora_weights == "corda")
                or (self.init_lora_weights == "astra")
                or (self.init_lora_weights == "lora_ga")
            )
        ):
            msg = (
                "Using Rank-Stabilized LoRA with rank_pattern/alpha_pattern and post-training conversion of modified "
                "base weights PiSSA/CorDA/OLoRA/LoRA-GA means that you won't be able to pass "
                "`path_initial_model_for_weight_conversion` to `save_pretrained` to restore the initial values of the "
                "base weights; if you intend to do this, please ensure not to use rslora or rank_pattern/alpha_pattern."
            )
            warnings.warn(msg)

        self._custom_modules: Optional[dict[type[nn.Module], type[nn.Module]]] = None

    def _register_custom_module(self, mapping: dict[type[nn.Module], type[nn.Module]]) -> None:
        """
        Experimental API to support providing custom LoRA layers.

        This API is subject to change, you should carefully read the docs before deciding to use it:

        https://huggingface.co/docs/peft/developer_guides/custom_models

        To register custom LoRA module types, call this method with a `mapping` argument that is a dict that maps from
        the target layer type to the custom LoRA layer type. The dict can contain multiple items if you wish to target
        multiple layer types. The target layer type can be any nn.Module that we currently don't support in PEFT,
        whether that is an official PyTorch layer type or a custom layer type. The custom LoRA module class has to be
        implemented by the user and follow the PEFT conventions for LoRA layers.

        """
        if self._custom_modules is None:
            self._custom_modules = {}
        self._custom_modules.update(mapping)


@dataclass
class LoraGAConfig:
    """
    This is the sub-configuration class to store the configuration for LoRA-GA initialization.

    LoRA-GA (Low-Rank Adaptation with Gradient Approximation) uses gradient information during initialization to
    achieve faster convergence (2-4x speedup) by aligning the initial adapter weights with the direction of full
    fine-tuning gradients.

    Reference: https://arxiv.org/abs/2407.05000

    Args:
        direction (`Literal["ArBr", "A2rBr", "ArB2r", "random"]`):
            Strategy for distributing gradient SVD components to lora_A and lora_B matrices.
            - "ArBr": Alternating indices (A takes odd, B takes even)
            - "A2rBr": A takes indices [r:2r], B takes indices [:r]
            - "ArB2r": A takes indices [:r], B takes indices [r:2r] (recommended)
            - "random": Random selection of indices
            Default: "ArB2r"
        scale (`Literal["stable", "weight_svd", "gd_scale", "unit"]`):
            Scaling strategy for adapter initialization.
            - "stable": Stable scaling with gamma parameter
            - "weight_svd": Scale based on weight matrix singular values
            - "gd_scale": Gradient descent based scaling
            - "unit": No additional scaling
            Default: "stable"
        stable_gamma (`int`):
            Gamma parameter for stable scaling method. Default: 16
    """

    direction: Literal["ArBr", "A2rBr", "ArB2r", "random"] = field(
        default="ArB2r", metadata={"help": "Component distribution strategy from gradient SVD"}
    )
    scale: Literal["stable", "weight_svd", "gd_scale", "unit"] = field(
        default="stable", metadata={"help": "Scaling strategy for initialization"}
    )
    stable_gamma: int = field(default=16, metadata={"help": "Gamma parameter for stable scaling"})


@dataclass
class MontecloraConfig:
    """
    This is the sub-configuration class to store the configuration for Monteclora (Monte Carlo Low-Rank Adaptation).
    Monteclora introduces variational inference into LoRA by adding Monte Carlo sampling to the adapter weights.

    In practice you can think of Monteclora as adding stochastic, learned perturbations on top of the LoRA weights to
    obtain a better-calibrated and better-regularized adapter. The arguments below let you trade off stability,
    regularization strength, and compute cost.

    Args:
        num_samples (`int`):
            Number of Monte Carlo samples to draw per forward pass. Higher values usually give smoother training and
            better uncertainty estimates but increase compute and memory usage. Lower this if training is too slow or
            memory constrained; increase it if training is stable and you want stronger Monte Carlo averaging.
        use_entropy (`bool`):
            Whether to add an entropy regularization term that keeps the Monte Carlo weights from collapsing to a
            single sample. Turn this on if you observe the sampler becoming very peaky or want stronger regularization;
            leave it off to mimic standard LoRA more closely.
        dirichlet_prior (`float`):
            Concentration parameter for the Dirichlet prior over sample/expert weights. Larger values push the weights
            towards being more uniform (stronger regularization, less sparsity), while smaller positive values
            encourage sparser, more peaked weights. Increase if the sampler overfits; decrease (but keep > 0) if it is
            too conservative.
        sample_scaler (`float`):
            Overall scaling factor for the sampled perturbations applied to the LoRA weights. Increasing this makes the
            Monte Carlo noise stronger (more regularization and exploration, but also more training instability);
            decreasing it moves the behavior closer to standard deterministic LoRA. Setting it very close to 0 largely
            disables the effect of Monteclora.
        kl_loss_weight (`float`):
            Weight of the KL-divergence term between the variational distribution and its prior. Larger values put more
            emphasis on matching the prior (stronger regularization, potentially underfitting); smaller values rely
            more on the data likelihood (weaker regularization, potentially overfitting). Tune this if you find
            Monteclora over- or under-regularizing the adapter.
        buffer_size (`int`):
            Size of the internal buffer used by the Monte Carlo sampler (e.g. for storing recent statistics). Larger
            values can stabilize the estimated variational parameters at the cost of additional memory; reduce this if
            you are memory constrained.
    """

    num_samples: int = field(
        default=8,
        metadata={
            "help": (
                "Number of Monte Carlo samples to draw per forward pass. Higher values usually give smoother "
                "training and better uncertainty estimates but increase compute and memory usage. Lower this if "
                "training is too slow or memory constrained; increase it if training is stable and you want "
                "stronger Monte Carlo averaging."
            )
        },
    )
    use_entropy: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether to add an entropy regularization term that keeps the Monte Carlo weights from collapsing "
                "to a single sample. Turn this on if you observe the sampler becoming very peaky or want stronger "
                "regularization."
            )
        },
    )
    dirichlet_prior: float = field(
        default=0.1,
        metadata={"help": "Prior parameter for Dirichlet distribution used in expert weight sampling."},
    )
    sample_scaler: float = field(
        default=1e-4,
        metadata={
            "help": "Scaling factor for the Monte Carlo samples. Controls the magnitude of variational perturbations."
        },
    )
    kl_loss_weight: float = field(
        default=1e-5,
        metadata={"help": "Weight for the KL divergence loss component in the variational objective."},
    )
    buffer_size: int = field(
        default=150,
        metadata={"help": "Size of the buffer for the Monte Carlo sampler."},
    )

    def __post_init__(self):
        if self.num_samples <= 0:
            raise ValueError("`num_samples` must be greater than 0.")
        if self.dirichlet_prior <= 0:
            raise ValueError("`dirichlet_prior` must be greater than 0.")
        if self.buffer_size <= 0:
            raise ValueError("`buffer_size` must be greater than 0.")
