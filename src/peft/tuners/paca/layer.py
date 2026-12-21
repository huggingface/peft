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
import warnings
from functools import lru_cache
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch import nn

from peft.tuners._buffer_dict import BufferDict
from peft.tuners.tuners_utils import BaseTunerLayer, _get_in_out_features, check_adapters_to_merge
from peft.utils import quantization_extra_repr, resolve_quantization_backend

from .config import PacaConfig


# use a LRU_cache so that the warning is only ever called once and not repeated for every layer/step/epoch
@lru_cache(None)
def _warn_once_about_module_hooks(paca_layer):
    # PaCA runs the matmul on the base weight itself instead of calling the base layer's forward. This ignores any hook
    # set on the base layer. Inform the user about this so that they can register the hooks on the PEFT module instead.
    base_layer = paca_layer.get_base_layer()
    if any(
        [
            base_layer._forward_hooks,
            base_layer._forward_pre_hooks,
            base_layer._backward_hooks,
            base_layer._backward_pre_hooks,
        ]
    ):
        warnings.warn(
            "One of the base layers adapted with PaCA has backward/forward (pre) hooks set which will be ignored "
            "by the adapter's forward implementation. Please set the hooks on the adapted layer instead (i.e., "
            "apply the hooks on the same path but after applying the PEFT config)."
        )


def _get_positions(weight, idx, row_idx) -> Optional[torch.Tensor | tuple[torch.Tensor, ...]]:
    """Where the selected submatrix (rows `row_idx`, columns `idx`) of `weight` is read and written with RAPA.

    Returns `None` for PaCA adapters, which select full columns. For RAPA adapters, the method is chosen here, once for
    all reads and writes of a forward or backward pass:

    - usually, a tensor of the positions of the submatrix in the flattened weight, for `torch.take` and `Tensor.put_`,
      which launch fewer kernels than 2d advanced indexing;
    - with deterministic algorithms, where `put_` raises although the positions are unique, a tuple with this tensor:
      the submatrix is read with `take` and written with `index_copy_` on the flattened weight;
    - if the weight is not contiguous in that case, so that the flattened weight would be a copy, and on devices other
      than CPU and CUDA, which implement neither `take` nor `put_`, a tuple of the row and column indices for 2d
      advanced indexing.
    """
    if row_idx is None:
        return None
    if not (weight.is_cuda or weight.is_cpu):
        return row_idx.unsqueeze(1), idx
    positions = torch.add(idx, row_idx.unsqueeze(1), alpha=weight.shape[1])
    if not torch.are_deterministic_algorithms_enabled():
        return positions
    if weight.is_contiguous():
        return (positions,)
    return row_idx.unsqueeze(1), idx


def _read_selected_entries(weight, idx, pos) -> torch.Tensor:
    """The columns `idx` of `weight`, or with RAPA, the submatrix at the positions `pos` (see `_get_positions`)."""
    if pos is None:
        return weight.index_select(1, idx)
    if not isinstance(pos, tuple):
        return torch.take(weight, pos)
    if len(pos) == 1:
        # torch.take works with deterministic algorithms, only Tensor.put_ raises
        return torch.take(weight, pos[0])
    return weight[pos]


def _write_selected_entries(weight, idx, pos, values) -> None:
    """Write `values` in place into the columns `idx` of `weight`, or with RAPA, into the submatrix at `pos`."""
    if pos is None:
        weight.index_copy_(1, idx, values)
    elif not isinstance(pos, tuple):
        weight.put_(pos, values)
    elif len(pos) == 1:
        weight.view(-1).index_copy_(0, pos[0].view(-1), values.reshape(-1))
    else:
        weight.index_put_(pos, values)


def _swap_in_columns(weight, indices, positions, scalings, deltas) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Write the adapted columns into `weight` in place and return the original and the adapted columns.

    If the positions of an adapter are given (RAPA), only the selected submatrix is adapted. When several adapters
    select the same weight, each adapter reads the value written by the previous one, so the weight ends up with the
    sum of all their updates, like after merging them.
    """
    originals, adapted = [], []
    try:
        for idx, pos, scaling, delta in zip(indices, positions, scalings, deltas):
            original = _read_selected_entries(weight, idx, pos)
            # Type promotion computes the sum in the higher precision of the two (usually the fp32 adapter weight);
            # writing into a tensor of the weight's dtype casts the result in the same kernel.
            columns = torch.empty_like(original)
            torch.add(original, delta, alpha=scaling, out=columns)
            _write_selected_entries(weight, idx, pos, columns)
            originals.append(original)
            adapted.append(columns)
    except BaseException:
        # If an adapter fails (e.g. with an out-of-memory error), restore the weights that the previous adapters wrote
        _restore_columns(weight, indices, positions, originals)
        raise
    return originals, adapted


def _swap_in_saved_columns(weight, indices, positions, originals, adapted) -> None:
    """Write the adapted columns returned by `_swap_in_columns` into `weight` again, for the backward pass."""
    written = []
    try:
        for idx, pos, original, columns in zip(indices, positions, originals, adapted):
            _write_selected_entries(weight, idx, pos, columns)
            written.append(original)
    except BaseException:
        # as in _swap_in_columns, only the previous adapters are restored, writing the failed one again could also fail
        _restore_columns(weight, indices, positions, written)
        raise


def _restore_columns(weight, indices, positions, originals) -> None:
    """Write the original columns of the first len(originals) adapters back into `weight`."""
    # in reverse order, so that overlapping weights of several adapters end up with the original values
    for idx, pos, original in reversed(list(zip(indices, positions, originals))):
        _write_selected_entries(weight, idx, pos, original)


_MM_OUT_DTYPE_SUPPORTED: dict[str, bool] = {}


def _mm_to_dtype(a: torch.Tensor, b: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """a @ b with the result in `dtype`.

    When the inputs are half precision and the result should be fp32 (the usual case for the adapter gradient), use
    `torch.mm(..., out_dtype=...)` where available: it saves the extra cast kernel and keeps the fp32 accumulator
    instead of rounding it to half precision first.
    """
    if a.dtype != dtype and dtype == torch.float32 and a.dtype in (torch.float16, torch.bfloat16):
        device_type = a.device.type
        if _MM_OUT_DTYPE_SUPPORTED.get(device_type, True):
            try:
                return torch.mm(a, b, out_dtype=dtype)
            except (TypeError, RuntimeError):
                # `out_dtype` was added in PyTorch 2.8 and is not supported on all devices
                _MM_OUT_DTYPE_SUPPORTED[device_type] = False
    return torch.mm(a, b).to(dtype)


class _PacaLinearFunction(torch.autograd.Function):
    """Linear layer whose weight has some of its input columns replaced by trainable values.

    This is the core of PaCA: instead of running an adapter branch next to the pretrained layer, the adapted columns
    are written into the pretrained weight right before the matmul and restored right after it. Forward and backward
    thus run a single GEMM each, like the frozen base layer, and the only activation kept for the backward pass is the
    slice of the input that corresponds to the selected columns (`r` instead of `in_features` channels).

    The swap costs a few copies of `out_features * r` elements, which does not depend on the number of tokens. The
    original and adapted columns are kept for the backward pass (again `out_features * r` elements) so that they are
    not recomputed. Restoring the columns after every matmul keeps the base weight unchanged outside of this function,
    so that saving, disabling, deleting and unloading adapters work the same as for any other PEFT method.

    With RAPA, an adapter has row indices too and only the submatrix of the selected rows and columns is swapped in.
    The gradient of this submatrix is computed from the selected rows of the output gradient.
    """

    @staticmethod
    def forward(ctx, x, bias, layer, indices, row_indices, scalings, *deltas):
        weight = layer._get_weight_for_matmul()
        positions = [_get_positions(weight, idx, row_idx) for idx, row_idx in zip(indices, row_indices)]
        originals, adapted = _swap_in_columns(weight, indices, positions, scalings, deltas)
        try:
            result = F.linear(x, weight, bias)
        finally:
            # The adapted columns were written into the frozen base weight itself. If the matmul raises (e.g. a CUDA
            # out-of-memory error that the caller catches to retry with a smaller batch), they would otherwise stay
            # there and silently change the base model, also with the adapter disabled.
            _restore_columns(weight, indices, positions, originals)

        # Only the selected input channels are needed to compute the gradient of the adapted columns. Store them in
        # the dtype of the matmul (which differs from x.dtype under autocast).
        x_parts = [x.index_select(-1, idx).to(result.dtype) for idx in indices]
        ctx.save_for_backward(*x_parts, *originals, *adapted)
        ctx.layer = layer
        # The positions of a RAPA submatrix have as many elements as the submatrix itself, so they are recomputed in
        # backward from the row and column indices instead of being kept.
        ctx.indices = indices
        ctx.row_indices = row_indices
        ctx.scalings = scalings
        ctx.delta_dtypes = [delta.dtype for delta in deltas]
        ctx.x_dtype = x.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return result

    @staticmethod
    def backward(ctx, grad_output):
        n = len(ctx.indices)
        saved = ctx.saved_tensors
        x_parts, originals, adapted = saved[:n], saved[n : 2 * n], saved[2 * n :]
        grad_x = grad_bias = None

        if ctx.needs_input_grad[0]:
            weight = ctx.layer._get_weight_for_matmul()
            positions = [_get_positions(weight, idx, row_idx) for idx, row_idx in zip(ctx.indices, ctx.row_indices)]
            _swap_in_saved_columns(weight, ctx.indices, positions, originals, adapted)
            try:
                grad_x = grad_output.matmul(weight.to(grad_output.dtype))
            finally:
                # see forward
                _restore_columns(weight, ctx.indices, positions, originals)
            del positions
            grad_x = grad_x.to(ctx.x_dtype)

        grad_output_2d = grad_output.reshape(-1, grad_output.shape[-1])
        if ctx.needs_input_grad[1]:
            grad_bias = grad_output_2d.sum(0).to(ctx.bias_dtype)

        grad_deltas = []
        # the deltas are the inputs of forward after its 6 other inputs: x, bias, layer, indices, row_indices, scalings
        for i, (x_part, row_idx, scaling, delta_dtype) in enumerate(
            zip(x_parts, ctx.row_indices, ctx.scalings, ctx.delta_dtypes)
        ):
            if not ctx.needs_input_grad[6 + i]:
                grad_deltas.append(None)
                continue
            x_part_2d = x_part.reshape(-1, x_part.shape[-1]).to(grad_output_2d.dtype)
            grad_rows = grad_output_2d if row_idx is None else grad_output_2d.index_select(1, row_idx)
            grad_delta = _mm_to_dtype(grad_rows.t(), x_part_2d, delta_dtype)
            grad_deltas.append(grad_delta.mul_(scaling))

        # no gradients for layer, indices, row_indices and scalings
        return (grad_x, grad_bias, None, None, None, None, *grad_deltas)


def _rapa_shape(out_features: int, in_features: int, r: int, hidden_size: Optional[int]) -> tuple[int, int]:
    # RAPA selects r indices along the shorter dimension of a weight and int(r * long / short) along the longer one, so
    # that the selected submatrix is balanced (see PacaConfig.use_rapa). If the longer dimension is the hidden size of
    # the model, e.g. for the key and value projections with grouped query attention, it selects r indices along both,
    # so that all layers select r indices of the hidden size. No dimension gets more indices than its size.
    short, long = sorted((out_features, in_features))
    if short < long and long == hidden_size:
        ratio = 1.0
    else:
        ratio = long / short
    num_rows = min(out_features, int(r * ratio) if out_features > in_features else r)
    num_columns = min(in_features, int(r * ratio) if in_features > out_features else r)
    return num_rows, num_columns


class PacaLayer(BaseTunerLayer):
    # All names of layers that may contain (trainable) adapter weights
    adapter_layer_names = ("paca_delta",)
    # All names of other parameters that may contain adapter-related parameters
    other_param_names = ("r", "paca_alpha", "scaling", "paca_indices", "paca_row_indices")

    def __init__(self, base_layer: nn.Module, **kwargs) -> None:
        self.base_layer = base_layer
        self.r = {}
        self.paca_alpha = {}
        self.scaling = {}
        # update of the selected columns, shape (out_features, r), or of the selected submatrix with RAPA, shape
        # (num_rows, num_columns)
        self.paca_delta = nn.ParameterDict({})
        # indices of the selected input columns, shape (r,); saved with the adapter
        self.paca_indices = BufferDict({}, persistent=True)
        # indices of the selected output rows, only for RAPA adapters, shape (num_rows,); saved with the adapter
        self.paca_row_indices = BufferDict({}, persistent=True)
        self.quantization_backend = resolve_quantization_backend(
            self.get_base_layer(), get_apply_tensor_subclass=kwargs.get("get_apply_tensor_subclass")
        )
        # Mark the weight as unmerged
        self._disable_adapters = False
        self.merged_adapters = []

        base_layer = self.get_base_layer()
        self.in_features, self.out_features = _get_in_out_features(base_layer)
        if None in (self.in_features, self.out_features):
            raise TypeError("Only nn.Linear layers are supported by PaCA currently.")
        self.kwargs = kwargs

    def update_layer(
        self,
        adapter_name: str,
        r: int,
        paca_alpha: int,
        config: PacaConfig,
        random_seed: Optional[int] = None,
        indices: Optional[list[int]] = None,
        rapa_hidden_size: Optional[int] = None,
        **kwargs,
    ) -> None:
        # random_seed is the per-layer seed derived from config.random_seed and the module name, indices are the columns
        # given for this layer in config.paca_indices_pattern, if any (see PacaModel). With RAPA, random_seed is shared
        # by all layers and rapa_hidden_size is the hidden size of the model, if it is known.
        if r <= 0:
            raise ValueError(f"`r` should be a positive integer value but the value passed is {r}")
        if indices is None and r > self.in_features:
            raise ValueError(f"`r` ({r}) cannot be larger than in_features ({self.in_features}) of the base layer.")
        row_selected = None
        if config.use_rapa:
            num_rows, num_columns = _rapa_shape(self.out_features, self.in_features, r, rapa_hidden_size)
            # Reseeding for each dimension means that the indices of all dimensions of the same size are prefixes of
            # the same permutation, which aligns them across layers. The permutation is created on the CPU, like the
            # generator, independent of the default device.
            generator = torch.Generator().manual_seed(random_seed)
            row_selected = torch.randperm(self.out_features, generator=generator, device="cpu")[:num_rows]
            generator = torch.Generator().manual_seed(random_seed)
            selected = torch.randperm(self.in_features, generator=generator, device="cpu")[:num_columns]
        elif indices is None:
            generator = torch.Generator().manual_seed(random_seed) if random_seed is not None else None
            selected = torch.randperm(self.in_features, generator=generator, device="cpu")[:r]
        else:
            if max(indices) >= self.in_features:
                raise ValueError(
                    f"The indices in `paca_indices_pattern` must be smaller than in_features ({self.in_features}) of "
                    f"the base layer, got {indices}."
                )
            selected = torch.tensor(indices, dtype=torch.int64)

        num_columns = len(selected)
        self.r[adapter_name] = num_columns
        self.paca_alpha[adapter_name] = paca_alpha
        # always r from the config, also when paca_indices_pattern gives this layer a different number of columns
        self.scaling[adapter_name] = paca_alpha / r
        # Sorting does not change which connections are trained, but gives a more regular memory access pattern.
        self.paca_indices[adapter_name] = torch.sort(selected).values
        if row_selected is None:
            num_rows = self.out_features
        else:
            num_rows = len(row_selected)
            self.paca_row_indices[adapter_name] = torch.sort(row_selected).values
        self.paca_delta[adapter_name] = nn.Parameter(torch.empty(num_rows, num_columns))
        self.reset_paca_parameters(adapter_name, config.init_weights)

        self._move_adapter_to_device_of_base_layer(adapter_name)
        self.set_adapter(self.active_adapters, inference_mode=config.inference_mode)

    def reset_paca_parameters(self, adapter_name: str, init_weights: bool = True) -> None:
        if adapter_name not in self.paca_delta.keys():
            return
        if init_weights:
            nn.init.zeros_(self.paca_delta[adapter_name])
        else:
            # only used for testing, so that the adapter is not a no-op
            nn.init.normal_(self.paca_delta[adapter_name], std=0.1)

    def _get_weight_for_matmul(self) -> torch.Tensor:
        """Return the tensor that the adapted columns are swapped into.

        For a regular layer, this is the storage of the base weight itself; the caller restores the columns after the
        matmul. For a quantized layer, this is a dequantized copy.
        """
        if self.quantization_backend is not None:
            return self.get_base_weight()
        return self.get_base_layer().weight.data

    def _get_row_indices(self, adapter_name: str) -> Optional[torch.Tensor]:
        # only RAPA adapters select rows, PaCA adapters update all rows of the selected columns
        if adapter_name in self.paca_row_indices:
            return self.paca_row_indices[adapter_name]
        return None


class Linear(nn.Module, PacaLayer):
    # PaCA implemented in a dense layer
    def __init__(
        self,
        base_layer: nn.Module,
        adapter_name: str,
        r: int,
        paca_alpha: int,
        config: PacaConfig,
        random_seed: Optional[int] = None,
        indices: Optional[list[int]] = None,
        rapa_hidden_size: Optional[int] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        PacaLayer.__init__(self, base_layer, **kwargs)
        if self.base_layer is not self.get_base_layer():
            raise ValueError("PaCA does not support nested base layers")

        self._active_adapter = adapter_name
        self.update_layer(
            adapter_name,
            r,
            paca_alpha,
            config=config,
            random_seed=random_seed,
            indices=indices,
            rapa_hidden_size=rapa_hidden_size,
        )

    def _get_device_indices(self, adapter: str, weight: torch.Tensor) -> tuple[torch.Tensor, Any]:
        """The column indices and, for RAPA, the positions of the submatrix (see `_get_positions`) in `weight`."""
        idx = self.paca_indices[adapter].to(weight.device)
        row_idx = self._get_row_indices(adapter)
        if row_idx is not None:
            row_idx = row_idx.to(weight.device)
        return idx, _get_positions(weight, idx, row_idx)

    def _adapted_columns(self, weight: torch.Tensor, adapter: str, sign: int) -> torch.Tensor:
        idx, pos = self._get_device_indices(adapter, weight)
        delta = self.paca_delta[adapter].detach().to(weight.device)
        compute_dtype = torch.promote_types(weight.dtype, delta.dtype)
        original = _read_selected_entries(weight, idx, pos).to(compute_dtype)
        columns = original + sign * self.scaling[adapter] * delta.to(compute_dtype)
        return columns.to(weight.dtype)

    def merge(self, safe_merge: bool = False, adapter_names: Optional[list[str]] = None) -> None:
        """
        Merge the active adapter weights into the base weights

        Args:
            safe_merge (`bool`, *optional*):
                If True, the merge operation will be performed in a copy of the original weights and check for NaNs
                before merging the weights. This is useful if you want to check if the merge operation will produce
                NaNs. Defaults to `False`.
            adapter_names (`list[str]`, *optional*):
                The list of adapter names that should be merged. If None, all active adapters will be merged. Defaults
                to `None`.
        """
        adapter_names = check_adapters_to_merge(self, adapter_names)
        if not adapter_names:
            # no adapter to merge
            return

        with torch.no_grad():
            for active_adapter in adapter_names:
                if active_adapter not in self.paca_delta.keys():
                    continue
                base_weight = self.get_base_weight()
                if safe_merge:
                    # Note that safe_merge will be slower than the normal merge because of the copy operation.
                    base_weight = base_weight.clone()
                columns = self._adapted_columns(base_weight, active_adapter, sign=1)
                if safe_merge and not torch.isfinite(columns).all():
                    raise ValueError(
                        f"NaNs detected in the merged weights. The adapter {active_adapter} seems to be broken"
                    )
                _write_selected_entries(base_weight, *self._get_device_indices(active_adapter, base_weight), columns)
                self.set_base_weight(base_weight)
                self.merged_adapters.append(active_adapter)

    def unmerge(self) -> None:
        """
        This method unmerges all merged adapter layers from the base weights.
        """
        if not self.merged:
            warnings.warn("Already unmerged. Nothing to do.")
            return

        with torch.no_grad():
            while len(self.merged_adapters) > 0:
                active_adapter = self.merged_adapters.pop()
                if active_adapter not in self.paca_delta.keys():
                    continue
                base_weight = self.get_base_weight()
                columns = self._adapted_columns(base_weight, active_adapter, sign=-1)
                _write_selected_entries(base_weight, *self._get_device_indices(active_adapter, base_weight), columns)
                self.set_base_weight(base_weight)

    def get_delta_weight(self, adapter: str) -> torch.Tensor:
        """
        Compute the delta weight for the given adapter. It is non-zero only in the `r` selected columns, i.e. its rank
        is at most `r`. With RAPA, it is non-zero only in the selected submatrix, so its rank is at most the smaller
        number of selected rows and columns.

        Args:
            adapter (str):
                The name of the adapter for which the delta weight should be computed.
        """
        delta = self.paca_delta[adapter]
        delta_weight = torch.zeros(self.out_features, self.in_features, device=delta.device, dtype=delta.dtype)
        idx, pos = self._get_device_indices(adapter, delta_weight)
        _write_selected_entries(delta_weight, idx, pos, delta * self.scaling[adapter])
        return delta_weight

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        active_adapters = [a for a in self.active_adapters if a in self.paca_delta.keys()]
        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            result = self.base_layer(x, *args, **kwargs)
        elif self.merged or not active_adapters:
            result = self.base_layer(x, *args, **kwargs)
        else:
            _warn_once_about_module_hooks(self)
            indices = tuple(self.paca_indices[a] for a in active_adapters)
            row_indices = tuple(self._get_row_indices(a) for a in active_adapters)
            scalings = tuple(self.scaling[a] for a in active_adapters)
            deltas = [self.paca_delta[a] for a in active_adapters]
            bias = self.get_base_layer().bias
            if self.quantization_backend is None and torch.compiler.is_compiling():
                # Under torch.compile, use opaque custom ops so that the in-place column swap is not functionalized
                # into a copy of the full weight (see _ops.py).
                if torch.is_autocast_enabled(x.device.type):
                    x = x.to(torch.get_autocast_dtype(x.device.type))
                result = torch.ops.peft.paca_linear_forward(
                    x,
                    self.get_base_layer().weight,
                    bias,
                    list(indices),
                    [float(s) for s in scalings],
                    deltas,
                    list(row_indices),
                )[0]
            else:
                result = _PacaLinearFunction.apply(x, bias, self, indices, row_indices, scalings, *deltas)
        return result

    def supports_lora_conversion(self, adapter_name: str = "default") -> bool:
        # the delta weight is non-zero in r columns (or, with RAPA, in a submatrix) only, so a LoRA adapter of rank r
        # (or the smaller side of the submatrix) represents it exactly
        return True

    def _get_additive_delta(self, adapter_name: str = "default") -> torch.Tensor:
        # PaCA is additive: W' = W + Delta, so the additive delta is just the delta weight. It already has the dtype of
        # the adapter weights (`paca_delta`), which is the dtype the converted LoRA adapter will use.
        return self.get_delta_weight(adapter_name)

    def __repr__(self) -> str:
        rep = super().__repr__()
        return "paca." + rep

    def extra_repr(self) -> str:
        return quantization_extra_repr(self)
