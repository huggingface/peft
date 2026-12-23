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
"""Column (or, for RAPA, submatrix) swap, matmul and restore of PaCA as opaque custom ops for `torch.compile`.

The eager implementation writes the adapted columns into the base weight in place. Under `torch.compile`, in-place
writes to a graph input are functionalized, i.e. every layer gets an out-of-place copy of its full weight, which costs
memory and time. The ops below restore the columns before they return, so from the outside they do not mutate their
inputs; registering them as custom ops keeps the compiler from looking inside and copying the weight.

The op schemas are given explicitly: inferring them from the annotations requires `typing.List` instead of `list` on
PyTorch < 2.7, and the failure would happen when importing PEFT.
"""

from typing import Optional

import torch
import torch.nn.functional as F

from .layer import _get_positions, _mm_to_dtype, _restore_columns, _swap_in_columns, _swap_in_saved_columns


def _grad_dtype(dtype):
    # half precision gradients of the adapter are returned in fp32, other dtypes are kept
    return torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype


@torch.library.custom_op(
    "peft::paca_linear_forward",
    mutates_args=(),
    schema=(
        "(Tensor x, Tensor weight, Tensor? bias, Tensor[] indices, float[] scalings, Tensor[] deltas, "
        "Tensor?[]? row_indices=None) -> Tensor[]"
    ),
)
def paca_linear_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    indices: list[torch.Tensor],
    scalings: list[float],
    deltas: list[torch.Tensor],
    row_indices: Optional[list[Optional[torch.Tensor]]] = None,
) -> list[torch.Tensor]:
    """Returns [output, *x_parts, *original_columns, *adapted_columns].

    `row_indices` holds the selected rows of each RAPA adapter, or `None` for PaCA adapters, which adapt all rows.
    """
    row_indices = _get_row_indices(row_indices, indices)
    # Write through .data, like the eager path (PacaLayer._get_weight_for_matmul): swapping the columns in and out must
    # not bump the autograd version counter of the weight, which is saved for the backward pass. Otherwise, e.g. a loss
    # summed over two forward passes fails in backward.
    w = weight.data if weight.dtype == x.dtype else weight.to(x.dtype)
    with torch.no_grad():
        positions = [_get_positions(w, idx, row_idx) for idx, row_idx in zip(indices, row_indices)]
        originals, adapted = _swap_in_columns(w, indices, positions, scalings, deltas)
        try:
            result = F.linear(x, w, None if bias is None else bias.to(x.dtype))
        finally:
            # see _PacaLinearFunction.forward
            _restore_columns(w, indices, positions, originals)
        x_parts = [x.index_select(-1, idx) for idx in indices]
    return [result, *x_parts, *originals, *adapted]


# Registered by op name rather than through the op object, so that importing works with the mocked torch that is
# used to build the docs (there, custom_op returns the plain function).
@torch.library.register_fake("peft::paca_linear_forward")
def _(x, weight, bias, indices, scalings, deltas, row_indices=None):
    lead = x.shape[:-1]
    out = [x.new_empty((*lead, weight.shape[0]))]
    out += [x.new_empty((*lead, idx.shape[0])) for idx in indices]
    cols = [x.new_empty(delta.shape) for delta in deltas]
    return out + cols + [c.new_empty(c.shape) for c in cols]


@torch.library.custom_op(
    "peft::paca_linear_backward",
    mutates_args=(),
    schema=(
        "(Tensor grad_output, Tensor weight, Tensor[] indices, Tensor?[] row_indices, float[] scalings, Tensor[] x_parts, "
        "Tensor[] originals, Tensor[] adapted, bool need_grad_x) -> Tensor[]"
    ),
)
def paca_linear_backward(
    grad_output: torch.Tensor,
    weight: torch.Tensor,
    indices: list[torch.Tensor],
    row_indices: list[Optional[torch.Tensor]],
    scalings: list[float],
    x_parts: list[torch.Tensor],
    originals: list[torch.Tensor],
    adapted: list[torch.Tensor],
    need_grad_x: bool,
) -> list[torch.Tensor]:
    """Returns [grad_x, *grad_deltas]; grad_x is empty if not needed, half precision grad_deltas come as fp32."""
    with torch.no_grad():
        if need_grad_x:
            # see paca_linear_forward
            w = weight.data if weight.dtype == grad_output.dtype else weight.to(grad_output.dtype)
            positions = [_get_positions(w, idx, row_idx) for idx, row_idx in zip(indices, row_indices)]
            _swap_in_saved_columns(w, indices, positions, originals, adapted)
            try:
                grad_x = grad_output.matmul(w)
            finally:
                # see _PacaLinearFunction.forward
                _restore_columns(w, indices, positions, originals)
        else:
            grad_x = grad_output.new_empty(0)
        g2 = grad_output.reshape(-1, grad_output.shape[-1])
        grad_deltas = []
        for x_part, row_idx, scaling in zip(x_parts, row_indices, scalings):
            grad_rows = g2 if row_idx is None else g2.index_select(1, row_idx)
            x_part_2d = x_part.reshape(-1, x_part.shape[-1]).to(g2.dtype)
            grad = _mm_to_dtype(grad_rows.t(), x_part_2d, _grad_dtype(g2.dtype))
            grad_deltas.append(grad.mul_(scaling))
    return [grad_x, *grad_deltas]


@torch.library.register_fake("peft::paca_linear_backward")
def _(grad_output, weight, indices, row_indices, scalings, x_parts, originals, adapted, need_grad_x):
    if need_grad_x:
        grad_x = grad_output.new_empty((*grad_output.shape[:-1], weight.shape[1]))
    else:
        grad_x = grad_output.new_empty(0)
    return [grad_x] + [grad_output.new_empty(orig.shape, dtype=_grad_dtype(grad_output.dtype)) for orig in originals]


def _get_row_indices(row_indices, indices):
    # no row indices means that all adapters are PaCA adapters
    if row_indices is None:
        return [None] * len(indices)
    return list(row_indices)


def _setup_context(ctx, inputs, output):
    x, weight, bias, indices, scalings, deltas, row_indices = inputs
    # The structure of the returned gradients must match the passed arguments: row_indices is only an argument if it
    # was passed, and a list that does not only contain tensors is a single leaf.
    if row_indices is None:
        ctx.grad_row_indices = ()
    elif all(isinstance(row_idx, torch.Tensor) for row_idx in row_indices):
        ctx.grad_row_indices = ([None] * len(row_indices),)
    else:
        ctx.grad_row_indices = (None,)
    row_indices = _get_row_indices(row_indices, indices)
    n = len(indices)
    ctx.n = n
    ctx.scalings = list(scalings)
    ctx.x_dtype = x.dtype
    ctx.delta_dtypes = [d.dtype for d in deltas]
    ctx.has_bias = bias is not None
    # save_for_backward does not accept None, so only the row indices of the RAPA adapters are saved
    ctx.rapa_adapters = [row_idx is not None for row_idx in row_indices]
    rows = [row_idx for row_idx in row_indices if row_idx is not None]
    ctx.save_for_backward(weight, *indices, *rows, *output[1:])


def _backward(ctx, grads):
    n = ctx.n
    m = sum(ctx.rapa_adapters)
    saved = ctx.saved_tensors
    weight, indices, rows, rest = saved[0], list(saved[1 : 1 + n]), iter(saved[1 + n : 1 + n + m]), saved[1 + n + m :]
    row_indices = [next(rows) if is_rapa else None for is_rapa in ctx.rapa_adapters]
    x_parts, originals, adapted = list(rest[:n]), list(rest[n : 2 * n]), list(rest[2 * n :])
    grad_output = grads[0]
    need_grad_x = ctx.needs_input_grad[0]
    res = paca_linear_backward(
        grad_output, weight, indices, row_indices, ctx.scalings, x_parts, originals, adapted, need_grad_x
    )
    grad_x = res[0].to(ctx.x_dtype) if need_grad_x else None
    grad_bias = None
    if ctx.has_bias and ctx.needs_input_grad[2]:
        grad_bias = grad_output.reshape(-1, grad_output.shape[-1]).sum(0)
    grad_deltas = [g.to(dt) for g, dt in zip(res[1:], ctx.delta_dtypes)]
    # the structure of the returned gradients must match the inputs, including the lists
    return (grad_x, None, grad_bias, [None] * n, None, grad_deltas, *ctx.grad_row_indices)


torch.library.register_autograd("peft::paca_linear_forward", _backward, setup_context=_setup_context)
