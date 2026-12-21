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

import copy
import os

import pytest
import torch
from torch import nn
from torch.library import opcheck

from peft import PacaConfig, PeftModel, get_peft_model
from peft.tuners.paca import layer as paca_layer_module
from peft.tuners.paca.layer import Linear as PacaLinear
from peft.utils import infer_device


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin0 = nn.Linear(16, 32)
        self.relu = nn.ReLU()
        self.lin1 = nn.Linear(32, 8)

    def forward(self, x):
        return self.lin1(self.relu(self.lin0(x)))


def _paca_layers(model):
    return [module for module in model.modules() if isinstance(module, PacaLinear)]


class TestPaca:
    torch_device = infer_device()

    @pytest.fixture
    def mlp(self):
        torch.manual_seed(0)
        return MLP().to(self.torch_device)

    @pytest.mark.parametrize("use_rapa", [False, True])
    def test_gradcheck(self, use_rapa):
        if self.torch_device == "mps":
            pytest.skip("MPS does not support float64")
        torch.manual_seed(0)
        model = MLP().to(self.torch_device).double()
        config = PacaConfig(r=3, target_modules=["lin0"], init_weights=False, random_seed=0, use_rapa=use_rapa)
        model = get_peft_model(model, config)
        layer = model.base_model.model.lin0
        x = torch.randn(4, 16, device=self.torch_device, dtype=torch.double, requires_grad=True)
        assert torch.autograd.gradcheck(lambda inp: layer(inp), (x,))

    @pytest.mark.parametrize("use_rapa", [False, True])
    def test_base_weight_is_restored_after_training_step(self, mlp, use_rapa):
        base_weights = {name: module.weight.detach().clone() for name, module in mlp.named_children() if "lin" in name}
        x = torch.randn(8, 16, device=self.torch_device)
        with torch.no_grad():
            base_output = mlp(x)
        config = PacaConfig(r=4, target_modules=["lin0", "lin1"], random_seed=0, use_rapa=use_rapa)
        model = get_peft_model(mlp, config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

        for _ in range(3):
            optimizer.zero_grad()
            model(x).sum().backward()
            optimizer.step()

        for name, weight in base_weights.items():
            assert torch.equal(getattr(model.base_model.model, name).get_base_layer().weight, weight)
        # sanity check: the adapter was actually trained
        assert not torch.allclose(model(x), base_output)

    @pytest.mark.parametrize("use_rapa", [False, True])
    def test_only_selected_input_channels_are_saved_for_backward(self, use_rapa):
        # The activation memory saving of PaCA: instead of the full input, only the `r` input channels that correspond
        # to the trainable columns are kept for the backward pass. The same holds for RAPA.
        in_features, out_features, r = 64, 48, 4
        base_layer = nn.Linear(in_features, out_features).to(self.torch_device)
        base_layer.requires_grad_(False)
        config = PacaConfig(r=r, paca_alpha=r, init_weights=False, use_rapa=use_rapa)
        layer = PacaLinear(base_layer, "default", r, r, config=config, random_seed=0, rapa_hidden_size=in_features)
        x = torch.randn(2, 7, in_features, device=self.torch_device, requires_grad=True)

        saved_shapes = []

        def pack(tensor):
            saved_shapes.append(tuple(tensor.shape))
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            layer(x)

        assert (2, 7, r) in saved_shapes
        assert all(shape[-1] != in_features for shape in saved_shapes), saved_shapes

    def test_rapa_keeps_no_submatrix_sized_positions_for_backward(self):
        # The positions of the RAPA submatrix in the flattened weight are an int64 tensor with as many elements as the
        # submatrix, i.e. 8 bytes per trainable parameter. They are recomputed in backward from the row and column
        # indices instead of being kept from forward.
        in_features, out_features, r = 64, 48, 8
        base_layer = nn.Linear(in_features, out_features).to(self.torch_device)
        base_layer.requires_grad_(False)
        config = PacaConfig(r=r, paca_alpha=r, init_weights=False, use_rapa=True)
        layer = PacaLinear(base_layer, "default", r, r, config=config, random_seed=0, rapa_hidden_size=in_features)
        x = torch.randn(2, 7, in_features, device=self.torch_device)

        output = layer(x)
        kept = []
        for value in vars(output.grad_fn).values():
            kept.extend(value if isinstance(value, (list, tuple)) else [value])
        kept_indices = [t for t in kept if isinstance(t, torch.Tensor) and t.dtype == torch.int64]

        assert kept_indices  # the row and column indices
        num_trainable = layer.paca_delta["default"].numel()
        assert all(t.numel() < num_trainable for t in kept_indices), [t.shape for t in kept_indices]
        output.sum().backward()
        assert layer.paca_delta["default"].grad is not None

    @pytest.mark.parametrize("contiguous_weight", [True, False])
    @pytest.mark.parametrize("custom_op", [False, True])
    @pytest.mark.parametrize("use_rapa", [False, True])
    def test_works_with_deterministic_algorithms(self, use_rapa, custom_op, contiguous_weight):
        # torch.use_deterministic_algorithms(True) (e.g. set by full_determinism in transformers) raises for operations
        # without a deterministic implementation. This runs on CPU, because matmuls on CUDA additionally require the
        # CUBLAS_WORKSPACE_CONFIG environment variable in this mode. In this mode, RAPA writes into the flattened weight,
        # or with 2d indexing if the weight is not contiguous.
        torch.manual_seed(0)
        base = MLP()
        if not contiguous_weight:
            base.lin0.weight = nn.Parameter(base.lin0.weight.detach().t().contiguous().t())
            assert not base.lin0.weight.is_contiguous()
        config = PacaConfig(r=4, target_modules=["lin0"], init_weights=False, random_seed=0, use_rapa=use_rapa)
        model = get_peft_model(base, config)
        layer = model.base_model.model.lin0
        x = torch.randn(3, 16)
        base_weight = layer.get_base_layer().weight.detach().clone()
        with torch.no_grad():
            expected = layer(x)
        original_state = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            if custom_op:
                out = torch.ops.peft.paca_linear_forward(
                    x,
                    layer.get_base_layer().weight,
                    layer.get_base_layer().bias,
                    [layer.paca_indices["default"]],
                    [float(layer.scaling["default"])],
                    [layer.paca_delta["default"]],
                    [layer._get_row_indices("default")],
                )[0]
            else:
                out = layer(x)
            out.sum().backward()
            assert layer.paca_delta["default"].grad is not None
            layer.get_delta_weight("default")
            with torch.no_grad():
                output = model(x)
                model.base_model.merge_adapter()
                output_merged = model(x)
                model.base_model.unmerge_adapter()
        finally:
            torch.use_deterministic_algorithms(original_state)
        torch.testing.assert_close(out.detach(), expected)
        torch.testing.assert_close(output_merged, output)
        torch.testing.assert_close(layer.get_base_layer().weight, base_weight)

    @pytest.mark.parametrize("in_backward", [False, True])
    @pytest.mark.parametrize("custom_op", [False, True])
    def test_base_weight_is_restored_if_swapping_in_an_adapter_fails(self, custom_op, in_backward, monkeypatch):
        # The adapters are swapped into the base weight one after the other, in forward and again in backward. If a
        # later one fails (e.g. with an out-of-memory error, which can happen again when retried), the weights written
        # by the earlier ones must be restored.
        torch.manual_seed(0)
        config0 = PacaConfig(r=4, target_modules=["lin0"], init_weights=False, random_seed=0)
        config1 = PacaConfig(r=4, target_modules=["lin0"], init_weights=False, random_seed=0, use_rapa=True)
        model = get_peft_model(MLP().to(self.torch_device), config0, adapter_name="paca")
        model.add_adapter("rapa", config1)
        names = ["paca", "rapa"]
        model.base_model.set_adapter(names)
        layer = model.base_model.model.lin0
        base_weight = layer.get_base_layer().weight.detach().clone()
        x = torch.randn(3, 16, device=self.torch_device, requires_grad=True)

        def forward():
            if custom_op:
                return torch.ops.peft.paca_linear_forward(
                    x,
                    layer.get_base_layer().weight,
                    layer.get_base_layer().bias,
                    [layer.paca_indices[name] for name in names],
                    [float(layer.scaling[name]) for name in names],
                    [layer.paca_delta[name] for name in names],
                    [None, layer.paca_row_indices["rapa"]],
                )[0]
            return layer(x)

        if in_backward:
            out = forward()
            # make every write of the RAPA adapter (the second one) into the base weight in backward fail
            write = paca_layer_module._write_selected_entries

            def failing_write(weight, idx, pos, values):
                if pos is not None:
                    raise RuntimeError("injected error")
                write(weight, idx, pos, values)

            monkeypatch.setattr(paca_layer_module, "_write_selected_entries", failing_write)
            with pytest.raises(RuntimeError, match="injected error"):
                out.sum().backward()
        else:
            # a delta with the wrong shape makes swapping in the second adapter fail
            layer.paca_delta["rapa"] = nn.Parameter(torch.zeros(3, 2, 1, device=self.torch_device))
            with pytest.raises(RuntimeError):
                forward()
        assert torch.equal(layer.get_base_layer().weight, base_weight)

    @pytest.mark.parametrize("custom_op", [False, True])
    def test_overlapping_adapters_forward_and_gradients_match_reference(self, custom_op):
        if self.torch_device == "mps":
            pytest.skip("MPS does not support float64")
        torch.manual_seed(0)
        # two adapters on lin0 whose selected columns overlap (3 and 5), with different scalings (2.0, 0.5)
        config0 = PacaConfig(
            r=4, target_modules=["lin0"], init_weights=False, paca_indices_pattern={"lin0": [1, 3, 5, 7]}
        )
        config1 = PacaConfig(
            r=4,
            paca_alpha=2,
            target_modules=["lin0"],
            init_weights=False,
            paca_indices_pattern={"lin0": [3, 5, 9, 11]},
        )
        model = get_peft_model(MLP().to(self.torch_device).double(), config0, adapter_name="adapter0")
        model.add_adapter("adapter1", config1)
        model.base_model.set_adapter(["adapter0", "adapter1"])
        layer = model.base_model.model.lin0
        base_weight = layer.get_base_layer().weight.detach().clone()
        x = torch.randn(3, 5, 16, device=self.torch_device, dtype=torch.double, requires_grad=True)
        grad_output = torch.randn(3, 5, 32, device=self.torch_device, dtype=torch.double)

        if custom_op:
            # the custom op that replaces _PacaLinearFunction under torch.compile, called directly
            names = ["adapter0", "adapter1"]
            out = torch.ops.peft.paca_linear_forward(
                x,
                layer.get_base_layer().weight,
                layer.get_base_layer().bias,
                [layer.paca_indices[name] for name in names],
                [float(layer.scaling[name]) for name in names],
                [layer.paca_delta[name] for name in names],
            )[0]
        else:
            out = layer(x)
        out.backward(grad_output)
        grads = [x.grad.clone(), layer.paca_delta["adapter0"].grad.clone(), layer.paca_delta["adapter1"].grad.clone()]
        assert torch.equal(layer.get_base_layer().weight, base_weight)

        # reference: both updates are added to the overlapping columns
        x.grad = None
        layer.paca_delta["adapter0"].grad = layer.paca_delta["adapter1"].grad = None
        weight = base_weight
        for name in ["adapter0", "adapter1"]:
            weight = weight.index_add(1, layer.paca_indices[name], layer.scaling[name] * layer.paca_delta[name])
        out_ref = nn.functional.linear(x, weight, layer.get_base_layer().bias)
        out_ref.backward(grad_output)

        torch.testing.assert_close(out, out_ref)
        for grad, grad_ref in zip(
            grads, [x.grad, layer.paca_delta["adapter0"].grad, layer.paca_delta["adapter1"].grad]
        ):
            torch.testing.assert_close(grad, grad_ref)

    @pytest.mark.parametrize("custom_op", [False, True])
    def test_rapa_and_paca_adapters_forward_and_gradients_match_reference(self, custom_op):
        if self.torch_device == "mps":
            pytest.skip("MPS does not support float64")
        torch.manual_seed(0)
        # a RAPA adapter (submatrix of 8 x 4) and a PaCA adapter (4 columns) on lin0, their selections overlap
        config0 = PacaConfig(r=4, target_modules=["lin0"], init_weights=False, use_rapa=True, random_seed=0)
        # with random_seed=0, RAPA selects the columns 6, 9, 10 and 12
        config1 = PacaConfig(
            r=4,
            paca_alpha=2,
            target_modules=["lin0"],
            init_weights=False,
            paca_indices_pattern={"lin0": [0, 6, 9, 15]},
        )
        model = get_peft_model(MLP().to(self.torch_device).double(), config0, adapter_name="rapa")
        model.add_adapter("paca", config1)
        names = ["rapa", "paca"]
        model.base_model.set_adapter(names)
        layer = model.base_model.model.lin0
        assert layer.paca_delta["rapa"].shape == (8, 4)
        assert layer.paca_indices["rapa"].tolist() == [6, 9, 10, 12]
        base_weight = layer.get_base_layer().weight.detach().clone()
        x = torch.randn(3, 5, 16, device=self.torch_device, dtype=torch.double, requires_grad=True)
        grad_output = torch.randn(3, 5, 32, device=self.torch_device, dtype=torch.double)

        if custom_op:
            out = torch.ops.peft.paca_linear_forward(
                x,
                layer.get_base_layer().weight,
                layer.get_base_layer().bias,
                [layer.paca_indices[name] for name in names],
                [float(layer.scaling[name]) for name in names],
                [layer.paca_delta[name] for name in names],
                [layer.paca_row_indices["rapa"], None],
            )[0]
        else:
            out = layer(x)
        out.backward(grad_output)
        grads = [x.grad.clone()] + [layer.paca_delta[name].grad.clone() for name in names]
        assert torch.equal(layer.get_base_layer().weight, base_weight)

        # reference: the RAPA update is added to the selected submatrix, the PaCA update to the selected columns
        x.grad = None
        for name in names:
            layer.paca_delta[name].grad = None
        rows, cols = layer.paca_row_indices["rapa"], layer.paca_indices["rapa"]
        weight = base_weight.index_put(
            (rows.unsqueeze(1), cols.unsqueeze(0)), layer.scaling["rapa"] * layer.paca_delta["rapa"], accumulate=True
        )
        weight = weight.index_add(1, layer.paca_indices["paca"], layer.scaling["paca"] * layer.paca_delta["paca"])
        out_ref = nn.functional.linear(x, weight, layer.get_base_layer().bias)
        out_ref.backward(grad_output)

        torch.testing.assert_close(out, out_ref)
        for grad, grad_ref in zip(grads, [x.grad] + [layer.paca_delta[name].grad for name in names]):
            torch.testing.assert_close(grad, grad_ref)

    def test_rapa_save_and_load_restores_selected_indices(self, mlp, tmp_path):
        config = PacaConfig(r=4, target_modules=["lin0", "lin1"], init_weights=False, use_rapa=True, random_seed=0)
        model = get_peft_model(copy.deepcopy(mlp), config)
        layer = model.base_model.model.lin0
        # change the selection so that it can't be recovered from the seed, only from the checkpoint
        layer.paca_row_indices["default"] = torch.arange(8, device=self.torch_device)
        x = torch.randn(5, 16, device=self.torch_device)
        with torch.no_grad():
            output = model(x)
        model.save_pretrained(tmp_path)

        loaded = PeftModel.from_pretrained(copy.deepcopy(mlp), tmp_path)
        loaded_layer = loaded.base_model.model.lin0
        assert loaded_layer.paca_row_indices["default"].tolist() == list(range(8))
        assert torch.equal(loaded_layer.paca_indices["default"], layer.paca_indices["default"])
        with torch.no_grad():
            torch.testing.assert_close(loaded(x), output)

    def test_rapa_save_and_load_next_to_modules_to_save_of_another_adapter(self, mlp, tmp_path):
        # lin1 is wrapped because of the modules_to_save of the first adapter. Adapter layers inside the wrapper would not
        # be saved, so the RAPA adapter excludes lin1 and the modules inside the wrapper.
        model = get_peft_model(
            copy.deepcopy(mlp), PacaConfig(r=4, target_modules=["lin0"], modules_to_save=["lin1"], random_seed=0)
        )
        config = PacaConfig(
            r=4,
            target_modules="all-linear",
            exclude_modules=r"lin1(\..*)?",
            init_weights=False,
            use_rapa=True,
            random_seed=0,
        )
        model.add_adapter("rapa", config)
        model.set_adapter("rapa")
        x = torch.randn(5, 16, device=self.torch_device)
        with torch.no_grad():
            output = model(x)
        model.save_pretrained(tmp_path, selected_adapters=["rapa"])

        loaded = PeftModel.from_pretrained(copy.deepcopy(mlp), tmp_path / "rapa")
        with torch.no_grad():
            torch.testing.assert_close(loaded(x), output)
        layer, loaded_layer = model.base_model.model.lin0, loaded.base_model.model.lin0
        assert torch.equal(loaded_layer.paca_row_indices["default"], layer.paca_row_indices["rapa"])
        assert torch.equal(loaded_layer.paca_indices["default"], layer.paca_indices["rapa"])

    @pytest.mark.parametrize("use_rapa", [False, True])
    def test_autocast_bf16(self, mlp, use_rapa):
        config = PacaConfig(r=4, target_modules=["lin0", "lin1"], init_weights=False, use_rapa=use_rapa)
        model = get_peft_model(mlp, config)
        x = torch.randn(5, 16, device=self.torch_device)
        with torch.autocast(torch.device(self.torch_device).type, dtype=torch.bfloat16):
            out = model(x)
        assert out.dtype == torch.bfloat16
        out.float().sum().backward()
        for layer in _paca_layers(model):
            grad = layer.paca_delta["default"].grad
            assert grad is not None
            assert grad.dtype == layer.paca_delta["default"].dtype == torch.float32

    def test_compile_ops_opcheck(self):
        torch.manual_seed(0)
        x = torch.randn(3, 5, 16, device=self.torch_device, requires_grad=True)
        weight = torch.randn(8, 16, device=self.torch_device)
        bias = torch.randn(8, device=self.torch_device)
        delta = torch.randn(8, 4, device=self.torch_device, requires_grad=True)
        idx = torch.tensor([1, 3, 7, 12], device=self.torch_device)
        # an input that does not require grad (e.g. the first adapted layer): the backward op skips the input gradient
        opcheck(torch.ops.peft.paca_linear_forward.default, (x.detach(), weight, bias, [idx], [2.0], [delta]))
        # several adapters whose selected columns overlap
        delta2 = torch.randn(8, 3, device=self.torch_device, requires_grad=True)
        idx2 = torch.tensor([3, 7, 9], device=self.torch_device)
        opcheck(
            torch.ops.peft.paca_linear_forward.default, (x, weight, bias, [idx, idx2], [2.0, 0.5], [delta, delta2])
        )
        # a RAPA adapter, which only adapts the selected rows of the selected columns, next to a PaCA adapter
        delta_rapa = torch.randn(3, 4, device=self.torch_device, requires_grad=True)
        rows = torch.tensor([0, 2, 5], device=self.torch_device)
        opcheck(torch.ops.peft.paca_linear_forward.default, (x, weight, bias, [idx], [2.0], [delta_rapa], [rows]))
        opcheck(
            torch.ops.peft.paca_linear_forward.default,
            (x, weight, bias, [idx, idx2], [2.0, 0.5], [delta_rapa, delta2], [rows, None]),
        )

    def test_compile_ops_several_forwards_before_backward(self):
        # The custom op swaps the columns in and out of the weight, which is saved for the backward pass. This must not
        # bump the autograd version counter of the weight, otherwise a loss summed over two forward passes fails.
        torch.manual_seed(0)
        weight = torch.randn(8, 16, device=self.torch_device)
        delta = torch.randn(8, 4, device=self.torch_device, requires_grad=True)
        idx = torch.tensor([1, 3, 7, 12], device=self.torch_device)
        xs = [torch.randn(3, 16, device=self.torch_device, requires_grad=True) for _ in range(2)]

        outs = [torch.ops.peft.paca_linear_forward(x, weight, None, [idx], [2.0], [delta])[0] for x in xs]
        (outs[0].sum() + outs[1].sum()).backward()
        grad = delta.grad.clone()

        delta.grad = None
        for x in xs:
            torch.ops.peft.paca_linear_forward(x, weight, None, [idx], [2.0], [delta])[0].sum().backward()
        torch.testing.assert_close(grad, delta.grad)

    @pytest.mark.skipif(
        os.environ.get("PEFT_DEBUG_WITH_TORCH_COMPILE") != "1", reason="slow torch.compile tests are opt-in"
    )
    @pytest.mark.parametrize("use_rapa", [False, True])
    def test_torch_compile_matches_eager(self, use_rapa):
        torch.manual_seed(0)
        base = MLP().to(self.torch_device)
        config = PacaConfig(r=4, target_modules=["lin0", "lin1"], init_weights=False, random_seed=0, use_rapa=use_rapa)
        eager = get_peft_model(copy.deepcopy(base), config)
        compiled = get_peft_model(copy.deepcopy(base), config)
        compiled.load_state_dict(eager.state_dict())
        x = torch.randn(6, 16, device=self.torch_device, requires_grad=True)

        out_eager = eager(x)
        out_eager.sum().backward()
        torch._dynamo.reset()
        out_compiled = torch.compile(compiled)(x)
        out_compiled.sum().backward()

        torch.testing.assert_close(out_compiled, out_eager, atol=1e-5, rtol=1e-5)
        for (name, p_e), (_, p_c) in zip(eager.named_parameters(), compiled.named_parameters()):
            if p_e.requires_grad:
                torch.testing.assert_close(p_c.grad, p_e.grad, atol=1e-5, rtol=1e-5)
            else:
                # the base weights are left unchanged by the compiled forward and backward
                assert torch.equal(p_c, p_e), name
