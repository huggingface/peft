import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch
from torch import nn


def _load_ia3_layer():
    root = Path(__file__).resolve().parents[1]
    fake_peft = types.ModuleType("peft")
    fake_peft.__path__ = [str(root / "src" / "peft")]
    fake_tuners = types.ModuleType("peft.tuners")
    fake_tuners.__path__ = [str(root / "src" / "peft" / "tuners")]
    fake_ia3 = types.ModuleType("peft.tuners.ia3")
    fake_ia3.__path__ = [str(root / "src" / "peft" / "tuners" / "ia3")]
    fake_ia3_cfg = types.ModuleType("peft.tuners.ia3.config")

    class _IA3Config:
        def __init__(self, init_ia3_weights=True, fan_in_fan_out=False, inference_mode=False):
            self.init_ia3_weights = init_ia3_weights
            self.fan_in_fan_out = fan_in_fan_out
            self.inference_mode = inference_mode

    fake_ia3_cfg.IA3Config = _IA3Config

    fake_tuner_utils = types.ModuleType("peft.tuners.tuners_utils")

    class _BaseTunerLayer:
        def get_base_layer(self):
            return self.base_layer

        def _move_adapter_to_device_of_base_layer(self, adapter_name):
            pass

        @property
        def active_adapters(self):
            return list(self.ia3_l.keys())

        def set_adapter(self, adapter_names, inference_mode=False):
            pass

    fake_tuner_utils.BaseTunerLayer = _BaseTunerLayer
    fake_tuner_utils.check_adapters_to_merge = lambda layer, adapters: (
        list(layer.active_adapters) if adapters is None else list(adapters)
    )
    fake_utils = types.ModuleType("peft.utils")
    fake_utils.transpose = lambda w, fan_in_fan_out: w.T if fan_in_fan_out else w

    fake_tf = types.ModuleType("transformers")
    fake_tf.__version__ = "5.0.0"
    fake_tf_pu = types.ModuleType("transformers.pytorch_utils")
    fake_tf_pu.Conv1D = nn.Linear

    sys.modules["peft"] = fake_peft
    sys.modules["peft.tuners"] = fake_tuners
    sys.modules["peft.tuners.ia3"] = fake_ia3
    sys.modules["peft.tuners.ia3.config"] = fake_ia3_cfg
    sys.modules["peft.tuners.tuners_utils"] = fake_tuner_utils
    sys.modules["peft.utils"] = fake_utils
    sys.modules["transformers"] = fake_tf
    sys.modules["transformers.pytorch_utils"] = fake_tf_pu

    spec = importlib.util.spec_from_file_location(
        "peft.tuners.ia3.layer",
        root / "src" / "peft" / "tuners" / "ia3" / "layer.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, _IA3Config


def test_ia3_linear_safe_merge_rejects_fp16_weight_overflow():
    mod, cfg_cls = _load_ia3_layer()
    base = nn.Linear(2, 2, bias=False).half()
    nn.init.constant_(base.weight, 40000.0)
    layer = mod.Linear(base, "default", config=cfg_cls(), is_feedforward=False)
    with torch.no_grad():
        layer.ia3_l["default"].fill_(2.0)

    with pytest.raises(ValueError, match="NaNs detected in the merged weights"):
        layer.merge(safe_merge=True)
    assert torch.isfinite(base.weight).all()


def test_ia3_conv2d_safe_merge_rejects_fp16_weight_and_bias_overflow():
    mod, cfg_cls = _load_ia3_layer()
    base = nn.Conv2d(2, 2, kernel_size=1, bias=True).half()
    nn.init.constant_(base.weight, 1.0)
    nn.init.constant_(base.bias, 40000.0)
    layer = mod.Conv2d(base, "default", config=cfg_cls(), is_feedforward=False)
    with torch.no_grad():
        layer.ia3_l["default"].fill_(2.0)

    with pytest.raises(ValueError, match="NaNs detected in the merged bias"):
        layer.merge(safe_merge=True)
    assert torch.isfinite(base.weight).all()
    assert torch.isfinite(base.bias).all()
