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

from peft.utils import register_peft_method

from .config import ExemplaryConfig
from .layer import Conv1d, Conv2d, Conv3d, Embedding, ExemplaryLayer, Linear
from .model import ExemplaryModel


__all__ = ["Conv1d", "Conv2d", "Conv3d", "Embedding", "ExemplaryConfig", "ExemplaryLayer", "ExemplaryModel", "Linear"]

register_peft_method(
    name="exemplary",
    config_cls=ExemplaryConfig,
    model_cls=ExemplaryModel,
    prefix="exemplary_",
)
