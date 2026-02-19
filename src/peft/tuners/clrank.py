# coding=utf-8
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
import math
import re
import warnings
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import List, Optional, Union
from copy import deepcopy
import torch
import torch.nn as nn
import torch.nn.functional as F
from deepspeed.utils import safe_set_full_fp32_param, safe_set_local_fp32_param, safe_set_full_optimizer_state, safe_get_full_fp32_param, safe_get_full_optimizer_state
import torch.distributed as dist
# from deepspeed.utils import safe_set_local_fp32_param
from transformers.pytorch_utils import Conv1D
from typing import Dict
from ..import_utils import is_bnb_available
from ..utils import (
    TRANSFORMERS_MODELS_TO_CLRANK_TARGET_MODULES_MAPPING,
    ModulesToSaveWrapper,
    PeftConfig,
    PeftType,
    _freeze_adapter,
    _get_submodules,
    transpose,
)
import torch.distributed as dist

if is_bnb_available():
    import bitsandbytes as bnb


@torch.jit.script
def _jit_compute_explained_variance(s_max:int, s):
    s_current = s.clone()
    s_current[s_max:] = 0
    return 1 - torch.var(s - s_current) / torch.var(s)
    
    

@dataclass
class CLRankConfig(PeftConfig):
    current_mode: int = field(default=1, metadata={"help": "CLRank attention dimension"})
    buffer_modes: int = field(default=100, metadata={"help": "CLRank attention dimension"})
    warmup_iter: int = field(default=5, metadata={"help": "CLRank warmup iteration"})
    stage: int = field(default=1, metadata={"help": "CLRank stage"})
    gap_iter: int = field(default=2, metadata={"help": "CLRank gap iteration"})
    explained_ratio_threshold: float = field(default=0.9, metadata={"help": "CLRank explained ratio threshold"})
    target_modules: Optional[Union[List[str], str]] = field(
        default=None,
        metadata={
            "help": "List of module names or regex expression of the module names to replace with CLRank."
            "For example, ['q', 'v'] or '.*decoder.*(SelfAttention|EncDecAttention).*(q|v)$' "
        },
    )
    clrank_alpha: int = field(default=None, metadata={"help": "CLRank alpha"})
    clrank_dropout: float = field(default=None, metadata={"help": "CLRank dropout"})
    fan_in_fan_out: bool = field(
        default=False,
        metadata={"help": "Set this to True if the layer to replace stores weight like (fan_in, fan_out)"},
    )
    bias: str = field(default="none", metadata={"help": "Bias type for CLRank. Can be 'none', 'all' or 'CLRank_only'"})
    modules_to_save: Optional[List[str]] = field(
        default=None,
        metadata={
            "help": "List of modules apart from CLRank layers to be set as trainable and saved in the final checkpoint. "
            "For example, in Sequence Classification or Token Classification tasks, "
            "the final layer `classifier/score` are randomly initialized and as such need to be trainable and saved."
        },
    )
    init_clrank_weights: bool = field(
        default=True,
        metadata={"help": "Whether to initialize the weights of the CLRank layers."},
    )
    modes_sum: int = field(default=0) # modified. This argument represents the dim of the previous CLRank parameters. 
    save_clranknew: bool = field(default=False) # modified. This arguments represents whether modules named of 'clranknew_A/B' are saved independently, rather than being combined with "clrank_A/B".  
    current_modes: Optional[dict] = field(default_factory=dict)
    explained_ratio_thresholds: Optional[dict] = field(default_factory=dict)
    previous_modes: Optional[Dict[int, Dict[str, int]]] = field(default_factory=dict)
    task_id: Optional[int] = field(default=None)
    def __post_init__(self):
        self.peft_type = PeftType.CLRANK
        if self.task_id is not None:
            # Initialize previous_modes for the current task_id if not already initialized
            if self.task_id not in self.previous_modes:
                self.previous_modes[str(self.task_id)] = {}

class CLRankModel(torch.nn.Module):
    def __init__(self, model, config, adapter_name):
        super().__init__()
        self.model = model
        self.global_step = 0
        self.peft_config = config
        self.add_adapter(adapter_name, self.peft_config[adapter_name])
    
    def get_global_step(self, global_step):
        self.global_step = global_step
        
    def add_adapter(self, adapter_name, config=None):
        if config is not None:
            model_config = self.model.config.to_dict() if hasattr(self.model.config, "to_dict") else self.model.config
            config = self._prepare_clrank_config(config, model_config)
            self.peft_config[adapter_name] = config
        self._find_and_replace(adapter_name)
        if len(self.peft_config) > 1 and self.peft_config[adapter_name].bias != "none":
            raise ValueError(
                "CLRankModel supports only 1 adapter with bias. When using multiple adapters, set bias to 'none' for all adapters."
            )
        mark_only_clrank_as_trainable(self.model, self.peft_config[adapter_name].bias)
        if self.peft_config[adapter_name].inference_mode:
            _freeze_adapter(self.model, adapter_name)
            print(f" ==== CLRankModel ADD ==== adapter_name: {adapter_name}, inference_mode: {self.peft_config[adapter_name].inference_mode}")
            self.clrankallocator = CLRankAllocator(self.model, self.peft_config[adapter_name], adapter_name)
            self.adapter_name = adapter_name
        else:
            self.trainable_adapter_name = adapter_name
            print(f" ==== CLRankAllocator ADD ==== self.trainable_adapter_name: {self.trainable_adapter_name}")
            self.clrankallocator = CLRankAllocator(self.model, self.peft_config[adapter_name], self.trainable_adapter_name)

    def _find_and_replace(self, adapter_name):
        clrank_config = self.peft_config[adapter_name]
        loaded_in_8bit = getattr(self.model, "is_loaded_in_8bit", False)
        if loaded_in_8bit and not is_bnb_available():
            raise ImportError(
                "To use CLRank with 8-bit quantization, please install the `bitsandbytes` package. "
                "You can install it with `pip install bitsandbytes`."
            )
        is_target_modules_in_base_model = False
        kwargs = {
            "current_mode": clrank_config.current_mode,
            "buffer_modes": clrank_config.buffer_modes,
            "warmup_iter": clrank_config.warmup_iter,
            "stage": clrank_config.stage,
            "gap_iter": clrank_config.gap_iter,
            "explained_ratio_threshold": clrank_config.explained_ratio_threshold,
            "clrank_alpha": clrank_config.clrank_alpha,
            "clrank_dropout": clrank_config.clrank_dropout,
            "fan_in_fan_out": clrank_config.fan_in_fan_out,
            "init_clrank_weights": clrank_config.init_clrank_weights,
            "task_id": clrank_config.task_id,
        }
        key_list = [key for key, _ in self.model.named_modules()]
        for key in key_list:
            if isinstance(clrank_config.target_modules, str):
                target_module_found = re.fullmatch(clrank_config.target_modules, key)
            else:
                target_module_found = any(key.endswith(target_key) for target_key in clrank_config.target_modules)
            if target_module_found:
                if not is_target_modules_in_base_model:
                    is_target_modules_in_base_model = True
                parent, target, target_name = _get_submodules(self.model, key)
                if hasattr(target, "bias"):
                    bias = target.bias is not None

                if isinstance(target, CLRankLayer):
                    target.update_layer(
                        adapter_name,
                        clrank_config.current_mode,   
                        clrank_config.clrank_alpha,
                        clrank_config.clrank_dropout,
                        clrank_config.init_clrank_weights,
                    )
                else:
                    if isinstance(target, torch.nn.Embedding):
                        embedding_kwargs = kwargs.copy()
                        embedding_kwargs.pop("fan_in_fan_out", None)
                        in_features, out_features = target.num_embeddings, target.embedding_dim
                        new_module = Embedding(adapter_name, in_features, out_features, **embedding_kwargs)
                    else:
                        if isinstance(target, torch.nn.Linear):
                            in_features, out_features = target.in_features, target.out_features
                            if kwargs["fan_in_fan_out"]:
                                warnings.warn(
                                    "fan_in_fan_out is set to True but the target module is `torch.nn.Linear`. "
                                    "Setting fan_in_fan_out to False."
                                )
                                kwargs["fan_in_fan_out"] = clrank_config.fan_in_fan_out = False
                        elif isinstance(target, Conv1D):
                            in_features, out_features = (
                                target.weight.ds_shape if hasattr(target.weight, "ds_shape") else target.weight.shape
                            )
                            if not kwargs["fan_in_fan_out"]:
                                warnings.warn(
                                    "fan_in_fan_out is set to False but the target module is `Conv1D`. "
                                    "Setting fan_in_fan_out to True."
                                )
                                kwargs["fan_in_fan_out"] = clrank_config.fan_in_fan_out = True
                        else:
                            raise ValueError(
                                f"Target module {target} is not supported. "
                                f"Currently, only `torch.nn.Linear` and `Conv1D` are supported."
                            )
                        if clrank_config.previous_modes[str(0)] == {}:
                            previous_task_modes = None
                        else:
                            previous_task_modes = [
                                clrank_config.previous_modes[task_i][key + ".%s.default"]
                                for task_i in clrank_config.previous_modes if key + ".%s.default" in clrank_config.previous_modes[task_i]
                            ]
                        modes_sum = sum(previous_task_modes) if previous_task_modes else clrank_config.modes_sum
                        new_module = Linear(adapter_name, in_features, out_features, bias=bias, modes_sum=modes_sum, \
                                previous_task_modes=previous_task_modes, **kwargs) # modified

                    self._replace_module(parent, target_name, new_module, target)
                        
        if not is_target_modules_in_base_model:
            raise ValueError(
                f"Target modules {clrank_config.target_modules} not found in the base model. "
                f"Please check the target modules and try again."
            )

    def _replace_module(self, parent_module, child_name, new_module, old_module):
        setattr(parent_module, child_name, new_module)
        new_module.weight = old_module.weight
        if hasattr(old_module, "bias"):
            if old_module.bias is not None:
                new_module.bias = old_module.bias

        if getattr(old_module, "state", None) is not None:
            new_module.state = old_module.state
            new_module.to(old_module.weight.device)

        # dispatch to correct device
        for name, module in new_module.named_modules():
            if "clrank_" in name:
                module.to(old_module.weight.device)

    
                        
    def __getattr__(self, name: str):
        """Forward missing attributes to the wrapped module."""
        try:
            return super().__getattr__(name)  # defer to nn.Module's logic
        except AttributeError:
            return getattr(self.model, name)

    def get_peft_config_as_dict(self, inference: bool = False):
        config_dict = {}
        for key, value in self.peft_config.items():
            config = {k: v.value if isinstance(v, Enum) else v for k, v in asdict(value).items()}
            if inference:
                config["inference_mode"] = True
        config_dict[key] = config
        return config

    def _set_adapter_layers(self, enabled=True):
        for module in self.model.modules():
            if isinstance(module, CLRankLayer):
                module.disable_adapters = False if enabled else True

    def enable_adapter_layers(self):
        self._set_adapter_layers(enabled=True)

    def disable_adapter_layers(self):
        self._set_adapter_layers(enabled=False)

    def set_adapter(self, adapter_name):
        for module in self.model.modules():
            if isinstance(module, CLRankLayer):
                if module.merged:
                    warnings.warn("Adapter cannot be set when the model is merged. Unmerging the model first.")
                    module.unmerge()
                module.active_adapter = adapter_name

    def merge_adapter(self):
        for module in self.model.modules():
            if isinstance(module, CLRankLayer):
                module.merge()

    def unmerge_adapter(self):
        for module in self.model.modules():
            if isinstance(module, CLRankLayer):
                module.unmerge()

  
    def forward(self, *args, **kwargs):
        outputs = self.model.forward(*args, **kwargs)
        return outputs
    
    def resize_parameters(self, optimizer):
        adapter_name = getattr(self, 'trainable_adapter_name', None) or getattr(self, 'adapter_name', None)
        if adapter_name:
            clrank_config = self.clrankallocator.resize_model_layers_by_current_modes(adapter_name, self.model)
            self.peft_config[adapter_name] = clrank_config
        else:
            raise AttributeError("Neither 'trainable_adapter_name' nor 'adapter_name' attribute exists in the model.")

        return clrank_config
        
    

    @staticmethod
    def _prepare_clrank_config(peft_config, model_config):
        if peft_config.target_modules is None:
            if model_config["model_type"] not in TRANSFORMERS_MODELS_TO_CLRANK_TARGET_MODULES_MAPPING:
                raise ValueError("Please specify `target_modules` in `peft_config`")
            peft_config.target_modules = TRANSFORMERS_MODELS_TO_CLRANK_TARGET_MODULES_MAPPING[model_config["model_type"]]
        if peft_config.inference_mode:
            peft_config.merge_weights = True
        return peft_config

    def merge_and_unload(self):
        r"""
        This method merges the CLRANK layers into the base model. This is needed if someone wants to use the base model
        as a standalone model.
        """
        if getattr(self.config, "model_type", None) == "gpt2":
            raise ValueError("GPT2 models are not supported for merging CLRANK layers")
        if getattr(self.model, "is_loaded_in_8bit", False):
            raise ValueError("Cannot merge CLRANK layers when the model is loaded in 8-bit mode")

        key_list = [key for key, _ in self.model.named_modules() if "clrank" not in key]
        for key in key_list:
            try:
                parent, target, target_name = _get_submodules(self.model, key)
            except AttributeError:
                continue
            if isinstance(target, CLRankLayer):
                bias = target.bias is not None
                new_module = torch.nn.Linear(target.in_features, target.out_features, bias=bias)
                target.merge()
                self._replace_module(parent, target_name, new_module, target)

            if isinstance(target, ModulesToSaveWrapper):
                setattr(parent, target_name, target.modules_to_save[target.active_adapter])

        return self.model

    def add_weighted_adapter(self, adapters, weights, adapter_name):
        if len({self.peft_config[adapter].r for adapter in adapters}) != 1:
            raise ValueError("All adapters must have the same r value")
        self.peft_config[adapter_name] = self.peft_config[adapters[0]]
        
        self.peft_config[adapter_name].clrank_alpha = self.peft_config[adapters[0]].current_mode
        self._find_and_replace(adapter_name)
        mark_only_clrank_as_trainable(self.model, self.peft_config[adapter_name].bias)
        _freeze_adapter(self.model, adapter_name)
        key_list = [key for key, _ in self.model.named_modules() if "clrank" not in key]
        for key in key_list:
            _, target, _ = _get_submodules(self.model, key)
            if isinstance(target, CLRankLayer):
                if adapter_name in target.clrank_A:
                    target.clrank_A[adapter_name].weight.data = target.clrank_A[adapter_name].weight.data * 0.0
                    target.clrank_B[adapter_name].weight.data = target.clrank_B[adapter_name].weight.data * 0.0
                    for adapter, weight in zip(adapters, weights):
                        if adapter not in target.clrank_A:
                            continue
                        target.clrank_A[adapter_name].weight.data += (
                            target.clrank_A[adapter].weight.data * weight * target.scaling[adapter]
                        )
                        target.clrank_B[adapter_name].weight.data += target.clrank_B[adapter].weight.data * weight

                elif adapter_name in target.clrank_embedding_A:
                    target.clrank_embedding_A[adapter_name].data = target.clrank_embedding_A[adapter_name].data * 0.0
                    target.clrank_embedding_B[adapter_name].data = target.clrank_embedding_B[adapter_name].data * 0.0
                    for adapter, weight in zip(adapters, weights):
                        if adapter not in target.clrank_embedding_A:
                            continue
                        target.clrank_embedding_A[adapter_name].data += (
                            target.clrank_embedding_A[adapter].data * weight * target.scaling[adapter]
                        )
                        target.clrank_embedding_B[adapter_name].data += target.clrank_embedding_B[adapter].data * weight
                        
    

    

# Below code is based on https://github.com/microsoft/LoRA/blob/main/loralib/layers.py
# and modified to work with PyTorch FSDP


#  ------------------------------------------------------------------------------------------
#  Copyright (c) Microsoft Corporation. All rights reserved.
#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.
#  ------------------------------------------------------------------------------------------


# had to adapt it for `clrank_only` to work
def mark_only_clrank_as_trainable(model: nn.Module, bias: str = "none") -> None:
    for n, p in model.named_parameters():
        if "clranknew_" not in n:
            p.requires_grad = False
    if bias == "none":
        return
    elif bias == "all":
        for n, p in model.named_parameters():
            if "bias" in n:
                p.requires_grad = True
    elif bias == "clranknew_only":
        for m in model.modules():
            if isinstance(m, CLRankLayer) and hasattr(m, "bias") and m.bias is not None:
                m.bias.requires_grad = True
    else:
        raise NotImplementedError
    
def lora_state_dict(model: nn.Module, bias: str = 'none') -> Dict[str, torch.Tensor]:
    my_state_dict = model.state_dict()
    if bias == 'none':
        return {k: my_state_dict[k] for k in my_state_dict if 'clranknew_' in k}
    elif bias == 'all':
        return {k: my_state_dict[k] for k in my_state_dict if 'clranknew_' in k or 'bias' in k}
    elif bias == 'clranknew_only':
        to_return = {}
        for k in my_state_dict:
            if 'clranknew_' in k:
                to_return[k] = my_state_dict[k]
                bias_name = k.split('clranknew_')[0]+'bias'
                if bias_name in my_state_dict:
                    to_return[bias_name] = my_state_dict[bias_name]
        return to_return
    else:
        raise NotImplementedError

            
class CLRankLayer:
    def __init__(self, in_features: int, out_features: int,):
        
        max_rank = int(min(in_features, out_features) / 2)
        self.max_modes = max_rank
        self.iter_tensor = nn.ParameterDict({})
        self.current_modes = {} 
        self.clrank_alphas = {}
        self.scaling = {}
        self.clrank_dropouts = nn.ModuleDict({})
        self.clrank_A = nn.ParameterDict({})
        self.clrank_B = nn.ParameterDict({})
        
        self.clranknew_A = nn.ParameterDict({})
        self.clranknew_B = nn.ParameterDict({})

        self.clrank_embedding_A = nn.ParameterDict({})
        self.clrank_embedding_B = nn.ParameterDict({})
        # Mark the weight as unmerged
        self.merged = False
        self.disable_adapters = False
        self.in_features = in_features
        self.out_features = out_features
        

    def update_layer(self, adapter_name, current_mode, clrank_alpha, clrank_dropout, init_clrank_weights, previous_mode): # modified 
        self.current_modes[adapter_name] = current_mode
        self.clrank_alphas[adapter_name] = clrank_alpha
        if clrank_dropout > 0.0:
            clrank_dropout_layer = nn.Dropout(p=clrank_dropout)
        else:
            clrank_dropout_layer = nn.Identity()

        self.clrank_dropouts.update(nn.ModuleDict({adapter_name: clrank_dropout_layer}))
        # Actual trainable parameters
        if current_mode > 0:
            self.clranknew_A.update(nn.ParameterDict({adapter_name: nn.Parameter(torch.zeros(self.max_modes, self.in_features))})) # modified
            self.clranknew_B.update(nn.ParameterDict({adapter_name: nn.Parameter(torch.zeros(self.out_features, self.max_modes))})) # modified
            self.clrank_A.update(nn.ParameterDict({adapter_name: nn.Parameter(torch.zeros(previous_mode, self.in_features))})) # modified
            self.clrank_B.update(nn.ParameterDict({adapter_name: nn.Parameter(torch.zeros(self.out_features, previous_mode))})) # modified
            self.scaling[adapter_name] = clrank_alpha
        if init_clrank_weights:
            self.reset_clrank_parameters(adapter_name, current_mode)
        self.to(self.weight.device)
    
    def update_pruned_layer(self, adapter_name, current_mode, clrank_alpha, clrank_dropout, init_clrank_weights, modes_sum): # modified 
        self.current_modes[adapter_name] = current_mode
        self.clrank_alphas[adapter_name] = clrank_alpha
        if clrank_dropout > 0.0:
            clrank_dropout_layer = nn.Dropout(p=clrank_dropout)
        else:
            clrank_dropout_layer = nn.Identity()

        self.clrank_dropouts.update(nn.ModuleDict({adapter_name: clrank_dropout_layer}))
        # Actual trainable parameters
        if current_mode > 0:
            self.clranknew_A.update(nn.ParameterDict({adapter_name: nn.Parameter(torch.zeros(current_mode, self.in_features))})) # modified
            self.clranknew_B.update(nn.ParameterDict({adapter_name: nn.Parameter(torch.zeros(self.out_features, current_mode))})) # modified
            self.scaling[adapter_name] = clrank_alpha
        if init_clrank_weights:
            self.reset_pruned_clrank_parameters(adapter_name, current_mode)
        self.to(self.weight.device)

    def update_layer_embedding(self, adapter_name, current_modes, clrank_alpha, clrank_dropout, init_clrank_weights):
        self.current_modes[adapter_name] = current_modes
        self.clrank_alphas[adapter_name] = clrank_alpha
        if clrank_dropout > 0.0:
            clrank_dropout_layer = nn.Dropout(p=clrank_dropout)
        else:
            clrank_dropout_layer = nn.Identity()

        self.clrank_dropouts.update(nn.ModuleDict({adapter_name: clrank_dropout_layer}))
        # Actual trainable parameters
        if current_modes > 0:
            self.clrank_embedding_A.update(
                nn.ParameterDict({adapter_name: nn.Parameter(self.weight.new_zeros((current_modes, self.in_features)))})
            )
            self.clrank_embedding_B.update(
                nn.ParameterDict({adapter_name: nn.Parameter(self.weight.new_zeros((self.out_features, current_modes)))})
            )
            self.scaling[adapter_name] = clrank_alpha / current_modes
        if init_clrank_weights:
            self.reset_clrank_parameters(adapter_name, current_modes)
        self.to(self.weight.device)

    def reset_pruned_clrank_parameters(self, adapter_name, current_mode):
        # modified
        if adapter_name in self.clranknew_A.keys(): 
            
            nn.init.zeros_(self.clranknew_A[adapter_name])
            nn.init.zeros_(self.clranknew_B[adapter_name])
            
    def reset_clrank_parameters(self, adapter_name, current_mode):
        
        # modified
        if adapter_name in self.clrank_A.keys(): 
            nn.init.zeros_(self.clrank_A[adapter_name])
            nn.init.zeros_(self.clrank_B[adapter_name])

        if adapter_name in self.clrank_embedding_A.keys():
            # initialize a the same way as the default for nn.linear and b to zero
            nn.init.normal_(self.clrank_embedding_A[adapter_name])
            nn.init.normal_(self.clrank_embedding_B[adapter_name])

        # modified
        if adapter_name in self.clranknew_A.keys(): 
            nn.init.zeros_(self.clranknew_A[adapter_name])
            nn.init.zeros_(self.clranknew_B[adapter_name])
            



class Linear(nn.Linear, CLRankLayer):
    def __init__(
        self,
        adapter_name: str,
        in_features: int,
        out_features: int,
        current_mode: int = 1,
        clrank_alpha: int = 1,
        clrank_dropout: float = 0.0,
        fan_in_fan_out: bool = False,  # Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        previous_task_modes: list = None,
        modes_sum: int = 0,
        **kwargs,
    ):
        
        init_clrank_weights = kwargs.pop("init_clrank_weights", True)
        self.task_id = kwargs.pop("task_id", 0)
        self.buffer_modes = kwargs.pop('buffer_modes', 100)
        self.warmup_iter = kwargs.pop('warmup_iter', 1)
        self.stage = kwargs.pop('stage', 1)
        self.gap_iter = kwargs.pop('gap_iter', 2)
        self.explained_ratio_threshold = kwargs.pop('explained_ratio_threshold', 0.9)
        self.max_node = int(min(in_features, out_features) / 2)
        self.previous_task_modes = previous_task_modes
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        CLRankLayer.__init__(self, in_features=in_features, out_features=out_features)
        self.weight.requires_grad = False
        self.fan_in_fan_out = fan_in_fan_out
        if fan_in_fan_out:
            self.weight.data = self.weight.data.T
        nn.Linear.reset_parameters(self)
        self.update_layer(adapter_name, current_mode, clrank_alpha, clrank_dropout, init_clrank_weights, modes_sum)
        self.active_adapter = adapter_name
        self.current_mode = current_mode
        self.iter = 1
        
    def merge(self):
        if self.active_adapter not in self.clrank_A.keys():
            return
        if self.merged:
            warnings.warn("Already merged. Nothing to do.")
            return
        if self.current_modes[self.active_adapter] > 0:
            self.weight.data += (
                transpose(
                    self.clrank_B[self.active_adapter] @ self.clrank_A[self.active_adapter],
                    self.fan_in_fan_out,
                )
                * self.scaling[self.active_adapter]
            )
            self.merged = True

    def unmerge(self):
        if self.active_adapter not in self.clrank_A.keys():
            return
        if not self.merged:
            warnings.warn("Already unmerged. Nothing to do.")
            return
        if self.current_modes[self.active_adapter] > 0:
            self.weight.data -= (
                transpose(
                    self.clrank_B[self.active_adapter] @ self.clrank_A[self.active_adapter],
                    self.fan_in_fan_out,
                )
                * self.scaling[self.active_adapter]
            )
            self.merged = False

    

                
    def forward(self, x: torch.Tensor):
        previous_dtype = x.dtype

        if self.active_adapter not in self.clrank_A.keys():
            return F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        if self.disable_adapters:
            if self.current_modes[self.active_adapter] > 0 and self.merged:
                self.unmerge()
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        elif self.current_modes[self.active_adapter] > 0 and not self.merged:
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
            x = x.to(self.clrank_A[self.active_adapter].dtype)
            x = self.clrank_dropouts[self.active_adapter](x)
            
            intermediate_result = torch.matmul(x, self.clrank_A[self.active_adapter].T)
            result += torch.matmul(intermediate_result, self.clrank_B[self.active_adapter].T) * self.scaling[self.active_adapter]
            
            
            if self.task_id > 0 and self.iter >= self.warmup_iter and self.iter % self.gap_iter == 0 and self.stage == 1 and self.clranknew_A[self.active_adapter].requires_grad:
                matrix_clranknew = torch.matmul(self.clranknew_B[self.active_adapter][:, :self.current_mode], self.clranknew_A[self.active_adapter][:self.current_mode,:]).T
                matrix_clranknew = matrix_clranknew.float()
                U_clranknew, s_clranknew, Vh_clranknew = torch.linalg.svd(matrix_clranknew)
                U_clranknew_top = U_clranknew[:, :self.current_mode]
                previous_len = 0
                grass_similarity = torch.zeros(len(self.previous_task_modes))
                for task_i in range(len(self.previous_task_modes)):
                    matrix_clrank = torch.matmul(self.clrank_B[self.active_adapter][:, previous_len:previous_len+self.previous_task_modes[task_i]], self.clrank_A[self.active_adapter][previous_len:previous_len+self.previous_task_modes[task_i],:]).T
                    matrix_clrank = matrix_clrank.float()
                    U_clrank, _, _ = torch.linalg.svd(matrix_clrank)
                    del matrix_clrank
                    U_clrank_top = U_clrank[:, :self.clrank_B[self.active_adapter][:, previous_len:previous_len+self.previous_task_modes[task_i]].shape[1]]
                    del U_clrank
                    r = torch.matmul(U_clranknew_top.T, U_clrank_top)
                    _, si, _ = torch.linalg.svd(r)
                    p = min(U_clranknew_top.shape[1], U_clrank_top.shape[1])
                    del U_clrank_top
                    sigma_squared_sum = torch.sum(si[:p] ** 2)
                    grass_similarity[task_i] = sigma_squared_sum / p
                    previous_len += self.previous_task_modes[task_i]
                    torch.cuda.empty_cache()
                if torch.mean(grass_similarity) < 0.0011:
                    self.current_mode = self.current_mode + 1
                    s_sqrt = torch.sqrt(s_clranknew[:self.max_node])
                    dtype_A = self.clranknew_A[self.active_adapter].dtype
                    dtype_B = self.clranknew_B[self.active_adapter].dtype
                    self.clranknew_A[self.active_adapter].data = torch.matmul(U_clranknew[:,:self.max_node], torch.diag(s_sqrt)).T.to(dtype=dtype_A)
                    self.clranknew_B[self.active_adapter].data = torch.matmul(torch.diag(s_sqrt), Vh_clranknew[:self.max_node,:]).T.to(dtype=dtype_B)
                    self.clranknew_A[self.active_adapter].data[self.current_mode:, :] = 0.0
                    self.clranknew_B[self.active_adapter].data[:, self.current_mode:] = 0.0
                    self.clranknew_A[self.active_adapter] = self.clranknew_A[self.active_adapter].contiguous().to(dtype=dtype_A)
                    self.clranknew_B[self.active_adapter] = self.clranknew_B[self.active_adapter].contiguous().to(dtype=dtype_B)
            if self.task_id == 0 and self.iter >= self.warmup_iter and self.iter % self.gap_iter == 0 and self.stage == 1 and self.clranknew_A[self.active_adapter].requires_grad:
                matrix = torch.matmul(self.clranknew_B[self.active_adapter][:, :self.current_mode], self.clranknew_A[self.active_adapter][:self.current_mode,:]).T
                matrix = matrix.float()
                U, s, Vh = torch.linalg.svd(matrix)
                if self.current_mode <= 1:
                    self.current_mode  = self.current_mode + 1
                else:
                    self.current_mode  = self.current_mode
                s_sqrt = torch.sqrt(s[:self.max_node])
                dtype_A = self.clranknew_A[self.active_adapter].dtype
                dtype_B = self.clranknew_B[self.active_adapter].dtype
                self.clranknew_A[self.active_adapter].data = torch.matmul(U[:,:self.max_node], torch.diag(s_sqrt)).T.to(dtype=dtype_A)
                self.clranknew_B[self.active_adapter].data = torch.matmul(torch.diag(s_sqrt), Vh[:self.max_node,:]).T.to(dtype=dtype_B)
                
                self.clranknew_A[self.active_adapter].data[self.current_mode:, :] = 0.0
                self.clranknew_B[self.active_adapter].data[:, self.current_mode:] = 0.0
                self.clranknew_A[self.active_adapter] = self.clranknew_A[self.active_adapter].contiguous().to(dtype=dtype_A)
                self.clranknew_B[self.active_adapter] = self.clranknew_B[self.active_adapter].contiguous().to(dtype=dtype_B)
            if self.iter == 1 and self.clranknew_A[self.active_adapter].requires_grad:
                dtype_A = self.clranknew_A[self.active_adapter].dtype
                dtype_B = self.clranknew_B[self.active_adapter].dtype
                nn.init.normal_(self.clranknew_A[self.active_adapter][:self.current_mode,:], mean=0.0, std=0.02)
                nn.init.normal_(self.clranknew_B[self.active_adapter][:,:self.current_mode], mean=0.0, std=0.02)
                self.clranknew_A[self.active_adapter].data[self.current_mode:, :] = 0.0
                self.clranknew_B[self.active_adapter].data[:, self.current_mode:] = 0.0
                self.clranknew_A[self.active_adapter] = self.clranknew_A[self.active_adapter].contiguous().to(dtype=dtype_A)
                self.clranknew_B[self.active_adapter] = self.clranknew_B[self.active_adapter].contiguous().to(dtype=dtype_B)
                intermediate_result = torch.matmul(x, self.clranknew_A[self.active_adapter][:self.current_mode,:].T)
                result += torch.matmul(intermediate_result, self.clranknew_B[self.active_adapter][:,:self.current_mode].T) * self.scaling[self.active_adapter]
            else:
                dtype_A = self.clranknew_A[self.active_adapter].dtype
                dtype_B = self.clranknew_B[self.active_adapter].dtype
                self.clranknew_A[self.active_adapter].data[self.current_mode:, :] = 0.0
                self.clranknew_B[self.active_adapter].data[:, self.current_mode:] = 0.0
                self.clranknew_A[self.active_adapter] = self.clranknew_A[self.active_adapter].contiguous().to(dtype=dtype_A)
                self.clranknew_B[self.active_adapter] = self.clranknew_B[self.active_adapter].contiguous().to(dtype=dtype_B)
                intermediate_result = torch.matmul(x, self.clranknew_A[self.active_adapter][:self.current_mode,:].T)
                result += torch.matmul(intermediate_result, self.clranknew_B[self.active_adapter][:,:self.current_mode].T) * self.scaling[self.active_adapter]
            self.iter += 1
        else:
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)

        result = result.to(previous_dtype)

        return result


class Embedding(nn.Embedding, CLRankLayer):
    # CLRank implemented in a Embedding layer
    def __init__(
        self,
        adapter_name: str,
        num_embeddings: int,
        embedding_dim: int,
        current_modes: int = 0,
        clrank_alpha: int = 1,
        clrank_dropout: float = 0.0,
        **kwargs,
    ):
        init_clrank_weights = kwargs.pop("init_clrank_weights", True)
        
        nn.Embedding.__init__(self, num_embeddings, embedding_dim, **kwargs)
        CLRankLayer.__init__(self, in_features=num_embeddings, out_features=embedding_dim)

        self.weight.requires_grad = False

        nn.Embedding.reset_parameters(self)
        self.update_layer_embedding(adapter_name, current_modes, clrank_alpha, clrank_dropout, init_clrank_weights)
        self.active_adapter = adapter_name

    def unmerge(self, mode: bool = True):
        if not self.merged:
            warnings.warn("Already unmerged. Nothing to do.")
            return
        if self.r[self.active_adapter] > 0:
            self.weight.data -= (
                transpose(
                    self.clrank_embedding_B[self.active_adapter] @ self.clrank_embedding_A[self.active_adapter], True
                )
                * self.scaling[self.active_adapter]
            )
            self.merged = False

    def merge(self):
        if self.merged:
            warnings.warn("Already merged. Nothing to do.")
            return
        if self.current_modes[self.active_adapter] > 0:
            self.weight.data += (
                transpose(
                    self.clrank_embedding_B[self.active_adapter] @ self.clrank_embedding_A[self.active_adapter], True
                )
                * self.scaling[self.active_adapter]
            )
            self.merged = True

    def forward(self, x: torch.Tensor):
        if self.disable_adapters:
            if self.current_modes[self.active.adapter] > 0 and self.merged:
                self.weight.data -= (
                    transpose(
                        self.clrank_embedding_B[self.active_adapter].weight
                        @ self.clrank_embedding_A[self.active_adapter].weight,
                        True,
                    )
                    * self.scaling[self.active_adapter]
                )
                self.merged = False
            return nn.Embedding.forward(self, x)

        elif self.current_modes[self.active_adapter] > 0 and not self.merged:
            result = nn.Embedding.forward(self, x)
            if self.r[self.active_adapter] > 0:
                after_A = F.embedding(
                    x,
                    self.clrank_embedding_A[self.active_adapter].T,
                    self.padding_idx,
                    self.max_norm,
                    self.norm_type,
                    self.scale_grad_by_freq,
                    self.sparse,
                )
                result += (after_A @ self.clrank_embedding_B[self.active_adapter].T) * self.scaling[self.active_adapter]
            return result
        else:
            return nn.Embedding.forward(self, x)

class CLRankAllocator(object):
    def __init__(self, model, peft_config, adapter_name):
        self.peft_config = peft_config
        self.adapter_name = adapter_name
        for n, _ in model.named_parameters():
            if "clranknew_A" in n and self.adapter_name in n:
                name_m = n.replace("clranknew_A", "%s")
                if name_m not in self.peft_config.current_modes:
                    self.peft_config.current_modes[name_m] = self.peft_config.current_mode
                    self.peft_config.explained_ratio_thresholds[name_m] = self.peft_config.explained_ratio_threshold
        for n, _ in model.named_parameters():
            if "clranknew_A" in n and self.adapter_name in n:
                name_m = n.replace("clranknew_A", "%s")
                break
    def resize_model_layers_by_current_modes(self, adapter_name, model):
        clrank_config = self.peft_config
        for name, _ in clrank_config.current_modes.items():
            if adapter_name in name:
                key = ".".join(name.split(".")[0:-2]) if adapter_name in name else ".".join(name.split(".")[0:-1])  
                _, target, _ = _get_submodules(model, key)
                current_mode = target.current_mode
                dtype_A = target.clranknew_A[adapter_name].dtype
                dtype_B = target.clranknew_B[adapter_name].dtype
                clranknew_A_weights = target.clranknew_A[adapter_name][:current_mode, :].to(dtype=dtype_A)
                clranknew_B_weights = target.clranknew_B[adapter_name][:, :current_mode].to(dtype=dtype_B)
                clrank_config.current_modes[name] = current_mode
                clrank_config.stage = target.stage
                target.update_pruned_layer(adapter_name, current_mode, clrank_config.clrank_alpha, clrank_config.clrank_dropout, clrank_config.init_clrank_weights, clrank_config.modes_sum)
                with torch.no_grad():
                    if current_mode > 0:
                        target.clranknew_A[adapter_name].copy_(clranknew_A_weights)
                        target.clranknew_A[adapter_name] = target.clranknew_A[adapter_name].to(dtype=dtype_A)
                        target.clranknew_B[adapter_name].copy_(clranknew_B_weights)
                        target.clranknew_B[adapter_name] = target.clranknew_B[adapter_name].to(dtype=dtype_B)
        for name, param in model.named_parameters():
            if name.find("clranknew_") != -1:
                param.requires_grad = True
            elif name.find("clrank_") != -1:
                param.requires_grad = False
            # this module should always be frozen because we change the vocabulary
            elif name.find("shared") != -1:
                param.requires_grad = False
        return clrank_config
    def update_rank(self, model, global_step, optimizer):
        print(f"======= CLRankAllocator update_rank ======= step: {global_step}")

    def resize_layers_by_current_modes(self, name, clranknew_A, clranknew_B, current_mode, adapter_name, model, optimizer):
        clrank_config = self.peft_config
        if adapter_name in name:
            key = ".".join(name.split(".")[0:-2]) if adapter_name in name else ".".join(name.split(".")[0:-1])  
            _, target, _ = _get_submodules(model, key)
            clranknew_A_weights = clranknew_A[:current_mode, :]
            clranknew_B_weights = clranknew_B[:, :current_mode]
            target.update_layer(adapter_name, current_mode, clrank_config.clrank_alpha, clrank_config.clrank_dropout, clrank_config.init_clrank_weights, clrank_config.modes_sum)
            
            with torch.no_grad():
                if current_mode > 0:
                    target.clranknew_A[adapter_name][:2,:].copy_(clranknew_A_weights)
                    target.clranknew_B[adapter_name][:,:2].copy_(clranknew_B_weights)
                if optimizer is not None:
                    safe_set_full_fp32_param(clranknew_A, target.clranknew_A[adapter_name])
                    safe_set_full_fp32_param(clranknew_B, target.clranknew_B[adapter_name])
                    safe_set_full_optimizer_state(clranknew_A, target.clranknew_A[adapter_name], "exp_avg")
                    safe_set_full_optimizer_state(clranknew_B, target.clranknew_B[adapter_name], "exp_avg")
                    

    def resize_state_dict_by_current_modes(self, name, current_mode, state_dict, adapter_name):
        prefix = ".".join(name.split(".")[0:-2]) if adapter_name in name else ".".join(name.split(".")[0:-1])
        for layer in ['clranknew_A', 'clranknew_B']:
            key = f"{prefix}.{layer}.{adapter_name}"
            if layer != "clranknew_B":
                state_dict[key] = (state_dict[key][current_mode] if current_mode != state_dict[key].shape[0] else state_dict[key])
            else:
                state_dict[key] = (state_dict[key][:,current_mode] if current_mode != state_dict[key].shape[1] else state_dict[key])
        return state_dict
    