# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""
The main entry point to run the PPO algorithm
"""

import logging
import os
import warnings
from typing import Union

import psutil
import torch
import torch.distributed
from codetiming import Timer
from omegaconf import DictConfig, open_dict
from torch.distributed.device_mesh import init_device_mesh
import requests
import json
import time


import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import Dispatch, register
from verl.utils import hf_processor, hf_tokenizer
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.debug import log_gpu_memory_usage
from verl.utils.flops_counter import FlopsCounter
from verl.utils.fs import copy_to_local
from verl.utils.fsdp_utils import (
    CPUOffloadPolicy,
    MixedPrecisionPolicy,
    apply_fsdp2,
    fsdp2_load_full_state_dict,
    fsdp_version,
    get_fsdp_wrap_policy,
    get_init_weight_context_manager,
    init_fn,
    load_fsdp_model_to_gpu,
    load_fsdp_optimizer,
    offload_fsdp_model_to_cpu,
    offload_fsdp_optimizer,
)
from verl.models.transformers.monkey_patch import apply_monkey_patch
from verl.utils.import_utils import import_external_libs
from verl.utils.model import compute_position_id_with_mask
from verl.workers.sharding_manager.fsdp_ulysses import FSDPUlyssesShardingManager

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def create_device_mesh(world_size, fsdp_size):
    if fsdp_size < 0 or fsdp_size >= world_size:
        device_mesh = init_device_mesh("cuda", mesh_shape=(world_size,), mesh_dim_names=["fsdp"])
    else:
        device_mesh = init_device_mesh("cuda", mesh_shape=(world_size // fsdp_size, fsdp_size), mesh_dim_names=["ddp", "fsdp"])
    return device_mesh


def get_sharding_strategy(device_mesh):
    from torch.distributed.fsdp import ShardingStrategy

    if device_mesh.ndim == 1:
        sharding_strategy = ShardingStrategy.FULL_SHARD
    elif device_mesh.ndim == 2:
        sharding_strategy = ShardingStrategy.HYBRID_SHARD
    else:
        raise NotImplementedError(f"Get device mesh ndim={device_mesh.ndim}, but only support 1 or 2")
    return sharding_strategy


class ActorRolloutRefWorker(Worker):
    """
    This worker can be instantiated as a standalone actor or a standalone rollout or a standalone reference policy
    or a hybrid engine based on the config.rollout
    """

    def __init__(self, config: DictConfig, role: str):
        super().__init__()
        self.config = config
        import torch.distributed

        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group()

        # build device mesh for FSDP
        world_size = torch.distributed.get_world_size()
        # TODO(sgm): support FSDP hybrid shard for larger model
        self.device_mesh = create_device_mesh(world_size=world_size, fsdp_size=self.config.actor.fsdp_config.fsdp_size)

        # build device mesh for Ulysses Sequence Parallel
        self.ulysses_device_mesh = None
        self.ulysses_sequence_parallel_size = self.config.actor.get("ulysses_sequence_parallel_size", 1)
        dp = world_size // self.ulysses_sequence_parallel_size
        if self.ulysses_sequence_parallel_size > 1:
            self.ulysses_device_mesh = init_device_mesh("cuda", mesh_shape=(dp, self.ulysses_sequence_parallel_size), mesh_dim_names=["dp", "sp"])

        self.ulysses_sharding_manager = FSDPUlyssesShardingManager(self.ulysses_device_mesh)

        self.role = role
        assert self.role in ["actor", "rollout", "ref", "actor_rollout", "actor_rollout_ref"]

        self._is_actor = self.role in ["actor", "actor_rollout", "actor_rollout_ref"]
        self._is_rollout = self.role in ["rollout", "actor_rollout", "actor_rollout_ref"]
        self._is_ref = self.role in ["ref", "actor_rollout_ref"]

        self._is_offload_param = False
        self._is_offload_optimizer = False
        if self._is_actor:
            self._is_offload_param = self.config.actor.fsdp_config.get("param_offload", False)
            self._is_offload_optimizer = self.config.actor.fsdp_config.get("optimizer_offload", False)
        elif self._is_ref:
            # TODO: it seems that manual offload is slowly than FSDP offload
            self._is_offload_param = self.config.ref.fsdp_config.get("param_offload", False)

        # normalize config
        if self._is_actor:
            self.config.actor.ppo_mini_batch_size *= self.config.rollout.n
            self.config.actor.ppo_mini_batch_size //= self.device_mesh.size() // self.ulysses_sequence_parallel_size
            assert self.config.actor.ppo_mini_batch_size > 0, f"ppo_mini_batch_size {self.config.actor.ppo_mini_batch_size} should be larger than 0 after normalization"
            # micro bsz
            if self.config.actor.ppo_micro_batch_size is not None:
                self.config.actor.ppo_micro_batch_size //= self.device_mesh.size() // self.ulysses_sequence_parallel_size
                self.config.actor.ppo_micro_batch_size_per_gpu = self.config.actor.ppo_micro_batch_size

            if self.config.actor.ppo_micro_batch_size_per_gpu is not None:
                assert self.config.actor.ppo_mini_batch_size % self.config.actor.ppo_micro_batch_size_per_gpu == 0, f"normalized ppo_mini_batch_size {self.config.actor.ppo_mini_batch_size} should be divisible by ppo_micro_batch_size_per_gpu {self.config.actor.ppo_micro_batch_size_per_gpu}"
                assert self.config.actor.ppo_mini_batch_size // self.config.actor.ppo_micro_batch_size_per_gpu > 0, f"normalized ppo_mini_batch_size {self.config.actor.ppo_mini_batch_size} should be larger than ppo_micro_batch_size_per_gpu {self.config.actor.ppo_micro_batch_size_per_gpu}"

        # normalize rollout config
        if self._is_rollout and self.config.rollout.log_prob_micro_batch_size is not None:
            self.config.rollout.log_prob_micro_batch_size //= self.device_mesh.size() // self.ulysses_sequence_parallel_size
            self.config.rollout.log_prob_micro_batch_size_per_gpu = self.config.rollout.log_prob_micro_batch_size
        # normalize ref config
        if self._is_ref and self.config.ref.log_prob_micro_batch_size is not None:
            self.config.ref.log_prob_micro_batch_size //= self.device_mesh.size() // self.ulysses_sequence_parallel_size
            self.config.ref.log_prob_micro_batch_size_per_gpu = self.config.ref.log_prob_micro_batch_size

    def _build_model_optimizer(
        self,
        model_path,
        fsdp_config,
        optim_config,
        override_model_config,
        use_remove_padding=False,
        use_fused_kernels=False,
        enable_gradient_checkpointing=False,
        trust_remote_code=False,
        use_liger=False,
        role="actor",
    ):
        from torch import optim
        from torch.distributed.fsdp import CPUOffload, MixedPrecision
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForVision2Seq

        from verl.utils.model import get_generation_config, print_model_size, update_model_config
        from verl.utils.torch_dtypes import PrecisionType

        assert role in ["actor", "ref"]

        log_gpu_memory_usage(f"Before init {role} from HF AutoModel", logger=logger)
        local_path = copy_to_local(model_path)

        # note that we have to create model in fp32. Otherwise, the optimizer is in bf16, which is incorrect
        # TODO(zhangchi.usc1992): 1. support create from random initialized model. 2. Support init with FSDP directly
        self.tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        self.processor = hf_processor(local_path, trust_remote_code=trust_remote_code)

        torch_dtype = fsdp_config.get("model_dtype", None)
        if torch_dtype is None:
            torch_dtype = torch.float32 if self._is_actor else torch.bfloat16
        else:
            torch_dtype = PrecisionType.to_dtype(torch_dtype)

        # override model kwargs
        actor_model_config = AutoConfig.from_pretrained(local_path, trust_remote_code=trust_remote_code)

        self.generation_config = get_generation_config(local_path, trust_remote_code=trust_remote_code)

        override_config_kwargs = {
            "bos_token_id": self.tokenizer.bos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        override_config_kwargs.update(override_model_config)
        update_model_config(actor_model_config, override_config_kwargs=override_config_kwargs)
        if self.rank == 0:
            print(f"Model config after override: {actor_model_config}")

        # NOTE(fix me): tie_word_embedding causes meta_tensor init to hang
        init_context = get_init_weight_context_manager(use_meta_tensor=not actor_model_config.tie_word_embeddings, mesh=self.device_mesh)

        with init_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if type(actor_model_config) in AutoModelForVision2Seq._model_mapping.keys():
                actor_module_class = AutoModelForVision2Seq
            else:
                actor_module_class = AutoModelForCausalLM

            actor_module = actor_module_class.from_pretrained(
                pretrained_model_name_or_path=local_path,
                torch_dtype=torch_dtype,
                config=actor_model_config,
                attn_implementation="flash_attention_2",
                trust_remote_code=trust_remote_code,
            )

            # Apply Liger kernel to the model if use_liger is set to True
            if use_liger:
                from liger_kernel.transformers.monkey_patch import _apply_liger_kernel_to_instance

                _apply_liger_kernel_to_instance(model=actor_module)

            apply_monkey_patch(
                model=actor_module,
                use_remove_padding=use_remove_padding,
                ulysses_sp_size=self.ulysses_sequence_parallel_size,
                use_fused_kernels=use_fused_kernels,
            )

            # some parameters may not in torch_dtype. TODO(zhangchi.usc1992) remove this after we switch to fsdp2
            actor_module.to(torch_dtype)

            if enable_gradient_checkpointing:
                actor_module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        torch.distributed.barrier()

        if self.rank == 0:
            print_model_size(actor_module)

        log_gpu_memory_usage(f"After init {role} from HF AutoModel", logger=logger)

        # We wrap FSDP for rollout as well
        mixed_precision_config = fsdp_config.get("mixed_precision", None)
        if mixed_precision_config is not None:
            param_dtype = PrecisionType.to_dtype(mixed_precision_config.get("param_dtype", "bf16"))
            reduce_dtype = PrecisionType.to_dtype(mixed_precision_config.get("reduce_dtype", "fp32"))
            buffer_dtype = PrecisionType.to_dtype(mixed_precision_config.get("buffer_dtype", "fp32"))
        else:
            param_dtype = torch.bfloat16
            reduce_dtype = torch.float32
            buffer_dtype = torch.float32

        mixed_precision = MixedPrecision(param_dtype=param_dtype, reduce_dtype=reduce_dtype, buffer_dtype=buffer_dtype)

        auto_wrap_policy = get_fsdp_wrap_policy(module=actor_module, config=fsdp_config.get("wrap_policy", None))

        if self._is_rollout and self.config.rollout.name == "hf":
            # TODO(zhangchi.usc1992, shengguangming) fix me. Current, auto_wrap_policy causes HFRollout to hang in Gemma
            auto_wrap_policy = None

        print(f"wrap_policy: {auto_wrap_policy}")

        fsdp_mesh = self.device_mesh
        sharding_strategy = get_sharding_strategy(fsdp_mesh)

        # TODO: add transformer policy
        # We force reference policy to use CPUOffload to save memory.
        # We force turn off CPUOffload for actor because it causes incorrect results when using grad accumulation
        cpu_offload = None if role == "actor" else CPUOffload(offload_params=True)
        fsdp_strategy = self.config.actor.strategy
        if fsdp_strategy == "fsdp":
            actor_module_fsdp = FSDP(
                actor_module,
                cpu_offload=cpu_offload,
                param_init_fn=init_fn,
                use_orig_params=False,
                auto_wrap_policy=auto_wrap_policy,
                device_id=torch.cuda.current_device(),
                sharding_strategy=sharding_strategy,  # zero3
                mixed_precision=mixed_precision,
                sync_module_states=True,
                device_mesh=self.device_mesh,
                forward_prefetch=False,
            )
        elif fsdp_strategy == "fsdp2":
            assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"
            mp_policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype, cast_forward_inputs=True)
            if role == "actor" and fsdp_config.offload_policy:
                cpu_offload = CPUOffloadPolicy(pin_memory=True)
                self._is_offload_param = False
                self._is_offload_optimizer = False
            else:
                cpu_offload = None if role == "actor" else CPUOffloadPolicy(pin_memory=True)

            fsdp_kwargs = {
                "mesh": fsdp_mesh,
                "mp_policy": mp_policy,
                "offload_policy": cpu_offload,
                "reshard_after_forward": fsdp_config.reshard_after_forward,
            }
            full_state = actor_module.state_dict()
            apply_fsdp2(actor_module, fsdp_kwargs, fsdp_config)
            fsdp2_load_full_state_dict(actor_module, full_state, fsdp_mesh, cpu_offload)
            actor_module_fsdp = actor_module
        else:
            raise NotImplementedError(f"not implement {fsdp_strategy}")

        log_gpu_memory_usage(f"After {role} FSDP init", logger=logger)

        # TODO: add more optimizer args into config
        if role == "actor" and optim_config is not None:
            from verl.utils.torch_functional import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

            actor_optimizer = optim.AdamW(
                actor_module_fsdp.parameters(),
                lr=optim_config.lr,
                betas=optim_config.get("betas", (0.9, 0.999)),
                weight_decay=optim_config.get("weight_decay", 1e-2),
            )

            total_steps = optim_config.get("total_training_steps", 0)
            num_warmup_steps = int(optim_config.get("lr_warmup_steps", -1))
            warmup_style = optim_config.get("warmup_style", "constant")
            min_lr_ratio = optim_config.get("min_lr_ratio", 0.0)
            num_cycles = optim_config.get("num_cycles", 0.5)
            if num_warmup_steps < 0:
                num_warmup_steps_ratio = optim_config.get("lr_warmup_steps_ratio", 0.0)
                num_warmup_steps = int(num_warmup_steps_ratio * total_steps)

            print(f"Total steps: {total_steps}, num_warmup_steps: {num_warmup_steps}")

            if warmup_style == "constant":
                actor_lr_scheduler = get_constant_schedule_with_warmup(optimizer=actor_optimizer, num_warmup_steps=num_warmup_steps)
            elif warmup_style == "cosine":
                actor_lr_scheduler = get_cosine_schedule_with_warmup(optimizer=actor_optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=total_steps, min_lr_ratio=min_lr_ratio, num_cycles=num_cycles)
            else:
                raise NotImplementedError(f"Warmup style {warmup_style} is not supported")

            log_gpu_memory_usage(f"After {role} optimizer init", logger=logger)
        else:
            actor_optimizer = None
            actor_lr_scheduler = None

        return actor_module_fsdp, actor_optimizer, actor_lr_scheduler, actor_model_config

    def _build_rollout(self, trust_remote_code=False):
        from torch.distributed.device_mesh import init_device_mesh

        # TODO(sgm): support FSDP hybrid shard for larger model
        infer_tp = self.config.rollout.tensor_model_parallel_size
        dp = self.world_size // infer_tp
        assert self.world_size % infer_tp == 0, f"rollout world_size: {self.world_size} is not divisible by infer_tp: {infer_tp}"
        rollout_device_mesh = init_device_mesh("cuda", mesh_shape=(dp, infer_tp), mesh_dim_names=["dp", "infer_tp"])
        rollout_name = self.config.rollout.name
        if rollout_name == "hf":
            from verl.workers.rollout import HFRollout
            from verl.workers.sharding_manager.base import BaseShardingManager

            rollout = HFRollout(module=self.actor_module_fsdp, config=self.config.rollout)
            rollout_sharding_manager = BaseShardingManager()
            # TODO: a sharding manager that do nothing?

        elif rollout_name == "vllm":
            from verl.workers.rollout.vllm_rollout import vllm_mode, vLLMRollout
            from verl.workers.sharding_manager.fsdp_vllm import FSDPVLLMShardingManager

            log_gpu_memory_usage(f"Before building {rollout_name} rollout", logger=logger)
            local_path = copy_to_local(self.config.model.path)
            if vllm_mode == "customized":
                rollout = vLLMRollout(
                    actor_module=self.actor_module_fsdp,
                    config=self.config.rollout,
                    tokenizer=self.tokenizer,
                    model_hf_config=self.actor_model_config,
                    trust_remote_code=trust_remote_code,
                )
            elif vllm_mode == "spmd":
                from verl.workers.rollout.vllm_rollout import vLLMAsyncRollout

                vllm_rollout_cls = vLLMRollout if self.config.rollout.mode == "sync" else vLLMAsyncRollout
                rollout = vllm_rollout_cls(
                    model_path=local_path,
                    config=self.config.rollout,
                    tokenizer=self.tokenizer,
                    model_hf_config=self.actor_model_config,
                    device_mesh=rollout_device_mesh,
                    trust_remote_code=trust_remote_code,
                )
            else:
                raise NotImplementedError("vllm_mode must be 'customized' or 'spmd'")

            log_gpu_memory_usage(f"After building {rollout_name} rollout", logger=logger)
            if torch.distributed.get_world_size() == 1:
                self.config.rollout.load_format = "dummy_hf"
            rollout_sharding_manager = FSDPVLLMShardingManager(
                module=self.actor_module_fsdp,
                inference_engine=rollout.inference_engine,
                model_config=self.actor_model_config,
                full_params="hf" in self.config.rollout.load_format,
                device_mesh=rollout_device_mesh,
                offload_param=self._is_offload_param,
            )
            log_gpu_memory_usage("After building sharding manager", logger=logger)

        elif rollout_name == "sglang":
            from verl.workers.rollout.sglang_rollout import SGLangRollout

            # NOTE(linjunrong): Due to recent fp8 support in SGLang. Now importing any symbol relate to
            # SGLang's model_runner would check CUDA device capability. However, due to verl's setting,
            # the main process of ray can not find any CUDA device, which would potentially lead to:
            # "RuntimeError: No CUDA GPUs are available".
            # For this reason, sharding_manager.__init__ should not import FSDPSGLangShardingManager and
            # we import it here use the abs path.
            # check: https://github.com/sgl-project/sglang/blob/00f42707eaddfc2c0528e5b1e0094025c640b7a0/python/sglang/srt/layers/quantization/fp8_utils.py#L76
            from verl.workers.sharding_manager.fsdp_sglang import FSDPSGLangShardingManager

            log_gpu_memory_usage(f"Before building {rollout_name} rollout", logger=logger)
            local_path = copy_to_local(self.config.model.path)
            rollout = SGLangRollout(
                actor_module=local_path,
                config=self.config.rollout,
                tokenizer=self.tokenizer,
                model_hf_config=self.actor_model_config,
                trust_remote_code=trust_remote_code,
            )
            log_gpu_memory_usage(f"After building {rollout_name} rollout", logger=logger)

            if torch.distributed.get_world_size() == 1:
                self.config.rollout.load_format = "dummy_hf"
            rollout_sharding_manager = FSDPSGLangShardingManager(
                module=self.actor_module_fsdp,
                inference_engine=rollout.inference_engine,
                model_config=self.actor_model_config,
                full_params="hf" in self.config.rollout.load_format,
                device_mesh=rollout_device_mesh,
                offload_param=self._is_offload_param,
            )
            log_gpu_memory_usage("After building sharding manager", logger=logger)

        elif rollout_name == "sglang_async":
            from verl.workers.rollout.sglang_rollout import AsyncSGLangRollout
            from verl.workers.sharding_manager.fsdp_sglang import FSDPAsyncSGLangShardingManager

            log_gpu_memory_usage(f"Before building {rollout_name} rollout", logger=None)
            rollout = AsyncSGLangRollout(
                actor_module=self.config.model.path,
                config=self.config.rollout,
                tokenizer=self.tokenizer,
                model_hf_config=self.actor_model_config,
                trust_remote_code=trust_remote_code,
            )
            log_gpu_memory_usage(f"After building {rollout_name} rollout", logger=None)

            if torch.distributed.get_world_size() == 1:
                self.config.rollout.load_format = "dummy_hf"
            rollout_sharding_manager = FSDPAsyncSGLangShardingManager(
                module=self.actor_module_fsdp,
                inference_engine=rollout._engine,
                model_config=self.actor_model_config,
                full_params="hf" in self.config.rollout.load_format,
                device_mesh=rollout_device_mesh,
                offload_param=self._is_offload_param,
            )
            log_gpu_memory_usage("After building sharding manager", logger=None)

        else:
            raise NotImplementedError(f"Rollout name: {self.config.rollout.name} is not supported")

        return rollout, rollout_sharding_manager

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        from verl.workers.actor import DataParallelPPOActor

        # This is used to import external_lib into the huggingface systems
        import_external_libs(self.config.model.get("external_lib", None))

        from omegaconf import OmegaConf

        override_model_config = OmegaConf.to_container(self.config.model.get("override_config", OmegaConf.create()))

        use_remove_padding = self.config.model.get("use_remove_padding", False)
        use_fused_kernels = self.config.model.get("use_fused_kernels", False)

        if self._is_actor or self._is_rollout:
            # we need the model for actor and rollout
            if self._is_actor:
                optim_config = self.config.actor.optim
                fsdp_config = self.config.actor.fsdp_config
            else:
                optim_config = None
                fsdp_config = OmegaConf.create()
            (
                self.actor_module_fsdp,
                self.actor_optimizer,
                self.actor_lr_scheduler,
                self.actor_model_config,
            ) = self._build_model_optimizer(
                model_path=self.config.model.path,
                fsdp_config=fsdp_config,
                optim_config=optim_config,
                override_model_config=override_model_config,
                use_remove_padding=use_remove_padding,
                use_fused_kernels=use_fused_kernels,
                enable_gradient_checkpointing=self.config.model.get("enable_gradient_checkpointing", False),
                trust_remote_code=self.config.model.get("trust_remote_code", False),
                use_liger=self.config.model.get("use_liger", False),
                role="actor",
            )

            # get the original unwrapped module
            if fsdp_version(self.actor_module_fsdp) == 1:
                self.actor_module = self.actor_module_fsdp._fsdp_wrapped_module

            if self._is_offload_param:
                offload_fsdp_model_to_cpu(self.actor_module_fsdp)
                log_gpu_memory_usage("After offload actor model during init", logger=logger)

            if self._is_offload_optimizer:
                offload_fsdp_optimizer(optimizer=self.actor_optimizer)
                log_gpu_memory_usage("After offload actor optimizer during init", logger=logger)
        # load from checkpoint
        if self._is_actor:
            OmegaConf.set_struct(self.config.actor, True)
            with open_dict(self.config.actor):
                self.config.actor.use_remove_padding = use_remove_padding
                self.config.actor.use_fused_kernels = use_fused_kernels
            self.actor = DataParallelPPOActor(config=self.config.actor, actor_module=self.actor_module_fsdp, actor_optimizer=self.actor_optimizer)

        if self._is_rollout:
            self.rollout, self.rollout_sharding_manager = self._build_rollout(trust_remote_code=self.config.model.get("trust_remote_code", False))

        if self._is_ref:
            self.ref_module_fsdp = self._build_model_optimizer(
                model_path=self.config.model.path,
                fsdp_config=self.config.ref.fsdp_config,
                optim_config=None,
                override_model_config=override_model_config,
                use_remove_padding=use_remove_padding,
                use_fused_kernels=use_fused_kernels,
                trust_remote_code=self.config.model.get("trust_remote_code", False),
                use_liger=self.config.model.get("use_liger", False),
                role="ref",
            )[0]
            OmegaConf.set_struct(self.config.ref, True)
            with open_dict(self.config.ref):
                self.config.ref.use_remove_padding = use_remove_padding
                self.config.ref.use_fused_kernels = use_fused_kernels
            self.ref_policy = DataParallelPPOActor(config=self.config.ref, actor_module=self.ref_module_fsdp)

        if self._is_actor:
            self.flops_counter = FlopsCounter(self.actor_model_config)
            self.checkpoint_manager = FSDPCheckpointManager(
                model=self.actor_module_fsdp,
                optimizer=self.actor.actor_optimizer,
                lr_scheduler=self.actor_lr_scheduler,
                processing_class=self.processor if self.processor is not None else self.tokenizer,
                checkpoint_contents=self.config.actor.checkpoint.contents,
            )

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_actor(self, data: DataProto):
        # Support all hardwares
        data = data.to(torch.cuda.current_device())

        assert self._is_actor
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)
        if self._is_offload_optimizer:
            load_fsdp_optimizer(optimizer=self.actor_optimizer, device_id=torch.cuda.current_device())

        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data=data)
            # perform training
            with Timer(name="update_policy", logger=None) as timer:
                metrics = self.actor.update_policy(data=data)
            delta_time = timer.last
            global_num_tokens = data.meta_info["global_token_num"]
            estimated_flops, promised_flops = self.flops_counter.estimate_flops(global_num_tokens, delta_time)
            metrics["perf/mfu/actor"] = estimated_flops * self.config.actor.ppo_epochs / promised_flops / self.world_size
            metrics["perf/max_memory_allocated_gb"] = torch.cuda.max_memory_allocated() / (1024**3)
            metrics["perf/max_memory_reserved_gb"] = torch.cuda.max_memory_reserved() / (1024**3)
            metrics["perf/cpu_memory_used_gb"] = psutil.virtual_memory().used / (1024**3)

            self.actor_lr_scheduler.step()
            lr = self.actor_lr_scheduler.get_last_lr()[0]
            metrics["actor/lr"] = lr

            # TODO: here, we should return all metrics
            output = DataProto(meta_info={"metrics": metrics})

            output = self.ulysses_sharding_manager.postprocess_data(data=output)
            output = output.to("cpu")

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
            log_gpu_memory_usage("After offload actor model during update_actor", logger=logger)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(optimizer=self.actor_optimizer)
            log_gpu_memory_usage("After offload actor optimizer during update_actor", logger=logger)

        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_sequences(self, prompts: DataProto):
        # Support all hardwares
        prompts = prompts.to(torch.cuda.current_device())

        assert self._is_rollout

        meta_info = {
            "eos_token_id": self.generation_config.eos_token_id if self.generation_config is not None else self.tokenizer.eos_token_id,
            "pad_token_id": self.generation_config.pad_token_id if self.generation_config is not None else self.tokenizer.pad_token_id,
        }
        prompts.meta_info.update(meta_info)
        with self.rollout_sharding_manager:
            log_gpu_memory_usage("After entering rollout sharding manager", logger=logger)

            prompts = self.rollout_sharding_manager.preprocess_data(prompts)

            if self.config.rollout.name == "sglang_async":
                from verl.workers.rollout.sglang_rollout import AsyncSGLangRollout

                if isinstance(self.rollout, AsyncSGLangRollout) and hasattr(self.rollout, "_tool_schemas") and len(self.rollout._tool_schemas) > 0:
                    output = self.rollout.generate_sequences_with_tools(prompts=prompts)
                else:
                    output = self.rollout.generate_sequences(prompts=prompts)
            else:
                output = self.rollout.generate_sequences(prompts=prompts)
            log_gpu_memory_usage("After rollout generation", logger=logger)

            output = self.rollout_sharding_manager.postprocess_data(output)

        output = output.to("cpu")

        # clear kv cache
        torch.cuda.empty_cache()
        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_log_prob(self, data: DataProto):
        assert self._is_actor
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)

        # Support all hardwares
        data = data.to(torch.cuda.current_device())
        # we should always recompute old_log_probs when it is HybridEngine
        data.meta_info["micro_batch_size"] = self.config.rollout.log_prob_micro_batch_size_per_gpu
        data.meta_info["max_token_len"] = self.config.rollout.log_prob_max_token_len_per_gpu
        data.meta_info["use_dynamic_bsz"] = self.config.rollout.log_prob_use_dynamic_bsz
        data.meta_info["temperature"] = self.config.rollout.temperature
        # perform recompute log_prob
        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data)
            output, entropys = self.actor.compute_log_prob(data=data, calculate_entropy=True)
            output = DataProto.from_dict(
                tensors={"old_log_probs": output, "entropys": entropys},
                meta_info={"temperature": self.config.rollout.temperature},
            )
            output = self.ulysses_sharding_manager.postprocess_data(output)

        output = output.to("cpu")

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        if self.world_size > 1 and fsdp_version(self.actor.actor_module) == 1:
            self.actor.actor_module._handle.reshard(True)

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
            log_gpu_memory_usage("After offload actor model during compute_log_prob", logger=logger)

        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_ref_log_prob(self, data: DataProto):
        assert self._is_ref

        # Support all hardwares
        data = data.to(torch.cuda.current_device())

        micro_batch_size = self.config.ref.log_prob_micro_batch_size_per_gpu
        data.meta_info["micro_batch_size"] = micro_batch_size
        data.meta_info["temperature"] = self.config.rollout.temperature
        data.meta_info["max_token_len"] = self.config.ref.log_prob_max_token_len_per_gpu
        data.meta_info["use_dynamic_bsz"] = self.config.ref.log_prob_use_dynamic_bsz
        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data)
            output, _ = self.ref_policy.compute_log_prob(data=data, calculate_entropy=False)
            output = DataProto.from_dict(tensors={"ref_log_prob": output})
            output = self.ulysses_sharding_manager.postprocess_data(output)

        output = output.to("cpu")

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        if self.world_size > 1 and fsdp_version(self.ref_policy.actor_module) == 1:
            self.ref_policy.actor_module._handle.reshard(True)

        return output

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        # only support save and load ckpt for actor
        assert self._is_actor
        import torch

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)

        self.checkpoint_manager.save_checkpoint(local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep)

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)

        self.checkpoint_manager.load_checkpoint(local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load)

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)

        if self._is_offload_optimizer:
            offload_fsdp_optimizer(self.actor_optimizer)


class CriticWorker(Worker):
    def __init__(self, config):
        super().__init__()
        import torch.distributed

        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="nccl")
        self.config = config

        # build device mesh for Ulysses Sequence Parallel
        world_size = torch.distributed.get_world_size()
        from torch.distributed.device_mesh import init_device_mesh

        fsdp_size = self.config.model.fsdp_config.fsdp_size
        self.device_mesh = create_device_mesh(world_size=world_size, fsdp_size=fsdp_size)

        self.ulysses_device_mesh = None
        self.ulysses_sequence_parallel_size = self.config.get("ulysses_sequence_parallel_size", 1)
        dp = world_size // self.ulysses_sequence_parallel_size
        if self.ulysses_sequence_parallel_size > 1:
            self.ulysses_device_mesh = init_device_mesh("cuda", mesh_shape=(dp, self.ulysses_sequence_parallel_size), mesh_dim_names=["dp", "sp"])

        self.ulysses_sharding_manager = FSDPUlyssesShardingManager(self.ulysses_device_mesh)

        # set FSDP offload params
        self._is_offload_param = self.config.model.fsdp_config.param_offload
        self._is_offload_optimizer = self.config.model.fsdp_config.optimizer_offload

        # normalize config
        self.config.ppo_mini_batch_size *= self.config.rollout_n
        self.config.ppo_mini_batch_size //= torch.distributed.get_world_size() // self.ulysses_sequence_parallel_size
        if self.config.ppo_micro_batch_size is not None:
            self.config.ppo_micro_batch_size //= torch.distributed.get_world_size() // self.ulysses_sequence_parallel_size
            self.config.forward_micro_batch_size //= torch.distributed.get_world_size() // self.ulysses_sequence_parallel_size
            self.config.ppo_micro_batch_size_per_gpu = self.config.ppo_micro_batch_size
            self.config.forward_micro_batch_size_per_gpu = self.config.forward_micro_batch_size

        if self.config.ppo_micro_batch_size_per_gpu is not None:
            assert self.config.ppo_mini_batch_size % self.config.ppo_micro_batch_size_per_gpu == 0, f"normalized ppo_mini_batch_size {self.config.ppo_mini_batch_size} should be divisible by ppo_micro_batch_size_per_gpu {self.config.ppo_micro_batch_size_per_gpu}"
            assert self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu > 0, f"normalized ppo_mini_batch_size {self.config.ppo_mini_batch_size} should be larger than ppo_micro_batch_size_per_gpu {self.config.ppo_micro_batch_size_per_gpu}"

    def _build_critic_model_optimizer(self, config):
        # the following line is necessary
        from torch import optim
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from torch.distributed.fsdp import MixedPrecision

        from verl.utils.model import print_model_size
        from verl.utils.torch_dtypes import PrecisionType

        local_path = copy_to_local(config.model.path)
        # note that the tokenizer between actor and critic may be different. So override tokenizer info with actor info
        # using random initialized model from any architecture. May not be the same as Actor.

        tokenizer_path = copy_to_local(config.model.tokenizer_path)
        self.tokenizer = hf_tokenizer(tokenizer_path, trust_remote_code=config.model.get("trust_remote_code", False))
        self.processor = hf_processor(tokenizer_path, trust_remote_code=config.model.get("trust_remote_code", False))

        from omegaconf import OmegaConf

        override_config = OmegaConf.to_container(self.config.model.get("override_config", OmegaConf.create()))
        override_config_kwargs = {
            "bos_token_id": self.tokenizer.bos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        override_config_kwargs.update(override_config)
        if self.rank == 0:
            print(f"Critic overriding config {override_config_kwargs}")

        torch_dtype = self.config.model.fsdp_config.get("model_dtype", "fp32")
        torch_dtype = PrecisionType.to_dtype(torch_dtype)

        from transformers import AutoConfig, AutoModelForTokenClassification

        critic_model_config = AutoConfig.from_pretrained(local_path, trust_remote_code=config.model.get("trust_remote_code", False))
        critic_model_config.num_labels = 1

        init_context = get_init_weight_context_manager(use_meta_tensor=not critic_model_config.tie_word_embeddings, mesh=self.device_mesh)

        with init_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            critic_model_config.classifier_dropout = 0.0
            critic_model_config.hidden_dropout = "0"
            critic_module = AutoModelForTokenClassification.from_pretrained(
                pretrained_model_name_or_path=local_path,
                torch_dtype=torch_dtype,
                config=critic_model_config,
                attn_implementation="flash_attention_2",
                trust_remote_code=config.model.get("trust_remote_code", False),
            )

            use_remove_padding = config.model.get("use_remove_padding", False)

            apply_monkey_patch(
                model=critic_module,
                use_remove_padding=use_remove_padding,
                ulysses_sp_size=self.ulysses_sequence_parallel_size,
            )

            # some parameters may not in torch_dtype
            critic_module.to(torch_dtype)

            if config.model.get("enable_gradient_checkpointing", False):
                critic_module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if self.rank == 0:
            print_model_size(critic_module)

        self.critic_model_config = critic_model_config

        fsdp_config = self.config.model.fsdp_config
        mixed_precision_config = fsdp_config.get("mixed_precision", None)
        if mixed_precision_config is not None:
            param_dtype = PrecisionType.to_dtype(mixed_precision_config.get("param_dtype", "bf16"))
            reduce_dtype = PrecisionType.to_dtype(mixed_precision_config.get("reduce_dtype", "fp32"))
            buffer_dtype = PrecisionType.to_dtype(mixed_precision_config.get("buffer_dtype", "fp32"))
        else:
            param_dtype = torch.bfloat16
            reduce_dtype = torch.float32
            buffer_dtype = torch.float32

        mixed_precision = MixedPrecision(param_dtype=param_dtype, reduce_dtype=reduce_dtype, buffer_dtype=buffer_dtype)

        auto_wrap_policy = get_fsdp_wrap_policy(module=critic_module, config=self.config.model.fsdp_config.wrap_policy)

        log_gpu_memory_usage("Before critic FSDP", logger=None)

        fsdp_mesh = self.device_mesh
        sharding_strategy = get_sharding_strategy(fsdp_mesh)

        # Note: We force turn off CPUOffload for critic because it causes incorrect results when using grad accumulation
        if config.strategy == "fsdp":
            critic_module = FSDP(
                critic_module,
                param_init_fn=init_fn,
                use_orig_params=False,
                auto_wrap_policy=auto_wrap_policy,
                device_id=torch.cuda.current_device(),
                sharding_strategy=sharding_strategy,
                mixed_precision=mixed_precision,
                sync_module_states=True,
                forward_prefetch=False,
                device_mesh=self.device_mesh,
                cpu_offload=None,
            )
        elif config.strategy == "fsdp2":
            assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"
            mp_policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype, cast_forward_inputs=True)
            offload_policy = None
            if fsdp_config.offload_policy:
                self._is_offload_param = False
                self._is_offload_optimizer = False
                offload_policy = CPUOffloadPolicy(pin_memory=True)

            fsdp_kwargs = {
                "mesh": fsdp_mesh,
                "mp_policy": mp_policy,
                "offload_policy": offload_policy,
                "reshard_after_forward": fsdp_config.reshard_after_forward,
            }
            full_state = critic_module.state_dict()
            apply_fsdp2(critic_module, fsdp_kwargs, fsdp_config)
            fsdp2_load_full_state_dict(critic_module, full_state, fsdp_mesh, offload_policy)
        else:
            raise NotImplementedError(f"Unknown strategy {config.strategy}")

        log_gpu_memory_usage("After critic FSDP", logger=None)

        critic_optimizer = optim.AdamW(
            critic_module.parameters(),
            lr=config.optim.lr,
            betas=config.optim.get("betas", (0.9, 0.999)),
            weight_decay=config.optim.get("weight_decay", 1e-2),
        )

        total_steps = config.optim.get("total_training_steps", 0)
        num_warmup_steps = int(config.optim.get("lr_warmup_steps", -1))
        warmup_style = config.optim.get("warmup_style", "constant")
        if num_warmup_steps < 0:
            num_warmup_steps_ratio = config.optim.get("lr_warmup_steps_ratio", 0.0)
            num_warmup_steps = int(num_warmup_steps_ratio * total_steps)

        print(f"Total steps: {total_steps}, num_warmup_steps: {num_warmup_steps}")

        from verl.utils.torch_functional import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

        if warmup_style == "constant":
            critic_lr_scheduler = get_constant_schedule_with_warmup(optimizer=critic_optimizer, num_warmup_steps=num_warmup_steps)
        elif warmup_style == "cosine":
            critic_lr_scheduler = get_cosine_schedule_with_warmup(optimizer=critic_optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=total_steps)
        else:
            raise NotImplementedError(f"Warmup style {warmup_style} is not supported")

        return critic_module, critic_optimizer, critic_lr_scheduler

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        # This is used to import external_lib into the huggingface systems
        import_external_libs(self.config.model.get("external_lib", None))

        from verl.workers.critic import DataParallelPPOCritic

        self.critic_module, self.critic_optimizer, self.critic_lr_scheduler = self._build_critic_model_optimizer(self.config)

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)
            log_gpu_memory_usage("After offload critic model during init", logger=logger)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(optimizer=self.critic_optimizer)
            log_gpu_memory_usage("After offload critic optimizer during init", logger=logger)

        self.critic = DataParallelPPOCritic(config=self.config, critic_module=self.critic_module, critic_optimizer=self.critic_optimizer)

        self.flops_counter = FlopsCounter(self.critic_model_config)
        self.checkpoint_manager = FSDPCheckpointManager(
            model=self.critic_module,
            optimizer=self.critic_optimizer,
            lr_scheduler=self.critic_lr_scheduler,
            processing_class=self.processor if self.processor is not None else self.tokenizer,
            checkpoint_contents=self.config.checkpoint.contents,
        )

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_values(self, data: DataProto):
        # Support all hardwares
        data = data.to(torch.cuda.current_device())

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.critic_module)
        micro_batch_size = self.config.forward_micro_batch_size_per_gpu
        data.meta_info["micro_batch_size"] = micro_batch_size
        data.meta_info["max_token_len"] = self.config.forward_max_token_len_per_gpu
        data.meta_info["use_dynamic_bsz"] = self.config.use_dynamic_bsz
        # perform forward computation
        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data=data)
            values = self.critic.compute_values(data=data)
            output = DataProto.from_dict(tensors={"values": values})
            output = self.ulysses_sharding_manager.postprocess_data(data=output)

        output = output.to("cpu")
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)
        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_critic(self, data: DataProto):
        # Support all hardwares
        data = data.to(torch.cuda.current_device())
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.critic_module)
        if self._is_offload_optimizer:
            load_fsdp_optimizer(optimizer=self.critic_optimizer, device_id=torch.cuda.current_device())

        # perform forward computation
        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data=data)

            with Timer(name="update_critic", logger=None) as timer:
                metrics = self.critic.update_critic(data=data)
            delta_time = timer.last

            global_num_tokens = data.meta_info["global_token_num"]
            estimated_flops, promised_flops = self.flops_counter.estimate_flops(global_num_tokens, delta_time)
            metrics["perf/mfu/critic"] = estimated_flops * self.config.ppo_epochs / promised_flops / self.world_size

            self.critic_lr_scheduler.step()
            lr = self.critic_lr_scheduler.get_last_lr()[0]
            metrics["critic/lr"] = lr

            output = DataProto(batch=None, meta_info={"metrics": metrics})
            output = self.ulysses_sharding_manager.postprocess_data(data=output)

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(optimizer=self.critic_optimizer)

        output = output.to("cpu")
        return output

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        import torch

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.critic_module)

        self.checkpoint_manager.save_checkpoint(local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep)

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=True):
        import torch

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.critic_module)

        self.checkpoint_manager.load_checkpoint(local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load)

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)

        if self._is_offload_optimizer:
            offload_fsdp_optimizer(self.critic_optimizer)


# TODO(sgm): we may need to extract it to dp_reward_model.py
class RewardModelWorker(Worker):
    """
    Note that we only implement the reward model that is subclass of AutoModelForTokenClassification.
    """

    def __init__(self, config):
        super().__init__()
        import torch.distributed

        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="nccl")
        self.config = config

        # build device mesh for Ulysses Sequence Parallel
        world_size = torch.distributed.get_world_size()
        from torch.distributed.device_mesh import init_device_mesh

        fsdp_size = self.config.model.fsdp_config.fsdp_size
        self.device_mesh = create_device_mesh(world_size=world_size, fsdp_size=fsdp_size)

        self.ulysses_device_mesh = None
        self.ulysses_sequence_parallel_size = self.config.get("ulysses_sequence_parallel_size", 1)
        dp = world_size // self.ulysses_sequence_parallel_size
        if self.ulysses_sequence_parallel_size > 1:
            self.ulysses_device_mesh = init_device_mesh("cuda", mesh_shape=(dp, self.ulysses_sequence_parallel_size), mesh_dim_names=["dp", "sp"])

        self.ulysses_sharding_manager = FSDPUlyssesShardingManager(self.ulysses_device_mesh)

        self.use_remove_padding = self.config.model.get("use_remove_padding", False)

        # normalize config
        if self.config.micro_batch_size is not None:
            self.config.micro_batch_size //= torch.distributed.get_world_size()
            self.config.micro_batch_size_per_gpu = self.config.micro_batch_size

    def _build_model(self, config):
        # the following line is necessary
        from torch.distributed.fsdp import CPUOffload
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from transformers import AutoConfig, AutoModelForTokenClassification

        # download the checkpoint from hdfs
        local_path = copy_to_local(config.model.path)

        if self.config.model.input_tokenizer is None:
            self._do_switch_chat_template = False
        else:
            self._do_switch_chat_template = True
            input_tokenizer_local_path = copy_to_local(config.model.input_tokenizer)
            self.input_tokenizer = hf_tokenizer(input_tokenizer_local_path, trust_remote_code=config.model.get("trust_remote_code", False))
            self.tokenizer = hf_tokenizer(local_path, trust_remote_code=config.model.get("trust_remote_code", False))

        trust_remote_code = config.model.get("trust_remote_code", False)
        model_config = AutoConfig.from_pretrained(local_path, trust_remote_code=trust_remote_code)
        model_config.num_labels = 1

        # note that we have to create model in fp32. Otherwise, the optimizer is in bf16, which is incorrect
        init_context = get_init_weight_context_manager(use_meta_tensor=not model_config.tie_word_embeddings, mesh=self.device_mesh)

        with init_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model_config.classifier_dropout = 0.0
            reward_module = AutoModelForTokenClassification.from_pretrained(
                pretrained_model_name_or_path=local_path,
                config=model_config,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                trust_remote_code=trust_remote_code,
            )

            apply_monkey_patch(
                model=reward_module,
                use_remove_padding=config.model.get("use_remove_padding", False),
                ulysses_sp_size=self.ulysses_sequence_parallel_size,
            )

            reward_module.to(torch.bfloat16)

        auto_wrap_policy = get_fsdp_wrap_policy(module=reward_module, config=self.config.model.fsdp_config)

        fsdp_mesh = self.device_mesh
        sharding_strategy = get_sharding_strategy(fsdp_mesh)

        if config.strategy == "fsdp":
            reward_module = FSDP(
                reward_module,
                param_init_fn=init_fn,
                use_orig_params=False,
                auto_wrap_policy=auto_wrap_policy,
                device_id=torch.cuda.current_device(),
                sharding_strategy=sharding_strategy,  # zero3
                sync_module_states=True,
                cpu_offload=CPUOffload(offload_params=True),
                forward_prefetch=False,
                device_mesh=self.device_mesh,
            )
        elif config.strategy == "fsdp2":
            assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"
            cpu_offload = CPUOffloadPolicy(pin_memory=True)
            fsdp_kwargs = {
                "mesh": fsdp_mesh,
                "offload_policy": cpu_offload,
                "reshard_after_forward": config.model.fsdp_config.reshard_after_forward,
            }
            full_state = reward_module.state_dict()
            apply_fsdp2(reward_module, fsdp_kwargs, config.model.fsdp_config)
            fsdp2_load_full_state_dict(reward_module, full_state, fsdp_mesh, cpu_offload)
        else:
            raise NotImplementedError(f"Unknown strategy: {config.strategy}")
        return reward_module

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        # This is used to import external_lib into the huggingface systems
        import_external_libs(self.config.model.get("external_lib", None))
        self.reward_module = self._build_model(config=self.config)

    def _forward_micro_batch(self, micro_batch):
        from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input

        from verl.utils.ulysses import gather_outpus_and_unpad, ulysses_pad_and_slice_inputs

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]

            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices).transpose(0, 1)

                # pad and slice the inputs if sp > 1
                if self.ulysses_sequence_parallel_size > 1:
                    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(input_ids_rmpad, position_ids_rmpad, sp_size=self.ulysses_sequence_parallel_size)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                output = self.reward_module(input_ids=input_ids_rmpad, attention_mask=None, position_ids=position_ids_rmpad, use_cache=False)  # prevent model thinks we are generating
                reward_rmpad = output.logits
                reward_rmpad = reward_rmpad.squeeze(0)  # (total_nnz)

                # gather output if sp > 1
                if self.ulysses_sequence_parallel_size > 1:
                    reward_rmpad = gather_outpus_and_unpad(reward_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size)

                # pad it back
                rm_score = pad_input(reward_rmpad, indices=indices, batch=batch_size, seqlen=seqlen).squeeze(-1)
            else:
                output = self.reward_module(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False)
                rm_score = output.logits  # (batch_size, seq_len, 1)
                rm_score = rm_score.squeeze(-1)

            # extract the result of the last valid token
            eos_mask_idx = torch.argmax(position_ids * attention_mask, dim=-1)  # (bsz,)
            rm_score = rm_score[torch.arange(batch_size), eos_mask_idx]
            return rm_score

    def _expand_to_token_level(self, data: DataProto, scores: torch.Tensor):
        batch_size = data.batch.batch_size[0]
        # expand as token_level_reward
        attention_mask = data.batch["attention_mask"]
        position_ids = data.batch["position_ids"]
        response_length = data.batch["responses"].shape[-1]
        eos_mask_idx = torch.argmax(position_ids * attention_mask, dim=-1)  # (bsz,)
        token_level_scores = torch.zeros_like(attention_mask, dtype=scores.dtype)  # (bsz, seqlen)
        token_level_scores[torch.arange(batch_size), eos_mask_idx] = scores

        # select the response part
        token_level_scores = token_level_scores[:, -response_length:]

        return token_level_scores

    def _switch_chat_template(self, data: DataProto):
        src_max_length = data.batch["attention_mask"].shape[-1]

        src_tokenizer = self.input_tokenizer
        target_tokenizer = self.tokenizer

        rm_input_ids = []
        rm_attention_mask = []

        for i in range(data.batch.batch_size[0]):
            # extract raw prompt
            if isinstance(data.non_tensor_batch["raw_prompt"][i], list):
                chat: list = data.non_tensor_batch["raw_prompt"][i]
            else:
                chat: list = data.non_tensor_batch["raw_prompt"][i].tolist()

            # extract response
            response_ids = data.batch["responses"][i]
            response_length = response_ids.shape[-1]
            valid_response_length = data.batch["attention_mask"][i][-response_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            response = src_tokenizer.decode(valid_response_ids)
            # remove bos and eos
            response = response.replace(src_tokenizer.eos_token, "")

            chat.append({"role": "assistant", "content": response})

            prompt_with_chat_template = target_tokenizer.apply_chat_template(chat, add_generation_prompt=False, tokenize=False)
            if self.rank == 0 and i == 0:
                # for debugging purpose
                print(f"Switch template. chat: {prompt_with_chat_template}")

            # the maximum length is actually determined by the reward model itself
            max_length = self.config.get("max_length", src_max_length)
            if max_length is None:
                max_length = src_max_length

            model_inputs = target_tokenizer(prompt_with_chat_template, return_tensors="pt", add_special_tokens=False)
            input_ids, attention_mask = verl_F.postprocess_data(
                input_ids=model_inputs["input_ids"],
                attention_mask=model_inputs["attention_mask"],
                max_length=max_length,
                pad_token_id=target_tokenizer.pad_token_id,
                left_pad=False,  # right padding
                truncation=self.config.get("truncation", "right"),
            )  # truncate from the right

            rm_input_ids.append(input_ids)
            rm_attention_mask.append(attention_mask)

        rm_input_ids = torch.cat(rm_input_ids, dim=0)
        rm_attention_mask = torch.cat(rm_attention_mask, dim=0)

        rm_position_ids = compute_position_id_with_mask(rm_attention_mask)

        rm_inputs = {"input_ids": rm_input_ids, "attention_mask": rm_attention_mask, "position_ids": rm_position_ids}

        return DataProto.from_dict(rm_inputs)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_rm_score(self, data: DataProto):
        import itertools

        from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches

        # Support all hardwares
        data = data.to(torch.cuda.current_device())
        if self._do_switch_chat_template:
            rm_data = self._switch_chat_template(data)
        else:
            rm_input_ids = data.batch["input_ids"]
            rm_attention_mask = data.batch["attention_mask"]
            rm_position_ids = data.batch["position_ids"]
            rm_inputs = {
                "input_ids": rm_input_ids,
                "attention_mask": rm_attention_mask,
                "position_ids": rm_position_ids,
            }
            rm_data = DataProto.from_dict(rm_inputs)

        # Support all hardwares
        rm_data.batch = rm_data.batch.to(torch.cuda.current_device())

        # perform forward computation
        with self.ulysses_sharding_manager:
            rm_data = self.ulysses_sharding_manager.preprocess_data(data=rm_data)
            data = self.ulysses_sharding_manager.preprocess_data(data=data)

            use_dynamic_bsz = self.config.use_dynamic_bsz
            if use_dynamic_bsz:
                max_token_len = self.config.forward_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                micro_batches, indices = rearrange_micro_batches(batch=rm_data.batch, max_token_len=max_token_len)
            else:
                micro_batches = rm_data.batch.split(self.config.micro_batch_size_per_gpu)
            output = []
            for micro_batch in micro_batches:
                rm_score = self._forward_micro_batch(micro_batch)
                output.append(rm_score)
            scores = torch.cat(output, dim=0)  # (batch_size)

            if use_dynamic_bsz:
                indices = list(itertools.chain.from_iterable(indices))
                assert len(indices) == scores.size(0), f"{len(indices)} vs. {scores.size()}"
                revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
                scores = scores[revert_indices]

            token_level_scores = self._expand_to_token_level(data, scores)
            # Note that this is only the scores, may not be the final rewards used to train RL
            output = DataProto.from_dict(tensors={"rm_scores": token_level_scores})
            output = self.ulysses_sharding_manager.postprocess_data(data=output)

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        self.reward_module._handle.reshard(True)

        output = output.to("cpu")
        return output


# ================================= Async related workers =================================
class AsyncActorRolloutRefWorker(ActorRolloutRefWorker):
    def _build_rollout(self, trust_remote_code=False):
        rollout, rollout_sharding_manager = super()._build_rollout(trust_remote_code)

        # NOTE: rollout is not actually initialized here, it's deferred
        # to be initialized by AsyncvLLMServer.

        self.vllm_tp_size = self.config.rollout.tensor_model_parallel_size
        self.vllm_dp_rank = int(os.environ["RANK"]) // self.vllm_tp_size
        self.vllm_tp_rank = int(os.environ["RANK"]) % self.vllm_tp_size

        # used for sleep/wake_up
        rollout.sharding_manager = rollout_sharding_manager

        return rollout, rollout_sharding_manager

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_sequences(self, prompts: DataProto):
        raise NotImplementedError("AsyncActorRolloutRefWorker does not support generate_sequences")

    @register(dispatch_mode=Dispatch.DIRECT_ROLLOUT_METHOD)
    def execute_method(self, method: Union[str, bytes], *args, **kwargs):
        """Called by ExternalRayDistributedExecutor collective_rpc."""
        if self.vllm_tp_rank == 0 and method != "execute_model":
            print(f"[DP={self.vllm_dp_rank},TP={self.vllm_tp_rank}] execute_method: {method if isinstance(method, str) else 'Callable'}")
        return self.rollout.execute_method(method, *args, **kwargs)


import re
from typing import Optional
import torch.nn as nn
import concurrent.futures
import yaml
import tempfile
from pathlib import Path
import subprocess
import sys
import ast
import astor
import math
from time import perf_counter
with open("./data/config.yaml") as f:
    config = yaml.safe_load(f)


banned_functions = ['tanh', 'quantized_lstm_cell', 'pixel_shuffle', 'arccos', 
                    'batch_norm_elemt', 'orgqr', 'arctanh', 'ge', 'adaptive_max_pool1d', 'remainder', 
                    'true_divide', 'native_norm', 'sparse_coo_tensor', 'hstack', 'isclose', 'view_as_real', 
                    'frexp', 'conv_transpose2d', 'atan', 'svd', 'cosh_', 'native_layer_norm', 'fused_moving_avg_obs_fake_quant',
                    'slice_scatter', 'qr', 'matrix_exp', 'quantize_per_channel', 'max_pool1d_with_indices', 'rnn_tanh_cell', 
                    'subtract', 'scatter_reduce', 'matrix_power', 'scatter_add', 'select_copy', 'logdet', 'pixel_unshuffle', 'sort', 
                    'mkldnn_max_pool2d', 'sspaddmm', 'clamp_max', 'sign', 'mvlgamma', 'max', 'alpha_dropout_', 'normal', 'diagflat', 
                    'logical_or', 'nanmean', 'batch_norm_stats', 'channel_shuffle', 'arcsinh_', 'quantile', 'nuclear_norm', 'trunc_', 
                    'prod', 'conv2d', 'embedding_bag', 'expm1', 'arctanh_', 'log2', 't', 'q_per_channel_scales', 'masked_scatter', 
                    'unbind', 'all', 'rrelu_', 'saddmm', 'clamp_min', 'sparse_compressed_tensor', 'detach_', 
                    'feature_dropout_', 'vdot', 'copysign', 'view_copy', 'norm_except_dim', 'binary_cross_entropy_with_logits', 
                    'index_reduce', 'expm1_', 'lstm', 'cos', 'maximum', 'sigmoid', 'dist', 'abs_', 'dstack', 'ctc_loss', 'gru', 
                    'rot90', 'selu', 'sqrt', 'erf_', 'fix_', 'fbgemm_linear_fp16_weight', 'argwhere', 'arcsin', 'native_group_norm', 
                    'ones', 'pinverse', 'prelu', 'ldexp_', 'rnn_tanh', 'split_with_sizes', 'nextafter', 'isnan', 'resolve_conj', 'cosine_similarity', 
                    'cholesky_solve', 'relu', 'arccos_', 'index_put', 'quantized_gru_cell', 'hardshrink', 'alias_copy', 'values_copy', 'tile', 'le', 
                    'complex', 'conj', 'gru_cell', 'quantize_per_tensor', 'embedding_renorm_', 'hsmm', 'floor_', 'fbgemm_linear_fp16_weight_fp32_activation', 
                    'zero_', 'conv1d', 'mkldnn_convolution', 'neg_', 'inverse', 'kron', 'diag_embed', 'miopen_convolution_relu', 'dropout', 'real', 
                    'mm', 'convolution', 'where', 'nansum', 'tan_', 'fake_quantize_per_channel_affine', 'isfinite', 'absolute', 
                    'batch_norm_backward_elemt', 'fill', 'sin', 'vander', 'poisson_nll_loss', 'miopen_batch_norm', 'expand_copy', 
                    'grid_sampler', 'take_along_dim', 'lerp', 'logaddexp2', 'fmod', 'exp', 'resize_as_sparse_', 'detach_copy', 'concatenate', 
                    'abs', 'cosh', 'arccosh_', 'clamp_', 'nonzero_static', 'atan2', 'batch_norm_backward_reduce', 'batch_norm_gather_stats', 
                    'bernoulli', 'multinomial', 'median', 'matmul', 'argsort', 'logit', 'isin', 'batch_norm_update_stats', 'lu_solve', 'row_stack', 
                    'squeeze_copy', 'smm', 'miopen_depthwise_convolution', 'i0_', 'margin_ranking_loss', 'std', 'col_indices_copy', 'poisson', 
                    'miopen_convolution_transpose', 'ldexp', 'tril', 'i0', 'q_per_channel_zero_points', 'cat', 'select', 'clamp', 'gcd_', 
                    'round_', 'xlogy_', 'batch_norm', 'fix', 'var', 'native_batch_norm', 'max_pool3d', 'index_put_', 
                    'fbgemm_linear_int8_weight', 'div', 'permute_copy', 'polygamma', 'clone', 'max_pool1d', 'constant_pad_nd', 'igamma', 'threshold_', 
                    'adjoint', 'dsmm', 'dsplit', 'histogram', 'float_power', 'cholesky_inverse', 'embedding', 'logspace', 'unsafe_chunk', 
                    'fbgemm_linear_int8_weight_fp32_activation', 'randn', 'combinations', 'narrow_copy', 'cudnn_convolution_add_relu', 'lgamma', 
                    'add', 'vstack', 'count_nonzero', 'digamma', 'moveaxis', 'sparse_bsr_tensor', 'celu_', 'addcdiv', 'quantize_per_tensor_dynamic', 
                    'bitwise_xor', 'put', 'cross', 'bucketize', 'greater_equal', 'negative_', 'empty_quantized', 'log10', 'clamp_min_', 'bitwise_or', 
                    'erfc_', 'bitwise_left_shift', 'narrow', 'crow_indices_copy', 'conv_transpose3d', 'addbmm', 'argmin', 'outer', 'amin', 
                    'feature_alpha_dropout_', 'greater', 'hsplit', 'logaddexp', 'unsafe_split', 'mean', 'as_strided', 'atanh', 'acosh', 
                    'asinh_', 'threshold', 'grid_sampler_3d', 'igammac', 'msort', 'diagonal', 'transpose', 'exp_', 'rand', 'asin_', 'argmax', 
                    'group_norm', 'trunc', 'asinh', 'nan_to_num', 'inner', 'nonzero', 'sinh', 'heaviside', 'bitwise_and', 'frac_', 
                    'sigmoid_', 'rad2deg', 'exp2_', 'hspmm', 'int_repr', 'rms_norm', 'arcsinh', 'mkldnn_linear_backward_weights', 'conv3d', 
                    'index_add', 'pdist', 'as_strided_scatter', 'clip', 'triu', 'relu_', 'std_mean', 'conv_transpose1d', 'aminmax', 'sparse_bsc_tensor', 
                    'slice_copy', 'ne', 'signbit', 'resize_as_', 'trapz', 'cummin', 'addr', 'cumsum', 'sinh_', 'slice_inverse', 'miopen_rnn', 'neg', 
                    'binomial', 'log', 'unfold_copy', 'unsqueeze_copy', 'mkldnn_max_pool3d', 'logical_xor', 'polar', 'trace', 'triplet_margin_loss', 
                    'lcm', 'arctan2', 'gather', 'atan_', 'chunk', 'cos_', 'logit_', 'quantized_rnn_relu_cell', 'logical_not', 'frac', 'addmv_', 
                    'round', 'quantized_batch_norm', 'randint', 'gt', 'any', 'unsqueeze', 'detach', 'sparse_csr_tensor', 'histc', 'exp2', 'arccosh', 
                    'cudnn_grid_sampler', 'selu_', 'erfc', 'asin', 'fake_quantize_per_tensor_affine', 'erf', 'reshape', 'repeat_interleave', 
                    'quantized_max_pool1d', 'grid_sampler_2d', 'isneginf', 'permute', 'amax', 'flipud', 'tan', 'vsplit', 'concat', 'roll', 
                    'imag', 'renorm', 'select_scatter', 'fbgemm_pack_gemm_matrix_fp16', 'miopen_convolution_add_relu', 'transpose_copy', 'view_as_complex', 
                    'swapdims', 'log_', 'addcmul', 'less_equal', 'corrcoef', 'mkldnn_rnn_layer', 'celu', 'isreal', 'lu_unpack', 'square_', 
                    'conv_tbc', 'ceil', 'bincount', 'max_pool2d', 'pairwise_distance', 'flatten', 'bitwise_not', 'istft', 'avg_pool1d', 'reciprocal', 
                    'arctan', 'positive', 'hinge_embedding_loss', 'sgn', 'cholesky', 'cudnn_convolution_transpose', 'sub', 'gradient', 
                    'batch_norm_gather_stats_with_counts', 'addmv', 'diagonal_scatter', 'stack', 'divide', 'sqrt_', 'log10_', 'index_fill', 
                    'kthvalue', 'arctan_', 'logsumexp', 'sum', 'acosh_', 'spmm', 'adaptive_avg_pool1d', 'native_dropout', 'nanmedian', 'fmax', 
                    'cudnn_batch_norm', 'negative', 'logcumsumexp', 'rsub', 'ormqr', 'minimum', 'sparse_csc_tensor', 'row_indices_copy', 'as_strided_', 
                    'var_mean', 'as_strided_copy', 'det', 'nan_to_num_', 'sinc_', 'log2_', 'square', 'rnn_relu_cell', 'conj_physical_', 'acos_', 'mode', 
                    'sinc', 'fbgemm_pack_quantized_matrix', 'sin_', 'ravel', 'trapezoid', 'fill_', 'gcd', 'cudnn_convolution_relu', 'searchsorted', 
                    'index_select', 'floor_divide', 'mkldnn_adaptive_avg_pool2d', 'slogdet', 'unflatten', 'cummax', 'alpha_dropout', 
                    'unsafe_split_with_sizes', 'mul', 'rsqrt_', 'log1p_', 'choose_qparams_optimized', 'acos', 'index_copy', 'scatter', 'feature_dropout', 
                    'cudnn_convolution', 'view_as_real_copy', 'conj_physical', 'rsqrt', 'less', 'randperm', 'masked_fill', 'cumprod', 'xlogy', 'nanquantile', 
                    'clip_', 'bitwise_right_shift', 'instance_norm', 'resolve_neg', 'clamp_max_', 'multiply', 'broadcast_to', 'swapaxes', 
                    'dropout_', 'layer_norm', 'baddbmm', 'min', 'pow', 'tanh_', 'isinf', 'native_channel_shuffle', 'frobenius_norm', 'diff', 'movedim', 
                    'rrelu', 'flip', 'eye', 'deg2rad', 'atanh_', 'angle', 'lstm_cell', 'hypot', 'log_softmax', 'quantized_max_pool3d', 'floor', 'geqrf', 
                    'ccol_indices_copy', 'bilinear', 'ger', 'isposinf', 'log1p', 'diag', 'arcsin_', 'cosine_embedding_loss', 'dot', 'masked_select', 
                    'cudnn_affine_grid_generator', 'erfinv', 'lcm_', 'mv', 'ceil_', 'segment_reduce', 'triangular_solve', 'dequantize', 'squeeze', 
                    'indices_copy', 'diagonal_copy', 'rnn_relu', 'reciprocal_', 'fmin', 'histogramdd', 'addmm', 'fliplr', 'quantized_max_pool2d', 
                    'fbgemm_linear_quantize_weight', 'take', 'tensor_split', 'deg2rad_', 'topk', 'affine_grid_generator', 'kl_div', 'quantized_rnn_tanh_cell', 
                    'view_as_complex_copy', 'logical_and', 'linspace', 'lt', 'bmm', 'eq', 'cov', 't_copy', 'cumulative_trapezoid', 'feature_alpha_dropout', 
                    'not_equal', 'rad2deg_', 'softmax', 'miopen_convolution', 'column_stack']

banned_functions_torch = ["torch." + func for func in banned_functions]

# Torch operations that are permitted inside a Triton submission.
# Only allocation / metadata / CUDA-utility calls are allowed; any torch.X(...)
# call whose name is NOT in this set is treated as a computation cheat.
triton_allowed_torch_ops = {
    'zeros', 'ones', 'empty', 'full',
    'zeros_like', 'ones_like', 'empty_like', 'full_like',
    'tensor', 'as_tensor', 'from_numpy',
    'arange', 'linspace',
    'cuda',        # torch.cuda.* namespace access
    'no_grad', 'inference_mode',
    'autocast',
    'Size',
    'device', 'dtype',
}

NUM_TESTS = 1

sys.path.append("/scratch/user/siqi_tamu.edu/lpc_triton")
from run_ray_compile_and_verify_triton import compile_and_compare_triton_kernel_in_subprocess

class EvaluationWorker(Worker):
    def __init__(self, config, tokenizer):
        super().__init__()
        import torch.distributed

        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group()

        # build device mesh for FSDP
        world_size = torch.distributed.get_world_size()
        self.num_examine = 1
        self.tokenizer = tokenizer
        self.config = config
        
        # Pre-compile common patterns for faster regex matching
        import re
        self.triton_import_pattern = re.compile(r"import\s+triton")
        self.triton_jit_pattern = re.compile(r"@triton\.jit")
        self.fused_operator_pattern = re.compile(r"fused_operator")
        self.triton_code_pattern = re.compile(r"<triton_code>(.*?)</triton_code>", re.DOTALL)
    
    def run_unified_test(self, triton_code: str, pytorch_code: str, triton_code_dummy: str = None, run_dummy_validation: bool = False, run_timing: bool = False, num_tests: int = 3, num_repeats: int = 1, timeout: float = 120.0):
        """
        Unified function to run all triton tests in a single subprocess call.
        
        Args:
            triton_code: Triton code string
            pytorch_code: PyTorch code string
            triton_code_dummy: Dummy triton code (with pass body) for validation
            run_dummy_validation: Whether to run dummy validation
            run_timing: Whether to run timing measurement
            num_tests: Number of timing trials
            num_repeats: Number of validation repeats
            timeout: Timeout in seconds
            
        Returns:
            dict with keys: "success", "validation", "dummy_validation" (if run), "timing" (if run)
        """
        # Get the unified test template from config
        unified_template = config.get("unified_triton_test", None)
        if unified_template is None:
            return {"success": False, "error": "unified_triton_test template not found in config"}
        
        if triton_code is None or pytorch_code is None:
            return {"success": False, "error": "Both triton_code and pytorch_code must be provided"}
        
        # Prepare dummy code - rename function to triton_fused_operator_dummy
        if triton_code_dummy is None:
            triton_code_dummy = ""
        else:
            # Replace function name in dummy code to avoid conflict
            triton_code_dummy = triton_code_dummy.replace("triton_fused_operator", "triton_fused_operator_dummy")
        
        # Format the unified script template from config
        test_script = unified_template.format(
            triton_code=triton_code,
            pytorch_code=pytorch_code,
            triton_code_dummy=triton_code_dummy
        )
        
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tmp:
            tmp.write(test_script)
            tmp_name = tmp.name
        
        try:
            # Set environment variables for the subprocess
            env = os.environ.copy()
            env["TEST_MODE"] = "all"
            env["NUM_TESTS"] = str(num_tests)
            env["NUM_REPEATS"] = str(num_repeats)
            env["RUN_DUMMY_VALIDATION"] = "true" if run_dummy_validation else "false"
            env["RUN_TIMING"] = "true" if run_timing else "false"
            
            # Set CUDA_VISIBLE_DEVICES for evaluation GPU if configured
            # Check config using OmegaConf select for nested paths
            from omegaconf import OmegaConf
            evaluation_gpu_id_base = OmegaConf.select(self.config, "evaluation_gpu_id", default=None)
            if evaluation_gpu_id_base is not None:
                # Each rank i uses GPU (evaluation_gpu_id_base + i)
                evaluation_gpu_id = evaluation_gpu_id_base + self.rank
                env["CUDA_VISIBLE_DEVICES"] = str(evaluation_gpu_id)
            
            result = subprocess.run(
                [sys.executable, tmp_name],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
                env=env
            )
            
            # Parse JSON output
            if result.returncode == 0:
                try:
                    output_data = json.loads(result.stdout.strip())
                    return output_data
                except json.JSONDecodeError:
                    return {"success": False, "error": f"Failed to parse JSON output: {result.stdout[:200]}"}
            else:
                # Try to parse error from stderr (might be JSON)
                error_msg = result.stderr.strip()
                try:
                    error_data = json.loads(error_msg)
                    return error_data
                except json.JSONDecodeError:
                    return {"success": False, "error": f"Subprocess failed (code {result.returncode}): {error_msg}"}
        
        except subprocess.TimeoutExpired:
            return {"success": False, "error": f"Process timed out after {timeout} seconds"}
        
        except Exception as e:
            return {"success": False, "error": f"Unexpected error: {str(e)}"}
        
        finally:
            Path(tmp_name).unlink(missing_ok=True)

    def run_python_in_subprocess(self,  code: str, timeout: float = 30.0):
        """Legacy method for backward compatibility. Use run_unified_test instead."""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tmp:
            tmp.write(code)
            tmp_name = tmp.name
        
        try:
            result = subprocess.run(
                [sys.executable, tmp_name],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout
            )
            return result.returncode, result.stdout
        
        except subprocess.TimeoutExpired as e:
            return None, f"Process timed out after {timeout} seconds\n"
        
        finally:
            Path(tmp_name).unlink(missing_ok=True)

    def replace_triton_with_pass(self,  content):
        tree = ast.parse(content)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.decorator_list and node.decorator_list[0].value.id == "triton" and node.decorator_list[0].attr == "jit":
                node.body = [ast.Pass()]
        return astor.to_source(tree)

    def extract_triton_code(self,  solution_str: str) -> Optional[str]:
        code_match = self.triton_code_pattern.search(solution_str)
        return code_match.group(1).strip() if code_match else None

    def compute_formatting_score(self,  solution_str: str) -> float:
        code_match = self.triton_code_pattern.search(solution_str)
        if code_match is None: 
            return 0
        
        code = code_match.group(1).strip()
        score = 0.1
        if self.triton_import_pattern.search(code):
            score += 0.1
        if self.triton_jit_pattern.search(code):
            score += 0.1
        if self.fused_operator_pattern.search(code):
            score += 0.1
        return score

    def has_banned_operations(self, code: str) -> bool:
        """
        Check if code contains banned operations, either as torch.function() or tensor.function().
        
        Args:
            code: Source code string to check
            
        Returns:
            True if any banned operation is found, False otherwise
        """
        # Check for torch.function() calls
        if any(func in code for func in banned_functions_torch):
            return True
        
        # Check for tensor.function() method calls
        # Pattern: .function_name( - matches method calls like x.tanh(), y.sigmoid(), etc.
        # Exclude module paths like tl.ops, triton.language.ops, etc.
        # Known module prefixes that should be allowed
        allowed_module_prefixes = {'tl', 'triton', 'language'}
        
        for banned_func in banned_functions:
            # Match patterns like: identifier.function_name(
            # Capture the identifier before the dot to check if it's a module prefix
            pattern = r'\b([a-zA-Z_][a-zA-Z0-9_]*)\.' + re.escape(banned_func) + r'\s*\('
            matches = re.finditer(pattern, code)
            for match in matches:
                identifier = match.group(1)
                identifier_start = match.start(1)  # Start position of the identifier
                print("identifier: ", identifier)
                
                # If the identifier itself is a known module prefix, this is a module path
                # e.g., "tl.add(" or "triton.language.add(" or "language.add("
                # In these cases, the banned function is being called from a Triton module, which is allowed
                # Common Triton patterns: tl.add(), triton.language.add(), triton.add()
                if identifier in allowed_module_prefixes:
                    # This is a module path like tl.add(), triton.language.add(), etc., allow it
                    continue
                
                # This is a tensor method call (e.g., x.tanh(), y.sigmoid()), it's banned
                return True
        
        return False
    
    def add_cuda_device(self, code: str) -> str:
        """
        Add device='cuda' to all torch.randn calls, handling multiple tensors.
        """
        # Match torch.randn with any arguments, capturing the arguments
        pattern = r'torch\.randn\(([^)]+)\)'
        
        def replace_func(match):
            args = match.group(1)
            
            # Skip if device= already present
            if 'device=' in args:
                return match.group(0)
            
            # Add device='cuda' to the arguments
            return f"torch.randn({args}, device='cuda')"
        
        return re.sub(pattern, replace_func, code)

    def compute_score(self, *args, **kwargs):
        solution_str = kwargs["solution_str"]
        pytorch_code = kwargs["pytorch_code"]
        pytorch_inputs = kwargs.get("pytorch_inputs", "")

        # Strip thought block (support both complete and partial <thought> tags)
        response_without_thought = re.sub(r'<thought>.*?</thought>', '', solution_str, flags=re.DOTALL)
        if response_without_thought == solution_str:
            stripped = re.sub(r'^.*?</thought>', '', solution_str, flags=re.DOTALL)
            if stripped != solution_str:
                response_without_thought = stripped

        # Extract triton code from ```python block
        b = response_without_thought.find('```python\n')
        if b == -1:
            return 0
        b += len('```python\n')
        e = response_without_thought.find('\n```', b)
        if e == -1:
            return 0
        triton_code = response_without_thought[b:e].strip()
        if not triton_code:
            return 0

        record = {
            'triton_code': triton_code,
            'pytorch_code': pytorch_code,
            'pytorch_inputs': pytorch_inputs,
        }

        info, error = compile_and_compare_triton_kernel_in_subprocess(record)
        if info is None:
            return 0

        is_correct = info.get('is_pytorch_and_triton_code_same', False)
        if not is_correct:
            return 0

        pytorch_latency = info.get('pytorch_code_latency')
        triton_latency = info.get('triton_code_latency')

        correctness = True
        speed_reward = 0.0
        if pytorch_latency is not None and triton_latency is not None:
            from omegaconf import OmegaConf
            speed_reward_type = OmegaConf.select(self.config, "actor_rollout_ref.actor.speed_reward_type", default="power")
            speed_reward_alpha = OmegaConf.select(self.config, "actor_rollout_ref.actor.speed_reward_alpha", default=0.5)
            speedup_ratio = pytorch_latency / max(1e-9, triton_latency)
            if speed_reward_type == "power":
                speed_reward = speedup_ratio ** speed_reward_alpha
            elif speed_reward_type == "log":
                speed_reward = math.log(speedup_ratio)
            else:
                raise ValueError(f"Unknown speed_reward_type: {speed_reward_type}. Must be 'power' or 'log'")
        else:
            correctness = False
            if self.rank == 0:
                print(f"Timing measurement failed: no timing data (triton_latency={triton_latency}, pytorch_latency={pytorch_latency})")

        if self.config.actor_rollout_ref.actor.loss_type == 'drpo':
            if correctness:
                return speed_reward
            else:
                return 0
        elif self.config.actor_rollout_ref.actor.loss_type == 'disco_logL':
            if correctness:
                return 1
            else:
                return 0
        else:
            if correctness:
                return 1 + speed_reward
            else:
                return 0

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def reward_fn(self, data: DataProto):
        # Do NOT move data to CUDA here — doing so would initialize the CUDA context
        # in this process, and compile_and_compare_triton_kernel_in_subprocess uses
        # fork(). A forked child cannot re-initialize CUDA and would crash with
        # "RuntimeError: Cannot re-initialize CUDA in forked subprocess."
        reward_tensor = torch.zeros(
            data.batch["responses"].shape, dtype=torch.float32
        )  # CPU tensor is fine; NaiveRewardManager reads rm_scores on any device

        # Batch decode all responses at once for better performance
        batch_size = len(data)
        response_strings = []
        pytorch_codes = []
        pytorch_inputs_list = []
        valid_response_lengths = []

        for i in range(batch_size):
            data_item = data[i]  # DataProtoItem
            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]
            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            reward_model = data_item.non_tensor_batch["reward_model"]
            pytorch_code   = reward_model["pytorch_code"]
            pytorch_inputs = reward_model.get("pytorch_inputs", "")

            response_strings.append(response_str)
            pytorch_codes.append(pytorch_code)
            pytorch_inputs_list.append(pytorch_inputs)
            valid_response_lengths.append(valid_response_length)

        # Process all samples sequentially (each GPU can only evaluate one program at a time)
        # Remove ThreadPoolExecutor overhead since max_workers=1 provides no benefit
        # Each rank processes its portion of the batch (Dispatch.DP_COMPUTE_PROTO handles distribution)
        if self.rank == 0 and batch_size > 0:
            print(f"[Rank {self.rank}] Processing {batch_size} evaluation samples")

        for i, (response_str, pytorch_code, pytorch_inputs) in enumerate(zip(response_strings, pytorch_codes, pytorch_inputs_list)):
            try:
                score = self.compute_score(solution_str=response_str, pytorch_code=pytorch_code, pytorch_inputs=pytorch_inputs)
                reward_tensor[i, valid_response_lengths[i] - 1] = score
            except Exception as exc:
                if self.rank == 0:  # Only print from rank 0 to avoid log spam
                    print(f'[Rank {self.rank}] Evaluation failed for sample {i}: {exc}')
                reward_tensor[i, valid_response_lengths[i] - 1] = 0.0

        return DataProto.from_single_dict({
            "rm_scores": reward_tensor,
        })


class EvaluationWorkerTriton(Worker):
    """
    Clean-room EvaluationWorker that delegates all Triton correctness and
    speed measurement to compile_and_compare_triton_kernel_in_subprocess
    from run_ray_compile_and_verify_triton.py.

    Uses spawn_method="spawn" so that the subprocess starts with a fresh
    Python interpreter and never inherits the parent's CUDA context (which
    Worker.__init__ initialises via torch.cuda.get_device_name()).
    """

    def __init__(self, config, tokenizer):
        super().__init__()
        self.tokenizer = tokenizer
        self.config = config

    def compute_score(self, solution_str: str, pytorch_code: str, pytorch_inputs: str, sample_idx: int = -1) -> float:
        import re
        import math

        # --- 1. Strip <thought> block ---
        response = re.sub(r'<thought>.*?</thought>', '', solution_str, flags=re.DOTALL)

        # --- 2. Extract ```python ... ``` block ---
        marker_open = '```python\n'
        marker_close = '\n```'
        b = response.find(marker_open)
        if b == -1:
            return 0.0
        b += len(marker_open)
        e = response.find(marker_close, b)
        if e == -1:
            return 0.0
        triton_code = response[b:e].strip()
        if not triton_code:
            return 0.0

        # --- 3. Anti-cheat: require a real Triton kernel, no computation via torch ---
        # Must define at least one @triton.jit kernel.
        if not re.search(r'@triton\.jit', triton_code):
            return 0.0
        # Any torch.a.b.c(...) call whose first attribute is not on the allowlist counts as
        # cheating (e.g. torch.relu, torch.nn.functional.avg_pool2d, torch.matmul).
        # The regex matches the full chained call; we only check the first attribute so that
        # torch.cuda.current_device() (first attr "cuda") is still allowed.
        for match in re.finditer(r'\btorch(\.[a-zA-Z_][a-zA-Z0-9_]*)+\s*\(', triton_code):
            first_attr = match.group(0).split('.')[1]  # e.g. "nn" from "torch.nn.functional.avg_pool2d("
            if first_attr not in triton_allowed_torch_ops:
                return 0.0

        # --- 4. Build record ---
        record = {
            'triton_code': triton_code,
            'pytorch_code': pytorch_code,
            'pytorch_inputs': pytorch_inputs,
        }

        # --- 5. Run verification in a FRESH subprocess (spawn, not fork) ---
        # Worker.__init__ calls torch.cuda.get_device_name() which initialises
        # the CUDA runtime; fork would inherit that context and crash inside
        # the child. spawn starts a clean interpreter with no CUDA state.
        try:
            info, error = compile_and_compare_triton_kernel_in_subprocess(record, spawn_method="spawn")
        except Exception:
            return 0.0

        if info is None:
            return 0.0

        # --- 6. Correctness gate ---
        is_correct = info.get('is_pytorch_and_triton_code_same', False)
        if not is_correct:
            return 0.0

        # --- 7. Speed reward ---
        pytorch_latency = info.get('pytorch_code_latency')
        triton_latency = info.get('triton_code_latency')

        speed_reward = 0.0
        timing_ok = (pytorch_latency is not None and triton_latency is not None and triton_latency > 0)
        if timing_ok:
            from omegaconf import OmegaConf
            speed_reward_type = OmegaConf.select(self.config, "actor_rollout_ref.actor.speed_reward_type", default="power")
            speed_reward_alpha = float(OmegaConf.select(self.config, "actor_rollout_ref.actor.speed_reward_alpha", default=0.5))
            speedup = pytorch_latency / triton_latency
            if speed_reward_type == "log":
                speed_reward = math.log(max(speedup, 1e-9))
            else:
                speed_reward = speedup ** speed_reward_alpha
        # --- 8. Loss-type branching ---
        try:
            loss_type = self.config.actor_rollout_ref.actor.loss_type
        except Exception:
            loss_type = ''

        if loss_type == 'drpo':
            return speed_reward
        elif loss_type == 'disco_logL':
            return 1.0
        else:
            return 1.0 + speed_reward

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def reward_fn(self, data: DataProto) -> DataProto:
        batch_size = len(data)
        # CPU tensor — NaiveRewardManager accepts rm_scores on any device
        reward_tensor = torch.zeros(data.batch["responses"].shape, dtype=torch.float32)

        for i in range(batch_size):
            try:
                data_item = data[i]
                prompt_length = data_item.batch["prompts"].shape[-1]
                response_ids = data_item.batch["responses"]
                valid_len = int(data_item.batch["attention_mask"][prompt_length:].sum())
                response_str = self.tokenizer.decode(response_ids[:valid_len], skip_special_tokens=True)

                reward_model = data_item.non_tensor_batch["reward_model"]
                pytorch_code = reward_model.get("pytorch_code", "")
                pytorch_inputs = reward_model.get("pytorch_inputs", "")

                score = self.compute_score(solution_str=response_str, pytorch_code=pytorch_code, pytorch_inputs=pytorch_inputs, sample_idx=i)
            except Exception:
                score = 0.0

            reward_tensor[i, valid_len - 1] = score

        return DataProto.from_single_dict({"rm_scores": reward_tensor})


##### support rollout / reward compute on the same gpu #####
# sys.path.append("/scratch/user/siqi_tamu.edu/pytorch-to-cuda-llm")
# import ray
# from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
# # from pytorch2cuda_reward import compute_cpu_reward_score, compute_gpu_reward_score, prepare_gpu_reward_sample
# import time
# from ray.util import get_node_ip_address


# from myutils import run_func_in_subprocess, extract_tag
# from nvrtc_utils import NVRTC_Kernel
# from run_ray_compile_and_verify_nvrtc import (
#     _get_nvrtc_include_dirs_from_env,
#     __hot_fix_cuda_code_include_math__,
#     _build_kernel_from_python_block,
#     _build_kernel_from_meta_fallback,
#     cuda_default_device,
# )
# import math
# import re as _re


# def compute_gpu_reward_score(response, pytorch_code, pytorch_inputs, meta_data):
#     sample = {}
#     sample['gpu_reward_score'] = 0
 
#     # Strip thought block and detect its presence.
#     # Accept two formats:
#     #   1. Complete:  <thought>...</thought>
#     #   2. Partial:   response starts mid-thought (opening tag omitted by model),
#     #                 ends with </thought>
#     response_without_thought = _re.sub(r'<thought>.*?</thought>', '', response, flags=_re.DOTALL)
#     if response_without_thought == response:
#         # No complete tag pair found — try stripping everything up to </thought>
#         stripped = _re.sub(r'^.*?</thought>', '', response, flags=_re.DOTALL)
#         if stripped != response:
#             response_without_thought = stripped
 
#     has_thought = (response_without_thought != response)
#     if has_thought:
#         sample['gpu_reward_score'] += 1
#     else:
#         return sample
 
#     # check cpp block (use stripped response for code extraction)
#     cuda_code = extract_tag(response_without_thought, "```cpp\n", "\n```")
#     if cuda_code is not None and len(cuda_code) > 0:
#         sample['gpu_reward_score'] += 1
#     else:
#         return sample
 
#     # Extract optional python block (kernel constructor overrides for grid/block)
#     python_block = extract_tag(response_without_thought, "```python\n", "\n```") or ''
 
#     # Setup
#     context = {}
#     exec(pytorch_code, context)
#     exec(pytorch_inputs, context)
 
#     if "fused_operator" not in context:
#         raise KeyError("fused_operator not defined in provided PyTorch code.")
#     if "get_inputs" not in context:
#         raise KeyError("get_inputs not defined in provided PyTorch code.")
#     fused_operator = context["fused_operator"]
#     get_inputs = context["get_inputs"]
 
#     device = torch.device("cuda:0")
#     torch.cuda.set_device(device)
 
#     include_dirs = _get_nvrtc_include_dirs_from_env()
#     cuda_code = __hot_fix_cuda_code_include_math__(cuda_code)
 
#     # Build NVRTC kernel — prefer python_block (supports custom grid/block for
#     # reduction kernels), fall back to meta_data for old-format responses.
#     if python_block and python_block.strip():
#         try:
#             cuda_kernel = _build_kernel_from_python_block(python_block, cuda_code, include_dirs)
#         except Exception:
#             record_fallback = {
#                 'meta': {
#                     'input_shapes':  meta_data['input_shapes'],
#                     'input_dtypes':  meta_data['input_dtypes'],
#                     'output_shape':  meta_data['output_shape'],
#                     'output_dtype':  meta_data['output_dtype'],
#                 }
#             }
#             cuda_kernel = _build_kernel_from_meta_fallback(record_fallback, cuda_code, include_dirs)
#     else:
#         record_fallback = {
#             'meta': {
#                 'input_shapes':  meta_data['input_shapes'],
#                 'input_dtypes':  meta_data['input_dtypes'],
#                 'output_shape':  meta_data['output_shape'],
#                 'output_dtype':  meta_data['output_dtype'],
#             }
#         }
#         cuda_kernel = _build_kernel_from_meta_fallback(record_fallback, cuda_code, include_dirs)
 
#     # Generate a stable base set of inputs on GPU (reused across correctness trials)
#     with cuda_default_device():
#         base_input_tensors = get_inputs()
#     if not isinstance(base_input_tensors, (list, tuple)):
#         raise TypeError("get_inputs must return a list or tuple of tensors.")
#     base_input_tensors = [x.to(device) for x in base_input_tensors]
 
#     # Correctness check — perturb slightly each trial to exercise different values
#     is_pytorch_and_cuda_code_same = True
#     for _ in range(3):
#         input_tensors = [t + torch.randn_like(t) * 1e-3 for t in base_input_tensors]
#         out_pytorch = fused_operator(*input_tensors)
#         out_cuda = cuda_kernel(input_tensors)
 
#         out_pytorch_seq = (out_pytorch,) if isinstance(out_pytorch, torch.Tensor) else tuple(out_pytorch)
#         out_cuda_seq    = (out_cuda,)    if isinstance(out_cuda,    torch.Tensor) else tuple(out_cuda)
 
#         if len(out_pytorch_seq) != len(out_cuda_seq):
#             is_pytorch_and_cuda_code_same = False
#             break
 
#         torch.cuda.synchronize(device)
#         for x, y in zip(out_pytorch_seq, out_cuda_seq):
#             if not torch.all(torch.isclose(x, y, rtol=1e-3, atol=1e-3)):
#                 is_pytorch_and_cuda_code_same = False
#                 break
#         if not is_pytorch_and_cuda_code_same:
#             break
 
#     if not is_pytorch_and_cuda_code_same:
#         return sample
 
#     sample['gpu_reward_score'] += 5
 
#     # Accurate GPU timing via CUDA events (avoids CPU-GPU sync overhead)
#     start_event = torch.cuda.Event(enable_timing=True)
#     end_event   = torch.cuda.Event(enable_timing=True)
#     n_timing    = 10
 
#     # PyTorch baseline timing
#     for _ in range(3):  # warm up
#         fused_operator(*base_input_tensors)
#     start_event.record()
#     for _ in range(n_timing):
#         fused_operator(*base_input_tensors)
#     end_event.record()
#     torch.cuda.synchronize(device)
#     pytorch_code_latency = start_event.elapsed_time(end_event) / n_timing / 1000.0
#     sample['pytorch_code_latency'] = pytorch_code_latency
 
#     def get_inference_latency(input_tensors):
#         cuda_kernel(input_tensors)  # warm up
#         torch.cuda.synchronize(device)
#         start_event.record()
#         for _ in range(n_timing):
#             cuda_kernel(input_tensors)
#         end_event.record()
#         torch.cuda.synchronize(device)
#         return start_event.elapsed_time(end_event) / n_timing / 1000.0
 
#     # Sweep block sizes only for elementwise kernels (kernel_grid is None).
#     # For reduction kernels the LLM already fixed grid/block in the python block.
#     if cuda_kernel.kernel_grid is None:
#         best_cuda_code_latency = 9999.0
#         best_kernel_block = None
#         for kernel_block in [64, 128, 256, 512, 1024]:
#             cuda_kernel.kernel_block = kernel_block
#             cuda_code_latency = get_inference_latency(base_input_tensors)
#             if cuda_code_latency < best_cuda_code_latency:
#                 best_cuda_code_latency = cuda_code_latency
#                 best_kernel_block = kernel_block
#     else:
#         best_cuda_code_latency = get_inference_latency(base_input_tensors)
#         best_kernel_block = cuda_kernel.kernel_block[0] if cuda_kernel.kernel_block else None
 
#     sample['cuda_code_latency']  = best_cuda_code_latency
#     sample['best_kernel_block']  = best_kernel_block
  
#     return sample


# class EvaluationWorker_NVRTC(Worker):
#     def __init__(self, config, tokenizer):
#         super().__init__()
#         self.config = config
#         self.tokenizer = tokenizer
#         self.node_id = ray.get_runtime_context().get_node_id()
#         self.node_ip = get_node_ip_address()

#     @register(dispatch_mode=Dispatch.DIRECT_ROLLOUT_METHOD)
#     def get_node_id(self):
#         return self.node_id

#     @register(dispatch_mode=Dispatch.DIRECT_ROLLOUT_METHOD)
#     def get_node_ip(self):
#         return self.node_ip

#     def compute_score(self, response_str: str, meta_data: dict, pytorch_code: str, pytorch_inputs: str) -> float:
#         """
#         Run compute_gpu_reward_score in a subprocess and translate the raw
#         gpu_reward_score dict into a final scalar reward using the same
#         loss_type branching as EvaluationWorker.compute_score.
#         """
#         info = run_func_in_subprocess(
#             compute_gpu_reward_score,
#             {
#                 "response":       response_str,
#                 "pytorch_code":   pytorch_code,
#                 "pytorch_inputs": pytorch_inputs,
#                 "meta_data":      meta_data,
#             },
#             timeout=60,
#         )

#         if info is None:
#             return 0

#         raw_score          = info.get("gpu_reward_score", 0)
#         pytorch_latency    = info.get("pytorch_code_latency")
#         cuda_latency       = info.get("cuda_code_latency")

#         # correctness: raw_score reaches 7 (1 thought + 1 cpp + 5 correctness)
#         # only when the outputs matched; speed bonus is added on top of that.
#         correctness = raw_score >= 7

#         # Recompute speed_reward from the stored latencies so the loss_type
#         # branches below have access to it independently.
#         speed_reward = 0.0
#         if correctness and pytorch_latency is not None and cuda_latency is not None:
#             from omegaconf import OmegaConf
#             speed_reward_type  = OmegaConf.select(self.config, "actor_rollout_ref.actor.speed_reward_type",  default="log")
#             speed_reward_alpha = OmegaConf.select(self.config, "actor_rollout_ref.actor.speed_reward_alpha", default=0.5)
#             speedup_ratio = pytorch_latency / max(1e-9, cuda_latency)
#             if speed_reward_type == "power":
#                 speed_reward = speedup_ratio ** speed_reward_alpha
#             elif speed_reward_type == "log":
#                 speed_reward = math.log(speedup_ratio)
#             else:
#                 raise ValueError(f"Unknown speed_reward_type: {speed_reward_type}. Must be 'power' or 'log'")

#         loss_type = self.config.actor_rollout_ref.actor.loss_type
#         if loss_type == 'drpo':
#             return speed_reward if correctness else 0
#         elif loss_type == 'disco_logL':
#             return 1 if correctness else 0
#         else:
#             return (1 + speed_reward) if correctness else 0

#     @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
#     def reward_fn(self, data: DataProto) -> DataProto:
#         data = data.to(torch.cuda.current_device())

#         reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)

#         batch_size = len(data)
#         response_strings    = []
#         meta_datas          = []
#         pytorch_codes       = []
#         pytorch_inputs_list = []
#         valid_response_lengths = []

#         for i in range(batch_size):
#             data_item     = data[i]
#             prompt_ids    = data_item.batch["prompts"]
#             prompt_length = prompt_ids.shape[-1]
#             response_ids  = data_item.batch["responses"]
#             valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
#             valid_response_ids    = response_ids[:valid_response_length]

#             response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
#             reward_model = data_item.non_tensor_batch["reward_model"]

#             response_strings.append(response_str)
#             meta_datas.append(reward_model["meta"])
#             pytorch_codes.append(reward_model["pytorch_code"])
#             pytorch_inputs_list.append(reward_model["pytorch_inputs"])
#             valid_response_lengths.append(valid_response_length)

#         if self.rank == 0 and batch_size > 0:
#             print(f"[Rank {self.rank}] Processing {batch_size} GPU evaluation samples")

#         EVAL_BATCH_SIZE = 4

#         def _eval_one(args):
#             """Evaluate a single sample; returns (index, score)."""
#             idx, response_str, meta_data, pytorch_code, pytorch_inputs = args
#             try:
#                 score = self.compute_score(
#                     response_str=response_str,
#                     meta_data=meta_data,
#                     pytorch_code=pytorch_code,
#                     pytorch_inputs=pytorch_inputs,
#                 )
#             except Exception as exc:
#                 if self.rank == 0:
#                     print(f"[Rank {self.rank}] GPU evaluation failed for sample {idx}: {exc}")
#                 score = 0.0
#             return idx, score

#         # Process in chunks of EVAL_BATCH_SIZE, each chunk evaluated concurrently.
#         for chunk_start in range(0, batch_size, EVAL_BATCH_SIZE):
#             chunk_end = min(chunk_start + EVAL_BATCH_SIZE, batch_size)
#             chunk_args = [
#                 (
#                     i,
#                     response_strings[i],
#                     meta_datas[i],
#                     pytorch_codes[i],
#                     pytorch_inputs_list[i],
#                 )
#                 for i in range(chunk_start, chunk_end)
#             ]

#             with concurrent.futures.ThreadPoolExecutor(max_workers=EVAL_BATCH_SIZE) as executor:
#                 futures = {executor.submit(_eval_one, args): args[0] for args in chunk_args}
#                 for future in concurrent.futures.as_completed(futures):
#                     idx, score = future.result()
#                     reward_tensor[idx, valid_response_lengths[idx] - 1] = score

#         return DataProto.from_single_dict({"rm_scores": reward_tensor})
