import copy
import os
import random
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pprint import pprint
from typing import Type, Dict, Any, List

import numpy as np
import torch
from algodisco.base.algo import AlgoProto
from codetiming import Timer
from omegaconf import OmegaConf, open_dict

import algodisco
from atpo_aad.rollout.reward_manager import AlgoTreeRewardManager
from atpo_aad.trainer.prompt_buffer import PromptBuffer

from verl import DataProto
from verl.single_controller.base import Worker
from verl.single_controller.ray import (
    RayResourcePool,
    RayWorkerGroup,
    RayClassWithInitArgs,
)
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo import core_algos
from verl.utils.seqlen_balancing import (
    get_seqlen_balanced_partitions,
    log_seqlen_unbalance,
)
from verl.utils.torch_functional import masked_mean

from atpo_aad.rollout.generate_algo_tree import (
    AlgoTreeGenerationManager,
    AlgoTreeGenerationConfig,
    LeafNodeDPDivisibilityPruner,
)
from atpo_aad.trainer.prompt_batch_builder import (
    build_batch_dict_from_prompts as build_prompt_batch_dict,
)

WorkerType = Type[Worker]


class Role(Enum):
    """
    Roles supported by this trainer.
    Subclass to add more roles if needed.

    Role enum: only ActorRollout and RefPolicy, Critic/RewardModel removed
    """

    Actor = 0
    Rollout = 1
    ActorRollout = 2
    RefPolicy = 4


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification.
    Maps Role -> resource pool name -> RayResourcePool.
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            resource_pool = RayResourcePool(
                process_on_nodes=process_on_nodes,
                use_gpu=True,
                max_colocate_count=1,
                name_prefix=resource_pool_name,
            )
            self.resource_pool_dict[resource_pool_name] = resource_pool

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool for the given role."""
        return self.resource_pool_dict[self.mapping[role]]


def apply_kl_penalty(
    data: DataProto,
    kl_ctrl: core_algos.AdaptiveKLController,
    kl_penalty: str = "kl",
    kl_fix: str = "",
):
    """
    Subtract KL penalty from token_level_scores and write to token_level_rewards.
    KL penalty — only called when ref policy exists
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]
    attention_mask = (
        data.batch["info_mask"]
        if "info_mask" in data.batch
        else data.batch["attention_mask"]
    )
    response_mask = attention_mask[:, -response_length:]

    # Compute KL divergence between ref_policy and current policy
    if "ref_log_prob" in data.batch.keys():
        kld = core_algos.kl_penalty(
            data.batch["old_log_probs"],
            data.batch["ref_log_prob"],
            kl_penalty=kl_penalty,
        )  # (batch_size, response_length)
        kld = kld * response_mask
        beta = kl_ctrl.value
        if kl_fix == "detach":
            kld = kld.clamp(-10, 10)
            kld = kld.detach()
    else:
        beta = 0
        kld = torch.zeros_like(response_mask, dtype=torch.float32)

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)
    current_kl = torch.mean(current_kl, dim=0).item()

    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}
    return data, metrics


def compute_advantage(data: DataProto, adv_estimator: str, **kwargs):
    """
    Compute advantages using one of the Idea/Code ATPO-AAD estimators.

    Each row in token_level_rewards contains two non-zero outcome rewards:
      - idea_end_pos - 1  : idea score (softmax-weighted aggregate of child codes)
      - last valid token   : raw code evaluation score

    "grpo":
        Standard GRPO using only the code outcome score. Masks out the idea
        segment so only the code score contributes, then groups all codes for
        the same original prompt (uid) and normalizes within each group.
        A single scalar advantage is broadcast to all response tokens.

    "idea_algo_weighted":
        Compute idea-level and code-level GRPO advantages, then mix them and
        broadcast the mixed scalar to all response tokens.

        - Idea-level (grouped by uid): idea score compared across ideas from
          the same prompt.
        - Code-level (grouped by tree_uid): code score compared across codes
          from the same idea.
        - Mixed: alpha * idea_level_adv + (1 - alpha) * code_level_adv,
          where alpha is controlled by kwargs["idea_adv_weight"] (default 0.8).

    "idea_algo_diff":
        Compute the same idea-level and code-level GRPO advantages, but assign
        them by segment: idea tokens receive idea-level advantage and code
        tokens receive code-level advantage.
    """
    responses = data.batch["responses"]
    response_length = responses.size(-1)
    attention_mask = data.batch["attention_mask"]
    response_mask = attention_mask[:, -response_length:]

    token_level_rewards = data.batch["token_level_rewards"]
    uid = data.non_tensor_batch["uid"]  # Identifies original prompt
    tree_uid = data.non_tensor_batch["tree_uid"]  # Identifies idea node

    if adv_estimator in ("idea_algo_weighted", "idea_algo_diff"):
        idea_end_pos = data.batch["idea_end_pos"]  # shape: (B,), long
        response_length = token_level_rewards.shape[-1]

        # Build per-sample masks using broadcasting
        positions = torch.arange(response_length, device=idea_end_pos.device).unsqueeze(
            0
        )  # (1, L)
        idea_mask = (positions < idea_end_pos.unsqueeze(1)).float()  # (B, L)
        code_mask = (positions >= idea_end_pos.unsqueeze(1)).float()  # (B, L)

        idea_rewards = token_level_rewards * idea_mask  # zeros out code segment
        code_rewards = token_level_rewards * code_mask  # zeros out idea segment

        # -------------------------------------------------------------------
        # Idea-level: compare ideas from the same prompt -> group by uid
        # -------------------------------------------------------------------
        from atpo_aad.trainer.compute_advantage import (
            compute_grpo_outcome_advantage,
        )

        idea_level_adv, idea_level_ret = compute_grpo_outcome_advantage(
            token_level_rewards=idea_rewards,
            eos_mask=response_mask,
            index=uid,
        )

        # -------------------------------------------------------------------
        # Code-level: compare codes from the same idea -> group by tree_uid
        # -------------------------------------------------------------------
        code_level_adv, code_level_ret = compute_grpo_outcome_advantage(
            token_level_rewards=code_rewards,
            eos_mask=response_mask,
            index=tree_uid,
        )

        # Zero out the code-level term for singleton tree_uid groups.
        tree_uid_counts = {}
        for tid in tree_uid:
            tree_uid_counts[tid] = tree_uid_counts.get(tid, 0) + 1
        singleton_mask = torch.tensor(
            [tree_uid_counts[tid] == 1 for tid in tree_uid],
            device=code_level_adv.device,
            dtype=torch.bool,
        ).unsqueeze(1)
        code_level_adv = code_level_adv.masked_fill(singleton_mask, 0.0)
        code_level_ret = code_level_ret.masked_fill(singleton_mask, 0.0)

        if adv_estimator == "idea_algo_diff":
            # In segment-wise mode, store the component tensors after assignment
            # so logged component metrics reflect the actual token-wise signal.
            idea_level_adv = idea_mask * idea_level_adv
            idea_level_ret = idea_mask * idea_level_ret
            code_level_adv = code_mask * code_level_adv
            code_level_ret = code_mask * code_level_ret

            data.batch["idea_level_advantages"] = idea_level_adv
            data.batch["idea_level_returns"] = idea_level_ret
            data.batch["code_level_advantages"] = code_level_adv
            data.batch["code_level_returns"] = code_level_ret
            data.batch["advantages"] = idea_level_adv + code_level_adv
            data.batch["returns"] = idea_level_ret + code_level_ret
            return data

        data.batch["idea_level_advantages"] = idea_level_adv
        data.batch["idea_level_returns"] = idea_level_ret
        data.batch["code_level_advantages"] = code_level_adv
        data.batch["code_level_returns"] = code_level_ret

        if kwargs.get("idea_adv_weight", 0.8):
            alpha = kwargs.get("idea_adv_weight")
            assert 0 < alpha < 1
            data.batch["advantages"] = (
                alpha * idea_level_adv + (1 - alpha) * code_level_adv
            )
            data.batch["returns"] = (
                alpha * idea_level_ret + (1 - alpha) * code_level_ret
            )
            return data
    elif adv_estimator == "grpo":
        from atpo_aad.trainer.compute_advantage import (
            compute_grpo_outcome_advantage,
        )

        if "idea_end_pos" in data.batch:
            idea_end_pos = data.batch["idea_end_pos"]
            positions = torch.arange(
                response_length, device=idea_end_pos.device
            ).unsqueeze(0)
            code_mask = (positions >= idea_end_pos.unsqueeze(1)).float()
            code_rewards = token_level_rewards * code_mask
        else:
            code_rewards = token_level_rewards

        advantages, returns = compute_grpo_outcome_advantage(
            token_level_rewards=code_rewards,
            eos_mask=response_mask,
            index=uid,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        return data
    else:
        raise NotImplementedError(
            f"adv_estimator='{adv_estimator}' is not supported. "
            "Choose 'grpo', 'idea_algo_weighted' or 'idea_algo_diff'."
        )

    return data


def reduce_metrics(metrics: dict):
    """Average list values."""
    for key, val in metrics.items():
        metrics[key] = np.mean(val)
    return metrics


def _compute_response_info(batch: DataProto):
    response_length = batch.batch["responses"].shape[-1]
    prompt_mask = batch.batch["attention_mask"][:, :-response_length]
    response_mask = batch.batch["attention_mask"][:, -response_length:]
    prompt_length = prompt_mask.sum(-1).float()
    response_length_per_sample = response_mask.sum(-1).float()
    return dict(
        response_mask=response_mask,
        prompt_length=prompt_length,
        response_length=response_length_per_sample,
    )


def _get_response_mask(batch: DataProto):
    response_length = batch.batch["responses"].shape[-1]
    return batch.batch["attention_mask"][:, -response_length:].bool()


def compute_data_metrics(batch: DataProto):
    """Compute training data metrics (no critic)."""
    max_response_length = batch.batch["responses"].shape[-1]
    prompt_mask = batch.batch["attention_mask"][:, :-max_response_length].bool()
    response_mask = batch.batch["attention_mask"][:, -max_response_length:].bool()
    max_prompt_length = prompt_mask.size(-1)

    # Use the sequence-level sum over valid response tokens:
    # - token_level_scores is sparse outcome-style supervision
    # - token_level_rewards may become dense after KL penalty
    # Taking mean would dilute both by response length and padding.
    sequence_score = (
        batch.batch["token_level_scores"].masked_fill(~response_mask, 0.0).sum(-1)
    )
    sequence_reward = (
        batch.batch["token_level_rewards"].masked_fill(~response_mask, 0.0).sum(-1)
    )

    advantages = batch.batch["advantages"]
    returns = batch.batch["returns"]

    response_info = _compute_response_info(batch)
    prompt_length = response_info["prompt_length"]
    response_length = response_info["response_length"]

    valid_adv = torch.masked_select(advantages, response_mask)
    valid_returns = torch.masked_select(returns, response_mask)

    # Optional component advantages
    valid_code_level_adv = None
    valid_idea_level_adv = None
    if "code_level_advantages" in batch.batch:
        valid_code_level_adv = torch.masked_select(
            batch.batch["code_level_advantages"], response_mask
        )
    if "idea_level_advantages" in batch.batch:
        valid_idea_level_adv = torch.masked_select(
            batch.batch["idea_level_advantages"], response_mask
        )

    # fmt: off
    metrics = {
        # Score (from reward function)
        "critic/score/mean": torch.mean(sequence_score).detach().item(),
        "critic/score/max":  torch.max(sequence_score).detach().item(),
        "critic/score/min":  torch.min(sequence_score).detach().item(),
        # Reward (after KL adjustment)
        "critic/rewards/mean": torch.mean(sequence_reward).detach().item(),
        "critic/rewards/max":  torch.max(sequence_reward).detach().item(),
        "critic/rewards/min":  torch.min(sequence_reward).detach().item(),
        # Advantages
        "critic/advantages/mean": torch.mean(valid_adv).detach().item(),
        "critic/advantages/max":  torch.max(valid_adv).detach().item(),
        "critic/advantages/min":  torch.min(valid_adv).detach().item(),
        # Returns
        "critic/returns/mean": torch.mean(valid_returns).detach().item(),
        "critic/returns/max":  torch.max(valid_returns).detach().item(),
        "critic/returns/min":  torch.min(valid_returns).detach().item(),
        # Components
        **({
            "critic/idea_level_advantages/mean": torch.mean(valid_idea_level_adv).detach().item(),
            "critic/idea_level_advantages/max":  torch.max(valid_idea_level_adv).detach().item(),
            "critic/idea_level_advantages/min":  torch.min(valid_idea_level_adv).detach().item(),
        } if valid_idea_level_adv is not None else {}),
        **({
            "critic/code_level_advantages/mean": torch.mean(valid_code_level_adv).detach().item(),
            "critic/code_level_advantages/max":  torch.max(valid_code_level_adv).detach().item(),
            "critic/code_level_advantages/min":  torch.min(valid_code_level_adv).detach().item(),
        } if valid_code_level_adv is not None else {}),
        # Response length stats
        "response_length/mean":       torch.mean(response_length).detach().item(),
        "response_length/max":        torch.max(response_length).detach().item(),
        "response_length/min":        torch.min(response_length).detach().item(),
        "response_length/clip_ratio": torch.mean(
            torch.eq(response_length, max_response_length).float()
        ).detach().item(),
        # Prompt length stats
        "prompt_length/mean":       torch.mean(prompt_length).detach().item(),
        "prompt_length/max":        torch.max(prompt_length).detach().item(),
        "prompt_length/min":        torch.min(prompt_length).detach().item(),
        "prompt_length/clip_ratio": torch.mean(
            torch.eq(prompt_length, max_prompt_length).float()
        ).detach().item(),
    }
    # fmt: on
    return metrics


def compute_timing_metrics(batch: DataProto, timing_raw: dict):
    """Compute throughput and timing metrics."""
    response_info = _compute_response_info(batch)
    num_prompt_tokens = torch.sum(response_info["prompt_length"]).item()
    num_response_tokens = torch.sum(response_info["response_length"]).item()
    num_overall_tokens = num_prompt_tokens + num_response_tokens

    num_tokens_of_section = {
        "gen": num_response_tokens,
        **{name: num_overall_tokens for name in ["ref", "adv", "update_actor"]},
    }

    return {
        **{f"timing_s/{name}": value for name, value in timing_raw.items()},
        **{
            f"timing_per_token_ms/{name}": timing_raw[name]
            * 1000
            / num_tokens_of_section[name]
            for name in set(num_tokens_of_section.keys()) & set(timing_raw.keys())
        },
    }


def align_dataproto_to_indices(data: DataProto, indices) -> DataProto:
    """Gather a DataProto along dim 0 using prompt-local indices."""
    index_array = np.asarray(indices, dtype=np.int64)
    index_tensor = torch.as_tensor(index_array, dtype=torch.long)

    aligned_batch = None
    if data.batch is not None:
        aligned_batch = data.batch[index_tensor]

    aligned_non_tensor_batch = {
        key: val[index_array] for key, val in data.non_tensor_batch.items()
    }

    return DataProto(
        batch=aligned_batch,
        non_tensor_batch=aligned_non_tensor_batch,
        meta_info=data.meta_info,
    )


@contextmanager
def _timer(name: str, timing_raw: Dict[str, float]):
    """Timing context manager."""
    with Timer(name=name, logger=None) as timer:
        yield
    timing_raw[name] = timer.last


class RayAlgoTreeTrainer:
    """
    Driver-side trainer for ATPO-AAD.

    Runs on the driver process (single CPU/GPU node) and calls worker groups via RPC.

    Pipeline:
        Prompt Batch ->  run_algo_generation() ->  compute_log_prob
        ->  [optional KL] ->  compute_advantage ->  update_actor
    """

    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict,
        resource_pool_manager: ResourcePoolManager,
        search_method: algodisco.base.search_method.IterativeSearchBase,
        ray_worker_group_cls: RayWorkerGroup | Any = RayWorkerGroup,
        debug: bool = False,
    ):
        """
        Initialize the trainer.

        Args:
            config: OmegaConf config
            tokenizer: HuggingFace tokenizer
            role_worker_mapping: Role -> WorkerClass mapping
            resource_pool_manager: Ray resource pool manager
            ray_worker_group_cls: WorkerGroup class (default RayWorkerGroup)
            debug: If True, skip dataloader and logger init (for unit tests)
        """
        self.tokenizer = tokenizer
        self.config = config
        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.ray_worker_group_cls = ray_worker_group_cls

        # hybrid engine is the only supported mode
        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Only hybrid engine is supported."
        assert (
            Role.ActorRollout in role_worker_mapping
        ), f"ActorRollout must be in role_worker_mapping, got: {list(role_worker_mapping.keys())}"

        # Keep RefPolicy whenever it is registered by the main entry, matching
        # the ATPO-AAD flow where ref log-probs are always available.
        self.use_reference_policy = Role.RefPolicy in role_worker_mapping

        # When LoRA is enabled, ref log-probs should be computed from actor with adapters disabled.
        self.ref_in_actor = config.actor_rollout_ref.model.get("lora_rank", 0) > 0

        # ----------------------------------------------------------------
        # KL controller
        # ----------------------------------------------------------------
        if self.use_reference_policy:
            kl_cfg = config.algorithm.kl_ctrl
            if kl_cfg.type == "fixed":
                self.kl_ctrl = core_algos.FixedKLController(kl_coef=kl_cfg.kl_coef)
            elif kl_cfg.type == "adaptive":
                assert (
                    kl_cfg.horizon > 0
                ), f"KL horizon must be > 0, got {kl_cfg.horizon}"
                self.kl_ctrl = core_algos.AdaptiveKLController(
                    init_kl_coef=kl_cfg.kl_coef,
                    target_kl=kl_cfg.target_kl,
                    horizon=kl_cfg.horizon,
                )
            else:
                raise NotImplementedError(f"Unknown kl_ctrl.type: {kl_cfg.type}")
        else:
            # No ref policy → KL coefficient fixed at 0
            self.kl_ctrl = core_algos.FixedKLController(kl_coef=0.0)

        # Statistics
        self.global_training_steps = 0

        if not debug:
            self._init_logger()

        self.search_method = search_method
        self.cur_best_score = float("-inf")
        replay_buffer_umax = self.config.data.get("replay_buffer", {}).get("u_max", 1)
        self.prompt_buffer = PromptBuffer(u_max=replay_buffer_umax)
        self._init_search_method()

        #  Reward manager
        self.reward_manager = AlgoTreeRewardManager(
            search_method=self.search_method,
            language="python",
        )

    def _init_search_method(self):
        """Initialize the search method and set total training steps."""
        # Initialize search method
        self.search_method.initialize()

        ppo_mini_batch_size = (
            self.config.get("actor_rollout_ref", {})
            .get("actor", {})
            .get("ppo_mini_batch_size")
        )
        assert (
            ppo_mini_batch_size is not None
        ), "Missing key: 'ppo_mini_batch_size' in self.config."

        # Set total training steps
        num_search_steps = self.search_method.get_config().max_samples
        self._set_total_training_steps(num_search_steps // ppo_mini_batch_size)

        # Update current best
        self.cur_best_score = self.search_method.get_top_k_algos(1)[0].score
        assert self.cur_best_score is not None

    def _set_total_training_steps(self, total_training_steps: int):
        """Set total training steps and sync it to actor optimizer config."""
        self.total_training_steps = int(total_training_steps)
        print(f"[AlgoTreeTrainer] Total training steps: {self.total_training_steps}")

        OmegaConf.set_struct(self.config, True)
        with open_dict(self.config):
            self.config.actor_rollout_ref.actor.optim.total_training_steps = (
                self.total_training_steps
            )

    def _init_logger(self):
        from verl.utils.tracking import Tracking

        self.logger = Tracking(
            project_name=os.environ.get("SWANLAB_PROJ_NAME", "ATPO-AAD"),
            experiment_name=os.environ.get(
                "SWANLAB_EXP_NAME",
                f"{self.config.search_config.task}_{self.config.search_config.method}",
            ),
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

    def build_batch_dict_from_prompts(
        self,
        batch_prompts,
        extra_non_tensor_batch: dict = None,
        chat_template_kwargs: dict = None,
    ) -> dict:
        """
        Convert a batch of prompts into the trainer-ready batch_dict.

        Each input prompt can be either a plain string or a chat-style message list.
        The returned batch_dict can be passed directly to DataProto.from_single_dict(),
        and satisfies the prompt-level field requirements expected by the current trainer before rollout.

        Args:
            batch_prompts: A batch of raw prompts.
            extra_non_tensor_batch: Extra non-tensor fields that override the default values when provided.
            chat_template_kwargs: Chat template kwargs.

        Returns:
            dict: A batch_dict containing input_ids, attention_mask,
                position_ids, and prompt-level non-tensor fields.
        """
        # Keep the trainer method entry point so the training loop can call it
        # directly without caring about the helper module location.
        return build_prompt_batch_dict(
            batch_prompts=batch_prompts,
            tokenizer=self.tokenizer,
            max_prompt_length=self.config.data.max_prompt_length,
            global_step=self.global_training_steps,
            return_raw_chat=self.config.data.get("return_raw_chat", False),
            extra_non_tensor_batch=extra_non_tensor_batch,
            chat_template_kwargs=chat_template_kwargs,
        )

    def init_workers(self):
        """
        Initialize Ray resource pools and worker groups.
        Creates actor_rollout and, when registered, ref_policy.
        """
        self.resource_pool_manager.create_resource_pool()

        # Group worker classes by resource pool
        self.resource_pool_to_cls = {
            pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()
        }

        # ActorRollout (required)
        resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
        actor_rollout_cls = RayClassWithInitArgs(
            cls=self.role_worker_mapping[Role.ActorRollout],
            config=self.config.actor_rollout_ref,
            role="actor_rollout",
        )
        self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls

        # RefPolicy (optional)
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.RefPolicy],
                config=self.config.actor_rollout_ref,
                role="ref",
            )
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls

        # Build and spawn WorkerGroups
        all_wg = {}
        self.wg_dicts = []
        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(  # noqa
                resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)
            # Keep reference for Ray >= 2.31
            self.wg_dicts.append(wg_dict)

        if self.use_reference_policy and not self.ref_in_actor:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()

        # Init actor_rollout last so vLLM can estimate KV cache accurately
        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()

    def _save_checkpoint(self):
        """Save actor model weights."""
        actor_local_path = os.path.join(
            self.config.trainer.default_local_dir,
            "actor",
            f"global_step_{self.global_training_steps}",
        )
        actor_remote_path = (
            None
            if self.config.trainer.get("default_hdfs_dir") is None
            else os.path.join(self.config.trainer.default_hdfs_dir, "actor")
        )
        self.actor_rollout_wg.save_checkpoint(actor_local_path, actor_remote_path)

    def _balance_batch(
        self, batch: DataProto, metrics: dict, logging_prefix: str = "global_seqlen"
    ):
        """
        Sequence-length batch balancing

        Reorder samples so each dp rank gets similar total token count.
        Note: this shuffles intra-batch order; group-based advantage must use
        uid-based grouping (done by compute_grpo_outcome_advantage).
        """
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = attention_mask.view(batch_size, -1).sum(-1).tolist()
        # Use the same divisor as pruning and the actor's dispatch path.
        batch_divisor = LeafNodeDPDivisibilityPruner(self.config).batch_divisor
        global_partition_lst = get_seqlen_balanced_partitions(
            global_seqlen_lst, k_partitions=batch_divisor, equal_size=True
        )
        global_idx = torch.tensor(
            [j for partition in global_partition_lst for j in partition]
        )
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst,
            partitions=global_partition_lst,
            prefix=logging_prefix,
        )
        metrics.update(global_balance_stats)

    def _get_tree_node_temperature(self):
        """
        Return the tree node temperature used to aggregate child code scores into an idea score.

        This temperature is not the rollout sampling temperature. It controls the
        softmax weighting in `TreeNode.compute_idea_score()`:

        - Higher temperature: smoother weighting across top-k child codes, so the
          idea score reflects average quality more than the single best code.
        - Lower temperature: sharper weighting, so the idea score increasingly
          tracks the strongest child code.

        The schedule is driven by the fraction of consumed search samples:

        - Warmup phase: keep the initial temperature fixed for stability.
        - Decay phase: anneal from `idea_temperature_start` to
          `idea_temperature_end`.

        Supported schedules:
        - `constant`: always use `idea_temperature_start`
        - `linear`: linearly decay after warmup
        - `cosine`: cosine decay after warmup
        """
        algo_cfg = self.config.get("algo_tree_rl", {})
        schedule = algo_cfg.get("idea_temperature_schedule", "linear")
        start_temp = float(algo_cfg.get("idea_temperature_start", 1.5))
        end_temp = float(algo_cfg.get("idea_temperature_end", 0.7))
        warmup_ratio = float(algo_cfg.get("idea_temperature_warmup_ratio", 0.2))

        if start_temp <= 0 or end_temp <= 0:
            raise ValueError("Idea temperature must be positive.")
        if not 0.0 <= warmup_ratio < 1.0:
            raise ValueError("idea_temperature_warmup_ratio must be in [0, 1).")

        cur_samples = max(int(self.search_method.current_num_samples()), 0)
        max_samples = max(int(self.search_method.get_config().max_samples), 1)
        # Progress is defined over consumed samples instead of optimizer steps so
        # the schedule stays aligned with the search budget.
        progress = min(cur_samples / max_samples, 1.0)

        if schedule == "constant":
            return start_temp

        # Keep a higher temperature early on so idea scores are less peaky while
        # the code-level rewards are still noisy.
        if progress <= warmup_ratio:
            return start_temp

        decay_progress = (progress - warmup_ratio) / (1.0 - warmup_ratio)

        if schedule == "linear":
            temp = start_temp + (end_temp - start_temp) * decay_progress
        elif schedule == "cosine":
            temp = end_temp + 0.5 * (start_temp - end_temp) * (
                1.0 + np.cos(np.pi * decay_progress)
            )
        else:
            raise ValueError(
                "idea_temperature_schedule must be one of "
                "{'constant', 'linear', 'cosine'}."
            )

        # Clamp to the configured range to avoid minor numerical
        # drift at the end of the schedule.
        low, high = sorted((start_temp, end_temp))
        return float(np.clip(temp, low, high))

    def _prepare_batch(self) -> tuple[List[AlgoProto], DataProto]:
        n_prompts = self.config.get("data", {}).get("train_batch_size")
        assert n_prompts is not None

        # Get chat template kwargs from config.
        chat_template_kwargs = self.config.get("data", {}).get(
            "chat_template_kwargs"
        )

        n_valid_prompts = 0
        selected_algo_proto_with_prompts: List[AlgoProto] = []

        # Create prompt using the search methods.
        while n_valid_prompts < n_prompts:
            # Load replay buffer related params from config.
            use_replay_buffer = self.config.data.get("replay_buffer", {}).get(
                "enable", False
            )
            replay_buffer_select_prob = (
                None
                if not use_replay_buffer
                else self.config.data.replay_buffer.p_select
            )

            # Select from prompt buffer.
            if (
                use_replay_buffer
                and len(self.prompt_buffer) > 0
                and random.random() < replay_buffer_select_prob
            ):
                selected_algo_proto_prompt: AlgoProto = (
                    self.prompt_buffer.sample_algo_proto_with_prompt()
                )
                assert selected_algo_proto_prompt is not None
            else:
                # Selection from search method.
                selected_algo_proto_prompt: AlgoProto = (
                    self.search_method.select_and_create_prompt()
                )
                assert selected_algo_proto_prompt is not None

            # Get prompt text from the selected AlgoProto
            prompt = selected_algo_proto_prompt.get("prompt")

            try:
                # Try to build this prompt, if raising an exception, then continue.
                # This can test whether the prompt exceeds the max prompt length.
                self.build_batch_dict_from_prompts(
                    [prompt], chat_template_kwargs=chat_template_kwargs
                )
                # If building success, append the algo_proto to the prompts buffer.
                selected_algo_proto_with_prompts.append(
                    selected_algo_proto_prompt
                )
                n_valid_prompts += 1
            except NotImplementedError:
                # Repeat if batch building fails (may b caused by the prompt length).
                continue

        prompts = []
        for algo_proto in selected_algo_proto_with_prompts:
            assert algo_proto.get("prompt") is not None
            prompts.append(algo_proto["prompt"])

        # Get prompt content
        batch_dict = self.build_batch_dict_from_prompts(
            prompts, chat_template_kwargs=chat_template_kwargs
        )
        batch: DataProto = DataProto.from_single_dict(batch_dict)
        return selected_algo_proto_with_prompts, batch

    def _register_algo_protos_and_prompts(
        self,
        selected_algo_proto_with_prompts: List[AlgoProto],
        generated_algo_protos: List[AlgoProto],
    ):
        # Maintain a set to deduplicate prompts added to the prompt buffer.
        prompt_id_registered_to_buffer = set()

        # Register generated algos to search methods.
        for algo in generated_algo_protos:
            # Important: do not forget to update old algos.
            # Original algo proto (with prompt) may have
            # indispensable information, such as island_id.
            prompt_idx = algo.get("prompt_index")
            new_algo = copy.deepcopy(
                selected_algo_proto_with_prompts[prompt_idx]
            )
            new_algo.update(algo.to_dict())
            self.search_method.register(new_algo)

            # Update cur best score, and register high-quality prompt to prompt buffer.
            if algo.score is not None and algo.score > self.cur_best_score:
                # Update cur best score.
                self.cur_best_score = algo.score
                # If the prompt has not been registered, then register it to replay buffer.
                if not prompt_idx in prompt_id_registered_to_buffer:
                    self.prompt_buffer.register_algo_proto_with_prompt(
                        selected_algo_proto_with_prompts[prompt_idx]
                    )
                    prompt_id_registered_to_buffer.add(prompt_idx)

    def fit(self):
        """
        Main training loop for ATPO-AAD.

        Data flow per step:
            Prompt Batch (B prompts)
            -> run_algo_generation()                      -> B * (# actual leaves)
              (internally: repeat(n_ideas), then expand only valid ideas)
            -> compute_log_prob                           -> old_log_probs
            -> [optional] compute_ref_log_prob            -> ref_log_prob
            -> [optional] reward KL                       -> token_level_rewards
            -> compute_advantage (tree / tree_2norm)      -> advantages, returns
            -> update_actor                               -> policy update
        """
        logger = self.logger
        self.global_training_steps = 0

        # Read static ATPO-AAD config
        algo_cfg = self.config.get("algo_tree_rl", {})

        pprint(
            f"[AlgoTreeTrainer] Starting training: "
            f"n_ideas={algo_cfg.get('n_ideas')}, n_codes={algo_cfg.get('n_codes')}, "
            f"adv_estimator={self.config.algorithm.adv_estimator}, "
            f"use_ref_policy={self.use_reference_policy}"
        )

        # ====================================================================
        # Main training loop
        # ====================================================================
        while not self.search_method.is_stopped():
            metrics = {}
            timing_raw = {}

            with _timer("step", timing_raw):
                # ================================================================
                # Step 1: Prepare batch
                # ================================================================
                selected_algo_proto_with_prompts, batch = self._prepare_batch()

                # Create gen_config per step (temperature can be tuned per step)
                gen_config = AlgoTreeGenerationConfig(
                    training_config=self.config,
                    num_gpus=(
                        self.config.trainer.n_gpus_per_node
                        * self.config.trainer.get("nnodes", 1)
                    ),
                    n_ideas=algo_cfg.get("n_ideas", 4),
                    n_codes=algo_cfg.get("n_codes", 4),
                    top_k=algo_cfg.get("top_k", 2),
                    temperature=self._get_tree_node_temperature(),
                    search_method=self.search_method,
                    reward_manager=self.reward_manager,
                )

                # uid identifies the original prompt (from index field)
                batch.non_tensor_batch["uid"] = batch.non_tensor_batch["index"].copy()

                # Pop generation fields into gen_batch (size = B). NOTE: run_algo_generation()
                # does repeat(n_ideas) internally; do NOT pre-repeat here to avoid double-expansion.
                gen_batch = batch.pop(
                    batch_keys=["input_ids", "attention_mask", "position_ids"],
                    non_tensor_batch_keys=["uid", "data_source", "reward_model"],
                )
                gen_batch.batch["prompts"] = gen_batch.batch["input_ids"]

                # Build generation manager per step (config may vary per step).
                generation_manager = AlgoTreeGenerationManager(
                    tokenizer=self.tokenizer,
                    actor_rollout_wg=self.actor_rollout_wg,
                    config=gen_config,
                )

                # ================================================================
                # Step 2: Generate Idea-Code tree + compute rewards
                #
                # AlgoTreeGenerationManager.run_algo_generation() internally handles:
                #   1. Prompt → generate n_ideas Ideas (internally repeats gen_batch)
                #   2. Each Idea → generate n_codes Codes
                #   3. Execute code, compute evaluate_score + novelty_score
                #   4. Compute Idea Score via Top-K Softmax
                #   5. Set token_level_scores via tree_node.get_token_level_score_from_leaf()
                #   6. Record Idea ID in non_tensor_batch["tree_uid"] (for inner-tree grouping)
                #
                # The final output size is determined by the actual number of leaves.
                # ================================================================
                with _timer("gen", timing_raw):
                    final_gen_batch_output, generated_algo_protos = (
                        generation_manager.generate_algo_tree(gen_batch)
                    )

                # Register generated algorithms to the search method.
                self._register_algo_protos_and_prompts(
                    selected_algo_proto_with_prompts, generated_algo_protos
                )

                # Cast non-score tensors to long (consistent with original).
                for key in final_gen_batch_output.batch.keys():
                    if key != "token_level_scores":
                        final_gen_batch_output.batch[key] = (
                            final_gen_batch_output.batch[key].long()
                        )

                # ================================================================
                # Step 3: Compute log probs of old policy (for PPO ratio)
                # ================================================================
                with torch.no_grad():
                    output = self.actor_rollout_wg.compute_log_prob(
                        final_gen_batch_output
                    )

                    # Add actor/entropy to metrics
                    response_mask = _get_response_mask(final_gen_batch_output)
                    if "entropys" in output.batch:
                        entropy = output.batch.pop("entropys")
                        metrics["actor/entropy"] = (
                            masked_mean(entropy, mask=response_mask, axis=-1)
                            .mean()
                            .detach()
                            .item()
                        )

                    final_gen_batch_output = final_gen_batch_output.union(output)

                # ================================================================
                # Step 4: Align batch dimensions with final_gen_batch_output
                #
                # Batch is B, while final_gen_batch_output has one row per actual leaf.
                # Gather leftover prompt-level fields using the per-leaf prompt_index
                # instead of assuming a fixed n_ideas * n_codes expansion.
                # ================================================================
                batch = align_dataproto_to_indices(
                    batch,
                    final_gen_batch_output.non_tensor_batch["prompt_index"],
                )
                batch = batch.union(final_gen_batch_output)

                # ================================================================
                # Step 5: Sequence-length load balancing
                # ================================================================
                self._balance_batch(batch, metrics=metrics)

                # Record global token count
                batch.meta_info["global_token_num"] = torch.sum(
                    batch.batch["attention_mask"], dim=-1
                ).tolist()

                # Final type cast
                for key in batch.batch.keys():
                    if key not in ("old_log_probs", "token_level_scores"):
                        batch.batch[key] = batch.batch[key].long()

                # ================================================================
                # Step 6 (optional): Compute ref log probs, then optionally apply
                # KL in reward. This matches ATPO-AAD: ref_log_prob is always
                # prepared for actor-side KL loss, while reward shaping is gated
                # by algorithm.use_kl_in_reward.
                #
                # Original behavior always queried standalone ref_policy_wg.
                # New behavior aligns with verl PPO trainer:
                # - non-LoRA: use standalone ref worker
                # - LoRA: use actor worker with adapter disabled internally
                # ================================================================
                if self.use_reference_policy:
                    with _timer("ref", timing_raw):
                        if not self.ref_in_actor:
                            # If we do not have a LoRA adapter,
                            # we must build a ref actor to compute log prob.
                            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(
                                batch
                            )
                        else:
                            # If we have a LoRA adapter, the ref model is the base model.
                            # To this end, We just use the actor to compute the log prob.
                            ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(
                                batch
                            )
                        batch = batch.union(ref_log_prob)

                    if self.config.algorithm.get("use_kl_in_reward", False):
                        batch, kl_metrics = apply_kl_penalty(
                            batch,
                            kl_ctrl=self.kl_ctrl,
                            kl_penalty=self.config.algorithm.get("kl_penalty", "kl"),
                            kl_fix=self.config.algorithm.get("kl_fix", ""),
                        )
                        metrics.update(kl_metrics)
                    else:
                        batch.batch["token_level_rewards"] = batch.batch[
                            "token_level_scores"
                        ]
                else:
                    batch.batch["token_level_rewards"] = batch.batch[
                        "token_level_scores"
                    ]

                # ================================================================
                # Step 7: Compute advantages (tree or tree_2norm)
                # ================================================================
                with _timer("adv", timing_raw):
                    batch = compute_advantage(
                        batch,
                        adv_estimator=self.config.algorithm.adv_estimator,
                        idea_adv_weight=self.config.get("algorithm", {}).get(
                            "idea_adv_weight", 0.8
                        ),
                    )

                # ================================================================
                # Step 8: Update Actor
                # ================================================================
                # >>>>>>>>>>>>>>>>>>>> DEBUG >>>>>>>>>>>>>>>>>>>>
                DEBUG_SKIP_TRAIN = bool(os.getenv("DEBUG_SKIP_TRAIN", False))
                if DEBUG_SKIP_TRAIN:
                    continue
                # <<<<<<<<<<<<<<<<<<<< DEBUG <<<<<<<<<<<<<<<<<<<<

                with _timer("update_actor", timing_raw):
                    actor_output = self.actor_rollout_wg.update_actor(batch)
                actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                metrics.update(actor_output_metrics)

                # ================================================================
                # Step 9: Periodic checkpoint saving
                # ================================================================
                if (
                    self.config.trainer.get("save_freq", -1) > 0
                    and self.global_training_steps % self.config.trainer.save_freq == 0
                ):
                    with _timer("save_checkpoint", timing_raw):
                        self._save_checkpoint()

            # ================================================================
            # Step 10: Collect and log metrics
            # ================================================================
            metrics.update(compute_data_metrics(batch=batch))
            metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
            print(f"[step {self.global_training_steps}]", metrics)
            logger.log(data=metrics, step=self.global_training_steps)

            self.global_training_steps += 1

        # Terminate search method
        self.search_method.finish()

        # Termination, save model
        with _timer("save_checkpoint", timing_raw):
            self._save_checkpoint()
            pprint(
                f"[AlgoTreeTrainer] Training complete at step {self.global_training_steps}."
            )
