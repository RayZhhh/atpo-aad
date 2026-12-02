"""
Entry point for ATPO-AAD training.

This follows ``verl/trainer/main_ppo.py``, but uses the ATPO-AAD trainer
and the custom reward manager created inside that trainer.
"""

from importlib import import_module
from pprint import pprint

import hydra
import ray


def build_search_method(config):
    # Load task and method name from config.
    task = config.search_config.task
    method = config.search_config.method

    task_builder_modules = {
        "admi": "atpo_aad.build_admi_search_methods",
        "obp": "atpo_aad.build_obp_search_methods",
        "tsp": "atpo_aad.build_tsp_search_methods",
    }
    method_factories = {
        "funsearch": "create_funsearch",
        "eoh": "create_eoh",
        "openevolve": "create_openevolve",
    }

    module_path = task_builder_modules.get(task)
    if module_path is None:
        raise NotImplementedError(f"Unknown task {task}.")

    factory_name = method_factories.get(method)
    if factory_name is None:
        raise NotImplementedError(f"Unknown search method {method}.")

    builder_module = import_module(module_path)
    try:
        create_search_method = getattr(builder_module, factory_name)
    except AttributeError as exc:
        raise NotImplementedError(
            f"Search method {method} is not implemented for task {task}."
        ) from exc

    return create_search_method(config)


@hydra.main(
    config_path="configs",
    config_name="qwen2.5-7b_2gpu",
    version_base=None,
)
def main(config):
    if not ray.is_initialized():
        # The entry process only bootstraps Ray, then delegates the actual
        # training logic to a remote task to mirror verl/main_ppo.
        print("Ray is not initialized! run ray.init()...")
        ray.init(
            runtime_env={
                "env_vars": {
                    "TOKENIZERS_PARALLELISM": "true",
                    "NCCL_DEBUG": "WARN",
                    "VLLM_LOGGING_LEVEL": "WARN",
                    "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "true",
                }
            },
            num_cpus=config.ray_init.num_cpus,
        )
    print("Ray already initialized. Get remote ...")
    ray.get(main_task.remote(config))


@ray.remote
def main_task(config):
    from omegaconf import OmegaConf

    from verl.utils import hf_tokenizer
    from verl.utils.fs import copy_local_path_from_hdfs

    import logging
    import sys

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(logging.INFO)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    root_logger.addHandler(handler)

    # Resolve the Hydra config first, then localize the model path and
    # instantiate the tokenizer.
    pprint(OmegaConf.to_container(config, resolve=True))
    OmegaConf.resolve(config)

    local_path = copy_local_path_from_hdfs(config.actor_rollout_ref.model.path)
    tokenizer = hf_tokenizer(local_path)

    # Specify ray worker group class
    if config.actor_rollout_ref.actor.strategy in ["fsdp", "fsdp2"]:
        from verl.single_controller.ray import RayWorkerGroup
        from verl.workers.fsdp_workers import ActorRolloutRefWorker

        ray_worker_group_cls = RayWorkerGroup
    elif config.actor_rollout_ref.actor.strategy == "megatron":
        from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
        from verl.workers.megatron_workers import ActorRolloutRefWorker

        ray_worker_group_cls = NVMegatronRayWorkerGroup
    else:
        raise NotImplementedError(
            f"'config.actor_rollout_ref.actor.strategy' "
            f"is set to {config.actor_rollout_ref.actor.strategy}, which is not supported."
        )

    from atpo_aad.trainer.ray_trainer_atpo_aad import (
        RayAlgoTreeTrainer,
        ResourcePoolManager,
        Role,
    )

    # Map rollout worker and ref policy worker.
    # We use ActorRolloutRefWorker to calculate old log prob if LoRA is enabled,
    # and the RefPolicy will not be initialized in trainer then.
    role_worker_mapping = {
        Role.ActorRollout: ray.remote(ActorRolloutRefWorker),
        Role.RefPolicy: ray.remote(ActorRolloutRefWorker),
    }

    global_pool_id = "global_pool"
    resource_pool_spec = {
        global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
    }
    mapping = {
        Role.ActorRollout: global_pool_id,
        Role.RefPolicy: global_pool_id,
    }

    # The trainer owns the search method and calls it directly inside the
    # training loop for prompt selection, registration, and stopping.
    search_method = build_search_method(config=config)

    resource_pool_manager = ResourcePoolManager(
        resource_pool_spec=resource_pool_spec,
        mapping=mapping,
    )

    trainer = RayAlgoTreeTrainer(
        config=config,
        tokenizer=tokenizer,
        role_worker_mapping=role_worker_mapping,
        resource_pool_manager=resource_pool_manager,
        search_method=search_method,
        ray_worker_group_cls=ray_worker_group_cls,
    )

    trainer.init_workers()
    trainer.fit()


if __name__ == "__main__":
    # os.environ["DEBUG_NO_TRAIN"] = "True"
    main()
