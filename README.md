<p align="center">
  <img src="assets/tree.jpg" alt="" width="100%"/>
</p>
<h1 align="center">Automated Algorithm Design via Search Frameworks</br> + Algorithm Tree Policy Optimization</h1>

<p align="center">
    Code for NeurIPS 2026 paper: <em>Tree Sampling for Reinforcement Learning </em></br><em> in Automated Algorithm Design with LLMs.</em>
</p>
<p align="center">
  <a href="https://arxiv.org/abs/2611.39893"><img src="https://img.shields.io/badge/arXiv-2611.39893-B31B1B?style=for-the-badge&logo=arxiv" alt="arXiv 2611.39893"/></a>
  <a href="https://github.com/RayZhhh/atpo-aad"><img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github" alt="GitHub Repository"/></a>
</p>



## 📖 Overview

This repository implements the pipeline that combines *LLM-based algorithm search frameworks* (e.g., FunSearch, AlphaEvolve) with *Algorithm Tree Policy Optimization (ATPO)*. An overall pipeline is shown in the figure below. Search frameworks maintain a population of candidate programs, while ATPO trains the model using rewards assigned to both its ideas and their code implementations.

<p align="center">
  <img src="assets/atpo-aad.png" alt="Overview of algorithm search and Algorithm Tree Policy Optimization" width="100%"/>
</p>

The figure illustrates four stages of the search and training loop:

**(a) Algorithm search.** Frameworks such as FunSearch and AlphaEvolve maintain an evolving population of candidate programs. They construct prompts from this population, request new algorithms from an LLM, and use evaluated candidates to guide subsequent search.

**(b) Tree rollout.** For each selected prompt, the model generates multiple ideas and expands each idea into multiple code implementations. The task evaluator executes and scores these implementations.

**(c) Reward and advantage estimation.** Code scores at the leaves are aggregated into idea scores. Group relative advantages are estimated across ideas generated for the same prompt and across code implementations generated from the same idea.

**(d) Policy and population updates.** The prompt, idea, and code tokens form training batches for policy optimization. Valid algorithms are added to the search population, and prompts that produce improvements are stored in the replay buffer.

## 🗂️ Project Structure

The main implementation in [`src_verl_041x/atpo_aad`](src_verl_041x/atpo_aad) provides a custom Search+ATPO training pipeline built on **verl 0.4.1.x**. Its training loop differs from the official verl PPO loop because integrating algorithm search with ATPO changes three core components: data collection, rollout generation, and advantage estimation.

Search methods construct prompt batches dynamically from an evolving population of programs and register newly generated algorithms after each rollout. ATPO organizes the generated ideas and code implementations into a tree and assigns rewards to both levels. These requirements motivate a dedicated training pipeline with custom rollout, batch-construction, and credit-assignment logic, while reusing verl's distributed workers and policy-update infrastructure.

The implementation addresses the following challenges:

- **Trajectory construction and continuation.** Split the initial response into idea and code sections, tokenize each section, and continue generation from the idea. Handle malformed outputs as terminal leaves.
- **Intermediate idea rewards.** Estimate the quality of an idea from the evaluation scores of its child code implementations.
- **Variable rollout batch sizes.** Prune leaf nodes so the training batch can be distributed evenly across workers, including when malformed responses reduce the number of leaves. Note that the number of leaves can be smaller than `n_ideas * n_codes`: an initial response that does not follow the required idea/code format is retained as a terminal leaf and is not expanded further.
- **Advantage estimation and credit assignment.** Compare ideas generated for the same prompt and code implementations generated from the same idea, then assign advantages to the idea and code segments.

The code is organized as follows:

| Location | Purpose |
|---|---|
| [`src_verl_041x/atpo_aad/main_atpo_aad.py`](src_verl_041x/atpo_aad/main_atpo_aad.py) | Training entry point and task/search-method selection. |
| [`src_verl_041x/atpo_aad/rollout/`](src_verl_041x/atpo_aad/rollout) | Tree generation, program evaluation, reward aggregation, and batch construction. |
| [`src_verl_041x/atpo_aad/trainer/`](src_verl_041x/atpo_aad/trainer) | Training loop, advantage estimation, and replay-buffer integration. |
| [`src_verl_041x/atpo_aad/configs/`](src_verl_041x/atpo_aad/configs) | Hydra configurations for models, rollouts, and training. |
| [`src_verl_041x/algodisco/`](src_verl_041x/algodisco) | Algorithm search frameworks and supporting utilities. |
| [`src_verl_041x/task_examples/`](src_verl_041x/task_examples) | Task definitions, program templates, and evaluators. |
| [`src_verl_041x/verl/`](src_verl_041x/verl) | Local ``verl-0.4.1.x`` used by the training pipeline. |

## 🎁 Installation

### Python and GPU Environment

This repository uses **Python 3.12**. Training requires Linux and an NVIDIA GPU with enough memory for the selected model and token budget.

### VERL (the RL backend used by this project)

This implementation targets **verl 0.4.1.x**. Follow the [official verl installation guide](https://verl.readthedocs.io/en/latest/start/install.html) and the instructions for the [verl 0.4.1 release](https://github.com/volcengine/verl/releases/tag/v0.4.1) to prepare the environment. Use compatible versions of PyTorch, CUDA, vLLM, and FlashAttention for your GPU. Installation of this GPU software stack is covered by the official documentation.

The training commands below use the bundled source in `src_verl_041x/verl`.

### Additional Python Dependencies

The project dependencies are declared in [`pyproject.toml`](pyproject.toml), based on the 041X implementation. The configuration includes `transformers<5.0` and the packages used for search, evaluation, logging, and training utilities.

Use this file with your dependency manager in the environment prepared through the official installation guide.

From the repository root, enter the source directory before running the verification or training commands below:

```bash
cd src_verl_041x
```

Run all subsequent commands from this directory.

## ✅ Verify the Installation

Before launching training experiments, run the standalone tree-rollout test in [`generate_algo_tree.py`](src_verl_041x/atpo_aad/rollout/generate_algo_tree.py). It exercises idea and code generation, program evaluation, reward aggregation, and training-batch construction on the admissible set task.

First, edit [`qwen2.5-1.5b_1gpu.yaml`](src_verl_041x/atpo_aad/configs/qwen2.5-1.5b_1gpu.yaml) to set an existing model checkpoint and the GPU count:

```yaml
actor_rollout_ref:
  model:
    path: /path/to/Qwen2.5-1.5B-Instruct

trainer:
  nnodes: 1
  n_gpus_per_node: 1
```

This standalone check uses the same `qwen2.5-1.5b_1gpu.yaml` configuration as training and loads it directly with OmegaConf. It does not process Hydra command line overrides. Its Ray runtime environment explicitly selects GPU 0, so use one GPU for this check.

Start a Ray head node and verify that the requested GPU is available:

```bash
export SEARCH_LOG_DIR="${PWD}/train_results/debug/search"
export NCCL_P2P_DISABLE="1"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"

ray stop -f
unset CUDA_VISIBLE_DEVICES
ray start --head --port=6379 --num-gpus=1 --disable-usage-stats
ray status
```

Then run the standalone check:

```bash
python -m atpo_aad.rollout.generate_algo_tree
```

The check evaluates generated programs and builds a training batch without updating the actor. It deliberately replaces the first response with an invalid sample to check format handling.

A successful run prints the final batch size, generated algorithm scores and code snippets, and per-trajectory identifiers and rewards. It finishes with `=== Test Complete ===` and exits without errors, indicating that the tree-rollout and evaluation pipeline is operational.


## 🚀 Running Experiments

You can launch experiments with `ray job submit` or directly with `nohup python -m atpo_aad.main_atpo_aad`. Both use Ray to manage training workers and GPU allocation. Set the required GPU count in the selected YAML configuration through `trainer.nnodes` and `trainer.n_gpus_per_node`.

Run either example from `src_verl_041x`. The model checkpoint can be configured in the YAML file under `actor_rollout_ref.model.path`, or overridden in the launch command. For a one GPU Qwen2.5 1.5B experiment, the YAML contains:

```yaml
actor_rollout_ref:
  model:
    path: /path/to/Qwen2.5-1.5B-Instruct

trainer:
  nnodes: 1
  n_gpus_per_node: 1
```

Both launch methods use the following environment variables:

| Environment variable | Purpose |
|---|---|
| `SEARCH_LOG_DIR` | Required directory for search results and population snapshots |
| `SWANLAB_API_KEY` | Authenticates with SwanLab |
| `SWANLAB_PROJ_NAME` | Sets the SwanLab project name, defaulting to `ATPO-AAD` |
| `SWANLAB_EXP_NAME` | Sets the experiment name, defaulting to `<task>_<method>` |
| `SWANLAB_MODE` | Selects cloud logging or `offline` logging |
| `SWANLAB_LOG_DIR` | Sets the local directory for SwanLab training logs |
| `TENSORBOARD_DIR` | Sets the directory for TensorBoard event files |

Use separate search, SwanLab, and TensorBoard directories for each experiment. Keep these directories alongside each other so resetting the search logger does not remove training logs. Use absolute paths accessible on the machine running the experiment. With Ray Jobs, pass these variables through `--runtime-env-json`. With direct Python startup, export them before Python creates the local Ray cluster.

### Method 1: Ray Jobs

From `src_verl_041x`, start Ray once before submitting experiments. Set `--num-gpus` to the number of physical GPUs available to this node. This example exposes one GPU:

```bash
ray stop -f
unset CUDA_VISIBLE_DEVICES
ray start --head --port=6379 --num-gpus=1 --disable-usage-stats
ray status
```

Skip the restart if the required Ray cluster is already running. Each experiment supplies its own environment through `--runtime-env-json`. You can submit another experiment with different logging settings to the same cluster without restarting Ray. Jobs run concurrently when enough GPUs are available. Otherwise, they wait for resources.

Submit jobs from `src_verl_041x` with `--working-dir .` so Ray makes the source available to the job and its workers.

#### Example: FunSearch + ATPO

After starting Ray, run the following command from `src_verl_041x`. It submits a one GPU Qwen2.5 1.5B experiment for the **Admissible Set** task. Replace the API key, output paths, and model path before running it:

```bash
nohup ray job submit --submission-id qwen_funsearch \
  --working-dir . \
  --runtime-env-json '{
    "env_vars": {
      "SEARCH_LOG_DIR": "/root/train_results/admi/funsearch_1/search",
      "SWANLAB_API_KEY": "your_swanlab_api_key",
      "SWANLAB_PROJ_NAME": "ASP",
      "SWANLAB_EXP_NAME": "funsearch_1",
      "SWANLAB_MODE": "cloud",
      "SWANLAB_LOG_DIR": "/root/train_results/admi/funsearch_1/swanlog_train",
      "TENSORBOARD_DIR": "/root/train_results/admi/funsearch_1/tensorboard_log_train",
      "NCCL_P2P_DISABLE": "1",
      "CUDA_DEVICE_ORDER": "PCI_BUS_ID"
    }
  }' \
  -- \
  python -m atpo_aad.main_atpo_aad \
    --config-name qwen2.5-1.5b_1gpu \
    search_config.task=admi \
    search_config.method=funsearch \
    actor_rollout_ref.model.path=/path/to/Qwen2.5-1.5B-Instruct \
  > log_funsearch.out 2>&1 &
```

Replace `funsearch` with `eoh` or `openevolve` to run the other supported search methods. For a second experiment, change `--submission-id`, `SWANLAB_EXP_NAME`, all three output directories, and the output filename in the command. Submit it to the same Ray cluster without restarting. Remove `NCCL_P2P_DISABLE` from the JSON if your system supports NCCL P2P.

### Method 2: Direct Python Startup

This method starts a local Ray cluster through the Python entry point, so you do not need to run `ray start` or `ray job submit`. On a dedicated machine, stop any unused Ray cluster first. Then export the experiment variables before launching Python so the local Ray workers inherit them. Use Method 1 to submit experiments to an existing cluster.

From `src_verl_041x`, run this one GPU FunSearch + ATPO example. Replace the API key, output paths, and model path before running it:

```bash
ray stop -f
unset RAY_ADDRESS CUDA_VISIBLE_DEVICES

export SEARCH_LOG_DIR="/root/train_results/admi/funsearch_direct_1/search"
export SWANLAB_API_KEY="your_swanlab_api_key"
export SWANLAB_PROJ_NAME="ASP"
export SWANLAB_EXP_NAME="funsearch_direct_1"
export SWANLAB_MODE="cloud"
export SWANLAB_LOG_DIR="/root/train_results/admi/funsearch_direct_1/swanlog_train"
export TENSORBOARD_DIR="/root/train_results/admi/funsearch_direct_1/tensorboard_log_train"
export NCCL_P2P_DISABLE="1"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"

nohup python -u -m atpo_aad.main_atpo_aad \
  --config-name qwen2.5-1.5b_1gpu \
  search_config.task=admi \
  search_config.method=funsearch \
  actor_rollout_ref.model.path=/path/to/Qwen2.5-1.5B-Instruct \
  > log_funsearch_direct.out 2>&1 &
```

Remove the `NCCL_P2P_DISABLE` export if your system supports NCCL P2P. The local Ray cluster detects the visible GPUs, and the YAML determines how many GPUs the experiment requests. The `-u` option writes Python output to the log without buffering.

### Experiment Outputs and Arguments

For both methods, `SEARCH_LOG_DIR` stores search results and population snapshots. `SWANLAB_LOG_DIR` stores SwanLab logs, and `TENSORBOARD_DIR` stores TensorBoard event files. Neither method requires exporting `PYTHONPATH` or `PROJECT_ROOT` when launched from `src_verl_041x` as shown above.

Model checkpoints default to `${SEARCH_LOG_DIR}/checkpoints/actor/global_step_<step>`. Override `trainer.default_local_dir` if you want a different checkpoint directory.

`search_config` contains only `task` and `method`:

```yaml
search_config:
  task: admi
  method: funsearch
```

| Argument | Description | Options / Notes |
|---|---|---|
| `--config-name qwen2.5-1.5b_1gpu` | Base model and training configuration | See the YAML files in [`src_verl_041x/atpo_aad/configs/`](src_verl_041x/atpo_aad/configs). |
| `search_config.task=admi` | Task used to evaluate generated algorithms | `admi`, `obp`, or `tsp` |
| `search_config.method=funsearch` | Algorithm search method | `funsearch`, `eoh`, or `openevolve` |
| `actor_rollout_ref.model.path=/path/to/Qwen2.5-1.5B-Instruct` | Local model checkpoint to load | Replace with the path to your model |
| `algo_tree_rl.n_ideas=4` | Number of idea candidates per rollout step | Positive integer |
| `algo_tree_rl.n_codes=4` | Number of code candidates per idea | Positive integer |
| `algorithm.adv_estimator=idea_algo_weighted` | Advantage estimator | `idea_algo_weighted` or `idea_algo_diff` |

The search budget comes from `max_samples` in the task factory. Changing `trainer.total_training_steps` or `trainer.total_epochs` alone does not shorten the search loop.

### Multi-GPU Configuration and Memory Tips

For a two GPU Qwen2.5 7B run, use [`qwen2.5-7b_2gpu.yaml`](src_verl_041x/atpo_aad/configs/qwen2.5-7b_2gpu.yaml) with a Ray cluster that exposes at least two GPUs. From `src_verl_041x`, submit the experiment with its own runtime environment:

```bash
nohup ray job submit --submission-id qwen7b_funsearch_2gpu \
  --working-dir . \
  --runtime-env-json '{
    "env_vars": {
      "SEARCH_LOG_DIR": "/root/train_results/admi/qwen7b_funsearch_1/search",
      "SWANLAB_API_KEY": "your_swanlab_api_key",
      "SWANLAB_PROJ_NAME": "ASP",
      "SWANLAB_EXP_NAME": "qwen7b_funsearch_1",
      "SWANLAB_MODE": "cloud",
      "SWANLAB_LOG_DIR": "/root/train_results/admi/qwen7b_funsearch_1/swanlog_train",
      "TENSORBOARD_DIR": "/root/train_results/admi/qwen7b_funsearch_1/tensorboard_log_train",
      "NCCL_P2P_DISABLE": "1",
      "CUDA_DEVICE_ORDER": "PCI_BUS_ID"
    }
  }' \
  -- \
  python -m atpo_aad.main_atpo_aad \
    --config-name qwen2.5-7b_2gpu \
    search_config.task=admi \
    search_config.method=funsearch \
    actor_rollout_ref.model.path=/path/to/Qwen2.5-7B-Instruct \
  > log_qwen7b_2gpu.out 2>&1 &
```

The Ray cluster must advertise at least two GPUs, and the YAML must request two GPUs on one node through `trainer.nnodes=1` and `trainer.n_gpus_per_node=2`. The current implementation supports **colocated** actor and rollout workers: training and inference share the Ray resource pool. Separate actor and rollout GPU pools are not currently implemented.

The vLLM rollout settings can be adjusted when memory is limited:

- `tensor_model_parallel_size` controls how many GPUs are used by one vLLM inference replica. It should divide the number of GPUs in the worker pool. The two GPU configuration uses `2`.
- `gpu_memory_utilization` controls the fraction of each GPU reserved by vLLM. Lowering it can reduce out-of-memory errors, at the cost of a smaller KV cache and potentially lower throughput.
- Keep the default `enforce_eager: False` to enable CUDA Graph.
- `max_model_len`, `max_num_batched_tokens`, and `max_num_seqs` directly affect KV-cache usage. Reduce them, together with `data.max_response_length`, if the rollout engine still runs out of memory.

On the training side, enable FSDP parameter or optimizer offloading when supported by the selected model configuration. Increasing `actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu` can improve throughput but increases memory use. Reduce it to `1` when debugging an out-of-memory failure.

## 🙏 Acknowledgement

This codebase builds upon the implementation of [verl](https://github.com/verl-project/verl), and our implementation refers to [Tree-GRPO](https://github.com/AMAP-ML/Tree-GRPO). We thank the authors and contributors of these open-source projects.

## 📚 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{zhang2026atpoaad,
  title={From Ideas to Code: Tree-Structured Policy Optimization for Automated Algorithm Design with LLMs},
  author={Zhang, Rui and Guo, Ping and Lin, Liyong and Lu, Zhichao and Zhang, Qingfu},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026}
}
```
