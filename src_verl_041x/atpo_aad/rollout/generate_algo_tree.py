import torch
from typing import Any, List, Tuple, Sequence, Dict, Set
from dataclasses import dataclass
import uuid
import numpy as np

from atpo_aad.rollout.reward_manager import AlgoTreeRewardManager
from atpo_aad.rollout.tensor_helper import TensorHelper, TensorConfig
from atpo_aad.rollout.tree_node import TreeNode
from verl import DataProto

from algodisco.base.search_method import IterativeSearchBase
from algodisco.base.algo import AlgoProto

DEBUG = __name__ == "__main__"


def debug_print(*args, **kwargs):
    if DEBUG:
        print(*args, **kwargs)


def debug_print_list(list_str: List[str], info: str):
    debug_print(f">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    debug_print(f"Info: {info}")
    debug_print(f">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    for i, str_ in enumerate(list_str):
        debug_print(f" No. {i}")
        debug_print(f"------------------------------------------------------------")
        debug_print(str_)
        if i < len(list_str) - 1:
            debug_print(f"------------------------------------------------------------")
    debug_print(f"<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    debug_print("\n\n")


@dataclass
class AlgoTreeGenerationConfig:
    # --- GPU settings ---
    num_gpus: int = 1
    prune_leaf_node_for_dp_divisibility: bool = True
    training_config: Any = None  # Full trainer config for actor DP topology.

    # --- Tree search rollout settings ---
    n_ideas: int = 4  # Number of ideas for each prompt
    n_codes: int = 4  # Number of code each idea

    # --- Score calculation settings ---
    search_method: IterativeSearchBase = None
    top_k: int = 2
    temperature: float = 1.0
    reward_manager: AlgoTreeRewardManager = None

    def __post_init__(self):
        assert self.search_method is not None
        if self.reward_manager is None:
            self.reward_manager = AlgoTreeRewardManager(
                search_method=self.search_method,
                language="python",
            )


class AlgoTreeGenerationManager:

    def __init__(
        self,
        tokenizer,
        actor_rollout_wg,
        config: AlgoTreeGenerationConfig,
    ):
        self.tokenizer = tokenizer
        # Rollout worker group
        self.actor_rollout_wg = actor_rollout_wg
        self.config = config
        self.tensor_helper = TensorHelper(
            TensorConfig(pad_token_id=tokenizer.pad_token_id)
        )

    def _generate_with_gpu_padding(self, active_batch: DataProto) -> DataProto:
        """Proceed multi-GPUs padding. Make sure the batch_size can be divided by Num_GPUs.
        If we have three prompts: [P1, P2, P3], and two GPUs, we do following modification:

        1. Padding (use the first prompt for simplicity)
            [P1, P2, P3] -- (pad) --> [P1, P2, P3, P1']
        2. Generation
            GPU 0 --> [P1, P2 ] -- (generate) --> [R1, R2 ]
            GPU 1 --> [P3, P1'] -- (generate) --> [R3, R1']
        3. Gather and remove padding
            [R1, R2 ], [R3, R1'] -- (gather) --> [R1, R2, R3, R1']
            [R1, R2, R3, R1']    -- (rm pad) --> [R1, R2, R3]
        """
        num_gpus = self.config.num_gpus
        if num_gpus <= 1:
            return self.actor_rollout_wg.generate_sequences(active_batch)

        batch_size = active_batch.batch["input_ids"].shape[0]
        remainder = batch_size % num_gpus

        # >>>>>>>>>>>>>>>>>>>> DEBUG >>>>>>>>>>>>>>>>>>>>
        debug_print_list(
            self.tokenizer.batch_decode(active_batch.batch["input_ids"]),
            info="In: self._generate_with_gpu_padding(), print batch input_ids",
        )
        # <<<<<<<<<<<<<<<<<<<< DEBUG <<<<<<<<<<<<<<<<<<<<

        if remainder == 0:
            return self.actor_rollout_wg.generate_sequences(active_batch)

        # If padding is required.
        padding_size = num_gpus - remainder
        padded_batch = {}

        # Pad all tensors in the batch.
        for k, v in active_batch.batch.items():
            if isinstance(v, torch.Tensor):
                # Pad using the first prompt for simplicity.
                pad_sequence = v[0:1].repeat(padding_size, *([1] * (len(v.shape) - 1)))
                # Add to padded batch.
                padded_batch[k] = torch.cat([v, pad_sequence], dim=0)
            else:
                pass

        # Convert to DataProto.
        padded_active_batch = DataProto.from_dict(padded_batch)
        # Convert each key to a long tensor.
        for key in padded_active_batch.batch.keys():
            if isinstance(padded_active_batch.batch[key], torch.Tensor):
                padded_active_batch.batch[key] = padded_active_batch.batch[key].long()

        # Generate padded output.
        padded_output = self.actor_rollout_wg.generate_sequences(padded_active_batch)

        # Remove padding.
        trimmed_batch = {k: v[:-padding_size] for k, v in padded_output.batch.items()}
        padded_output.batch = trimmed_batch

        # Process meta_info.
        if hasattr(padded_output, "meta_info") and padded_output.meta_info:
            trimmed_meta = {}
            for k, v in padded_output.meta_info.items():
                if isinstance(v, torch.Tensor):
                    trimmed_meta[k] = v[:-padding_size]
                else:
                    trimmed_meta[k] = v
            padded_output.meta_info = trimmed_meta

        return padded_output

    def _is_valid_response(self, response_str: str) -> bool:
        # Filter out reasoning tokens.
        if "</think>" in response_str:
            response_str = response_str.split("</think>", 1)[1]
        return "### Idea" in response_str and "### Code" in response_str

    def _extract_idea(self, response_str: str) -> str:
        """Extract idea part from the response string."""
        code_start_sign = "### Code"
        if code_start_sign in response_str:
            # Robust to reasoning models, in case that the think block has multiple `### Code` labels.
            return response_str.rsplit(code_start_sign, 1)[0]
        return ""

    def _extract_code(self, response_str: str) -> str:
        """Extract code part from the response string."""
        code_start_sign = "### Code"
        if code_start_sign in response_str:
            # Robust to reasoning models, in case that the think block has multiple `### Code` labels.
            return code_start_sign + response_str.rsplit(code_start_sign, 1)[1]
        return ""

    def _tokenize_and_pad(
        self, texts: List[str], target_device: torch.device
    ) -> torch.Tensor:
        """
        Tokenizes a list of strings, moves them to the target device,
        and ensures right-padding format.
        """
        if not texts:
            return torch.tensor([], device=target_device)

        tokenized_ids = self.tokenizer(
            texts,
            add_special_tokens=False,
            return_tensors="pt",
            padding="longest",
        )["input_ids"]

        tokenized_ids = tokenized_ids.to(target_device)

        # Enforce right-padding to ensure accurate token-level score assignment later.
        tokenized_ids, _ = self.tensor_helper.convert_pad_structure(
            tokenized_ids, pad_to_left=False
        )
        return tokenized_ids

    def generate_algo_tree(
        self, gen_batch: DataProto
    ) -> Tuple[DataProto, List[AlgoProto]]:
        """Tree search: [Prompt] -> [Idea] -> [Code]."""

        # =========================================================================
        # Step 1: Generate Idea and Code tree.
        # =========================================================================
        idea_nodes, final_leaf_nodes = self._generate_idea_code_tree(gen_batch)

        # Sort leaf nodes BEFORE computing scores and building DataProto.
        # This ensures generated_algo_protos matches final_output.batch order.
        final_leaf_nodes.sort(
            key=lambda node: (node.extra_info["prompt_index"], node.tree_uid)
        )

        # =========================================================================
        # Step 2: Compute scores for all code nodes.
        # =========================================================================
        reward_manager = self.config.reward_manager
        generated_algo_protos, final_leaf_nodes = reward_manager.compute_score(
            final_leaf_nodes
        )

        # Prune leaf nodes for data-parallel batch divisibility.
        if self.config.prune_leaf_node_for_dp_divisibility:
            pruner = LeafNodeDPDivisibilityPruner(self.config.training_config)
            final_leaf_nodes = pruner.filter_leaf_nodes(final_leaf_nodes)

        # =========================================================================
        # Step 3: Calculate Idea Score for each Idea node.
        # Using Top-K + Softmax weighted average.
        # =========================================================================
        for idea_node in idea_nodes:
            idea_node.compute_idea_score_from_children(
                top_k=self.config.top_k, temperature=self.config.temperature
            )

        # =========================================================================
        # Step 4: Build DataProto with tree_uid and uid for ATPO-AAD.
        # =========================================================================
        final_output = self._build_dataproto(gen_batch, final_leaf_nodes)

        # >>>>>>>>>>>>>>>>>>>> DEBUG >>>>>>>>>>>>>>>>>>>>
        if DEBUG:
            final_out = self.tokenizer.batch_decode(
                final_output.batch["input_ids"],
                skip_special_tokens=True,
            )
            debug_print_list(final_out, info="Final Output.")
        # <<<<<<<<<<<<<<<<<<<< DEBUG <<<<<<<<<<<<<<<<<<<<

        return final_output, generated_algo_protos

    def _init_idea_code_tree_trajectory(
        self, gen_batch: DataProto
    ) -> Tuple[List[TreeNode], List[TreeNode]]:
        """
        Generate n_ideas ideas and initial codes, namely, n_ideas initial search trajectories.

        [Prompt] --> [Idea 1] --> [Code 1-1]
                |
                |--> [Idea 2] --> [Code 2-1]
               ...                    ...
                |--> [Idea 3] --> [Code n-1]

        After that, if some trajectories produce invalid content, e.g., lack '### Idea' and '### Code' sign,
        we merge them in to a node that will not be expanded. We add all idea nodes into root node list,
        and also set the invalid nodes as leaf nodes (do not expand).
        """
        # >>>>>>>>>>>>>>>>>>>> DEBUG >>>>>>>>>>>>>>>>>>>>
        # debug_print(f"Generating {self.config.n_ideas} Ideas (and initial Codes)...")
        # <<<<<<<<<<<<<<<<<<<< DEBUG <<<<<<<<<<<<<<<<<<<<

        # Expand the batch: Prompt * n_ideas
        idea_gen_batch = gen_batch.repeat(
            repeat_times=self.config.n_ideas, interleave=True
        )
        prompts_ids = idea_gen_batch.batch["input_ids"]
        batch_size = prompts_ids.shape[0]

        # Generate output: "Idea ... Code ... ".
        step1_output = self._generate_with_gpu_padding(idea_gen_batch)

        # Decode raw responses to check format validity.
        responses_str_raw = self.tokenizer.batch_decode(
            step1_output.batch["responses"], skip_special_tokens=True
        )
        target_device = step1_output.batch["responses"].device

        idea_nodes = []
        final_leaf_nodes: List[TreeNode] = []

        # >>>>>>>>>>>>>>>>>>>> DEBUG >>>>>>>>>>>>>>>>>>>>
        if DEBUG:
            responses_str_raw[0] = "Dummy response."
        # <<<<<<<<<<<<<<<<<<<< DEBUG <<<<<<<<<<<<<<<<<<<<

        # Process each response.
        for i in range(batch_size):
            raw_resp = responses_str_raw[i]
            is_valid = self._is_valid_response(raw_resp)
            tree_uid = str(uuid.uuid4())

            if is_valid:
                # ---------------------------------------------------------
                # Valid Format: Create Idea Node (root) and Code Node (leaf).
                # ---------------------------------------------------------
                idea_str = self._extract_idea(raw_resp)
                code_str = self._extract_code(raw_resp)
                idea_ids = self._tokenize_and_pad([idea_str], target_device)[0]
                code_ids = self._tokenize_and_pad([code_str], target_device)[0]

                # 1. Create Idea Node
                idea_node = TreeNode(
                    tree_uid=tree_uid,
                    node_uid=str(uuid.uuid4()),
                    prompts=prompts_ids[i],
                    input_ids=prompts_ids[i],
                    position_ids=idea_gen_batch.batch["position_ids"][i],
                    attention_mask=idea_gen_batch.batch["attention_mask"][i],
                    responses=idea_ids,
                    depth=1,
                    tensor_fn=self.tensor_helper,
                    is_root=True,
                    is_leaf=False,
                )
                idea_node.extra_info = {
                    "idea_str": idea_str,
                    "prompt_index": i // self.config.n_ideas,
                    "is_valid_format": True,
                }
                idea_nodes.append(idea_node)

                # 2. Create Code Node (Initial child).
                # Construct context: Prompt + Idea.
                ctx_input_ids = self.tensor_helper.concatenate_with_padding(
                    [prompts_ids[i : i + 1], idea_ids.unsqueeze(0)]
                )
                ctx_attention_mask = self.tensor_helper.create_attention_mask(
                    ctx_input_ids
                )
                ctx_position_ids = self.tensor_helper.create_position_ids(
                    ctx_attention_mask
                )

                # Full response for the leaf is Idea + Code.
                full_response = self.tensor_helper.concatenate_with_padding(
                    [idea_ids.unsqueeze(0), code_ids.unsqueeze(0)], pad_to_left=False
                )[0]

                code_node = TreeNode(
                    tree_uid=tree_uid,
                    node_uid=str(uuid.uuid4()),
                    prompts=idea_node.input_ids,
                    input_ids=ctx_input_ids[0],
                    position_ids=ctx_position_ids[0],
                    attention_mask=ctx_attention_mask[0],
                    responses=full_response,
                    parent_node=idea_node,
                    is_leaf=True,
                    depth=2,
                    tensor_fn=self.tensor_helper,
                )
                code_node.extra_info = {
                    "idea_str": idea_str,
                    "code_str": code_str,
                    "is_valid_format": True,
                    "prompt_index": code_node.parent_node.extra_info["prompt_index"],
                }
                idea_node.add_child(code_node)
                final_leaf_nodes.append(code_node)
            else:
                # ---------------------------------------------------------
                # Invalid Format: Create a single early-terminated leaf node.
                # ---------------------------------------------------------
                # Tokenize the whole raw gibberish response
                invalid_ids = self._tokenize_and_pad([raw_resp], target_device)[0]
                invalid_node = TreeNode(
                    tree_uid=tree_uid,
                    node_uid=str(uuid.uuid4()),
                    prompts=prompts_ids[i],
                    input_ids=prompts_ids[i],
                    position_ids=idea_gen_batch.batch["position_ids"][i],
                    attention_mask=idea_gen_batch.batch["attention_mask"][i],
                    responses=invalid_ids,
                    depth=1,
                    tensor_fn=self.tensor_helper,
                    is_root=True,
                    is_leaf=True,  # Early termination, won't expand in Part 2.
                )
                invalid_node.extra_info = {
                    "idea_str": raw_resp,
                    "code_str": "",
                    "prompt_index": i // self.config.n_ideas,
                    "is_valid_format": False,
                }
                idea_nodes.append(invalid_node)
                final_leaf_nodes.append(invalid_node)

        return idea_nodes, final_leaf_nodes

    def _generate_idea_code_tree(
        self, gen_batch: DataProto
    ) -> Tuple[List[TreeNode], List[TreeNode]]:
        """
        Generate Idea and Code tree: [Prompt] -> [Idea] -> [Code].
        We first get initial trajectory, and then expand the valid idea nodes.

        [Prompt] --> [Idea 1] --> [Code 1-1] ( Init )
                |            |--> [Code 1-2] (Expand)
                |            |--> ...        (Expand)
                |
                |--> [Idea 2] --> [Code 2-1] ( Init )
                             |--> [Code 2-2] (Expand)
                             |--> ...        (Expand)

        We return the idea nodes and the final leaf nodes.
        """
        # Generate initial trajectory.
        idea_nodes, final_leaf_nodes = self._init_idea_code_tree_trajectory(gen_batch)
        # Generate remaining codes for each idea.
        remaining_codes = self.config.n_codes - 1
        # Only expand valid idea nodes (those that are not leaves yet).
        valid_idea_nodes = [node for node in idea_nodes if not node.is_leaf]

        if not (remaining_codes > 0 and len(valid_idea_nodes) > 0):
            return idea_nodes, final_leaf_nodes

        # Prepare context for valid ideas: [Prompt] + [Idea].
        valid_prompts_ids = self.tensor_helper.pad_and_stack(
            [node.prompts for node in valid_idea_nodes], pad_to_left=True
        )
        valid_idea_ids_stacked = self.tensor_helper.pad_and_stack(
            [node.responses for node in valid_idea_nodes], pad_to_left=False
        )

        new_input_ids = self.tensor_helper.concatenate_with_padding(
            [valid_prompts_ids, valid_idea_ids_stacked]
        )
        new_attention_mask = self.tensor_helper.create_attention_mask(new_input_ids)
        new_position_ids = self.tensor_helper.create_position_ids(
            new_attention_mask
        )

        base_batch = DataProto.from_dict(
            tensors={
                "input_ids": new_input_ids,
                "attention_mask": new_attention_mask,
                "position_ids": new_position_ids,
            }
        )

        # Expand the batch and generate the code.
        code_gen_batch = base_batch.repeat(
            repeat_times=remaining_codes, interleave=True
        )
        code_output = self._generate_with_gpu_padding(code_gen_batch)

        code_responses_str_raw = self.tokenizer.batch_decode(
            code_output.batch["responses"], skip_special_tokens=True
        )
        target_device = code_output.batch["responses"].device

        # Concatenate parent Idea responses + new Code responses for full context.
        idea_ids_repeated = torch.repeat_interleave(
            valid_idea_ids_stacked, repeats=remaining_codes, dim=0
        )
        total_new_codes = code_gen_batch.batch["input_ids"].shape[0]

        # >>>>>>>>>>>>>>>>>>>> DEBUG >>>>>>>>>>>>>>>>>>>>
        debug_print_list(
            code_responses_str_raw,
            info="In: self._generate_idea_code_tree(), print part2 code_response_str_raw.",
        )
        # <<<<<<<<<<<<<<<<<<<< DEBUG <<<<<<<<<<<<<<<<<<<<

        for i in range(total_new_codes):
            parent_idx = i // remaining_codes
            parent_idea_node = valid_idea_nodes[parent_idx]

            raw_resp_str = code_responses_str_raw[i]
            is_code_valid = "### Code" in raw_resp_str

            if is_code_valid:
                # Valid code: the code_str becomes.
                code_str = raw_resp_str
                code_ids = self._tokenize_and_pad([code_str], target_device)[0]
                full_resp = self.tensor_helper.concatenate_with_padding(
                    [idea_ids_repeated[i : i + 1], code_ids.unsqueeze(0)],
                    pad_to_left=False,
                )[0]
            else:
                # Invalid code: tokenize the raw gibberish to penalize it.
                code_str = ""
                invalid_code_id = self._tokenize_and_pad(
                    [raw_resp_str], target_device
                )[0]
                full_resp = self.tensor_helper.concatenate_with_padding(
                    [idea_ids_repeated[i : i + 1], invalid_code_id.unsqueeze(0)],
                    pad_to_left=False,
                )[0]

            # Create Code Node.
            leaf_node = TreeNode(
                tree_uid=parent_idea_node.tree_uid,
                node_uid=str(uuid.uuid4()),
                prompts=parent_idea_node.input_ids,
                input_ids=code_gen_batch.batch["input_ids"][i],
                position_ids=code_gen_batch.batch["position_ids"][i],
                attention_mask=code_gen_batch.batch["attention_mask"][i],
                responses=full_resp,
                parent_node=parent_idea_node,
                is_leaf=True,
                depth=2,
                tensor_fn=self.tensor_helper,
            )
            leaf_node.extra_info = {
                "idea_str": parent_idea_node.extra_info["idea_str"],
                "code_str": code_str,
                "is_valid_format": is_code_valid,
                "prompt_index": leaf_node.parent_node.extra_info["prompt_index"],
            }
            parent_idea_node.add_child(leaf_node)
            final_leaf_nodes.append(leaf_node)

        return idea_nodes, final_leaf_nodes

    def _build_dataproto(
        self, gen_batch: DataProto, final_leaf_nodes: List[TreeNode]
    ) -> DataProto:
        """
        Build the per-leaf training batch for ATPO-AAD.

        Args:
            gen_batch: Original prompt-level batch with B rows, before expansion
                into ideas and codes. Its tensors and non-tensor fields are
                gathered by each leaf's original prompt_index.
            final_leaf_nodes: Non-empty list of scored, retained leaves in the
                desired output order. Each leaf becomes exactly one output row.
                A leaf can be a code node or an early-terminated invalid node;
                the number of leaves per prompt/idea need not be constant.

        Returns:
            DataProto with N = len(final_leaf_nodes) rows. Let P and R be the
            maximum stored prompt and response lengths among these leaves.
            Prompt token ids are left-padded; response token ids and scores are
            right-padded. All fields use the same leaf ordering.

            Tensor fields written into batch:
                * prompts [N, P]: node.prompts, the original prompt token ids.
                    For a code leaf this excludes the idea; the idea belongs
                    to responses, even though code generation used prompt+idea.
                * responses [N, R]: node.responses, the full response along the
                    path to the leaf: idea+code for a normal code leaf, or the
                    raw invalid response for an early-terminated root leaf.
                    Token padding uses TensorHelper.config.pad_token_id.
                * input_ids [N, P+R]: Concatenation of prompts and responses.
                    This replaces the gathered prompt-only input_ids and is
                    the complete sequence used to recompute training log-probs.
                * attention_mask [N, P+R]: 1 where input_ids differs from
                    pad_token_id, otherwise 0. This version reconstructs the
                    mask from token ids; it does not copy a rollout mask.
                * position_ids [N, P+R]: (cumsum(attention_mask)-1)*attention_mask,
                    so valid tokens have consecutive positions starting at 0
                    and masked positions have position 0.
                * token_level_scores [N, R]: Float outcome scores aligned with
                    responses, from get_token_level_score_from_leaf(). In a
                    normal two-level tree, the last idea token carries the
                    idea_score and the last code token carries original_score;
                    other positions, including right padding, contain 0. An
                    early-terminated root leaf has only its leaf outcome score.
                    The trainer derives token_level_rewards from these scores,
                    optionally applying reward-side KL before advantage creation.
                * idea_end_pos [N]: Long tensor from get_idea_end_pos(). Each
                    value is the response-relative, exclusive end of the idea
                    segment / start of the code segment. The trainer uses it
                    to split idea/code rewards and construct segment masks.
                    For a root that is itself a leaf the value is 0.

            Non-tensor fields written into non_tensor_batch:
                * tree_uid [N]: Object array of idea/tree identifiers. Code leaves
                    under the same idea share this id; it is the code-level
                    advantage grouping key.
                * prompt_index [N]: Object array of zero-based row indices into
                    the original driver prompt batch. The trainer uses it to
                    gather remaining prompt-level fields onto the leaf rows.

            Fields carried through from gen_batch:
                All existing tensor/non-tensor fields are first gathered by
                prompt_index; the tensor fields listed above are then replaced.
                In the normal training path, inherited non-tensor fields include
                uid (original prompt id and idea-level advantage group key),
                data_source (task/source label), and reward_model (reward/task
                metadata). Leaves from the same prompt inherit the same values.
                meta_info tensors, lists, and arrays are also indexed by
                prompt_index; other metadata values are copied unchanged.

        Unlike the newer reference implementation, this function does not
        create explicit response_mask or rollout_log_probs fields. Downstream
        training derives the response mask from the response slice of
        attention_mask. old_log_probs, ref_log_prob, token_level_rewards,
        advantages, and returns are computed later by the trainer/workers.
        """
        # Map each output leaf row back to its original prompt row (N indices).
        indices = []
        for node in final_leaf_nodes:
            indices.append(node.extra_info["prompt_index"])

        device = gen_batch.batch["input_ids"].device
        indices_tensor = torch.tensor(indices, dtype=torch.long, device=device)

        # Expand prompt-level tensor fields from B rows to N leaf-aligned rows.
        # Core model-input fields are rebuilt below from the leaf token sequences.
        new_batch = {}
        for k, v in gen_batch.batch.items():
            new_batch[k] = v[indices_tensor]

        # Carry uid/data_source/reward_model and any other per-prompt metadata
        # onto the same leaf rows; repeated prompt indices intentionally repeat them.
        new_non_tensors = {}
        for k, v in gen_batch.non_tensor_batch.items():
            if isinstance(v, np.ndarray):
                new_non_tensors[k] = v[np.array(indices)]
            elif isinstance(v, list):
                new_non_tensors[k] = [v[idx] for idx in indices]
            else:
                new_non_tensors[k] = np.array(v)[np.array(indices)]

        # Gather tensor/list/array metadata as per-prompt values; preserve scalar
        # or other shared metadata such as generation settings unchanged.
        new_meta = {}
        if hasattr(gen_batch, "meta_info") and gen_batch.meta_info:
            for k, v in gen_batch.meta_info.items():
                if isinstance(v, torch.Tensor):
                    new_meta[k] = v[indices_tensor]
                elif isinstance(v, (list, np.ndarray)):
                    new_meta[k] = [v[idx] for idx in indices]
                else:
                    new_meta[k] = v

        final_output = DataProto.from_dict(
            tensors=new_batch, non_tensors=new_non_tensors, meta_info=new_meta
        )

        # Collect original prompts and complete path responses in final_leaf_nodes order.
        prompts_list = [node.prompts for node in final_leaf_nodes]
        responses_list = [node.responses for node in final_leaf_nodes]

        prompts_tensor = self.tensor_helper.pad_and_stack(
            prompts_list, pad_to_left=True
        )
        responses_tensor = self.tensor_helper.pad_and_stack(
            responses_list, pad_to_left=False
        )

        # Rebuild model inputs: [left-padded original prompt | right-padded idea+code].
        # P/R are batch-local maxima; input_ids, mask, and positions share width P+R.
        final_output.batch["prompts"] = prompts_tensor
        final_output.batch["responses"] = responses_tensor
        final_output.batch["input_ids"] = torch.cat(
            [prompts_tensor, responses_tensor], dim=1
        )
        final_output.batch["attention_mask"] = self.tensor_helper.create_attention_mask(
            final_output.batch["input_ids"]
        )
        final_output.batch["position_ids"] = self.tensor_helper.create_position_ids(
            final_output.batch["attention_mask"]
        )

        # Sparse response-aligned outcome scores [N, R], not token-wise dense rewards.
        # Pad with score 0.0 rather than the tokenizer's pad token id.
        token_level_scores_list = [
            node.get_token_level_score_from_leaf() for node in final_leaf_nodes
        ]
        token_level_scores = self.tensor_helper.pad_and_stack(
            token_level_scores_list, pad_to_left=False, pad_value=0.0
        )
        final_output.batch["token_level_scores"] = token_level_scores

        # Response-relative segment boundary [N]; it does not include prompt width P.
        idea_end_pos_list = [node.get_idea_end_pos() for node in final_leaf_nodes]
        idea_end_pos = torch.tensor(idea_end_pos_list, dtype=torch.long)
        final_output.batch["idea_end_pos"] = idea_end_pos

        # Inner grouping key [N]: sibling code leaves share the parent idea's tree_uid.
        final_output.non_tensor_batch["tree_uid"] = np.array(
            [node.tree_uid for node in final_leaf_nodes], dtype=object
        )

        # Record which prompt in the current driver batch each leaf comes from.
        # This is used by the trainer to align any leftover prompt-level fields.
        final_output.non_tensor_batch["prompt_index"] = np.array(
            [node.extra_info["prompt_index"] for node in final_leaf_nodes],
            dtype=object,
        )

        return final_output


class LeafNodeDPDivisibilityPruner:
    """
    Prune leaf nodes for data-parallel batch divisibility.

    Derive actor DP size from the training config. FSDP dispatches across all
    workers before gathering within Ulysses SP groups, so its batch divisor is
    world_size even when its logical DP size is smaller.

    Removal priority:
    1. Prefer idea groups (`tree_uid`) that currently have more code nodes.
    2. Within each idea group, remove lower-score code nodes first.

    Notes:
    - The current tree structure is expected to be `idea(root) -> code(leaf)`.
    - When a node is removed, this class also disconnects parent/child links so
      the in-memory tree remains structurally consistent.
    """

    def __init__(self, config, allow_empty_result: bool = False):
        """
        Initialize the pruner.

        Args:
            config: Full training config with trainer and actor settings.
            allow_empty_result: Whether pruning is allowed to remove all leaf
                nodes when `len(leaf_nodes) < batch_divisor`.
        """
        self.config = config
        self.allow_empty_result = allow_empty_result
        self.dp_size = self.get_dp_size()
        trainer = self.config["trainer"]
        world_size = int(trainer["n_gpus_per_node"]) * int(trainer.get("nnodes", 1))
        strategy = self.config["actor_rollout_ref"]["actor"]["strategy"]
        self.batch_divisor = self.dp_size if strategy == "megatron" else world_size

    def get_dp_size(self) -> int:
        """
        Calculate actor DP size from the full training config.

        Megatron: world_size / (TP * PP * CP).
        FSDP/FSDP2: world_size / Ulysses SP.
        """
        config = self.config

        if config is None:
            raise ValueError("training_config is required for DP divisibility pruning")

        trainer = config.get("trainer", {})
        actor = config.get("actor_rollout_ref", {}).get("actor", {})
        world_size = int(trainer["n_gpus_per_node"]) * int(trainer.get("nnodes", 1))
        strategy = actor["strategy"]

        if strategy == "megatron":
            megatron = actor.get("megatron", {})
            parallel_sizes = [
                int(megatron.get(key, 1))
                for key in (
                    "tensor_model_parallel_size",
                    "pipeline_model_parallel_size",
                    "context_parallel_size",
                )
            ]
        elif strategy in ("fsdp", "fsdp2"):
            parallel_sizes = [int(actor.get("ulysses_sequence_parallel_size", 1))]
        else:
            raise ValueError(f"Unsupported actor strategy: {strategy}")

        parallel_size = 1
        for size in parallel_sizes:
            if size <= 0:
                raise ValueError(f"Parallel sizes must be positive, got {parallel_sizes}")
            parallel_size *= size

        if world_size <= 0 or world_size % parallel_size:
            raise ValueError(
                f"world_size ({world_size}) must be positive and divisible by "
                f"the model/sequence parallel size ({parallel_size})"
            )

        return world_size // parallel_size

    def filter_leaf_nodes(self, leaf_nodes: Sequence[TreeNode]) -> List[TreeNode]:
        """
        Prune leaf nodes until the remaining count satisfies actor dispatch.

        Args:
            leaf_nodes: All candidate leaf/code nodes after score computation.

        Returns:
            The filtered leaf node list, preserving the original relative order
            of the kept nodes.

        Raises:
            ValueError: If pruning would remove all leaf nodes while
                `allow_empty_result=False`.
        """
        retained_leaf_nodes = list(leaf_nodes)
        total_leaf_nodes = len(retained_leaf_nodes)

        if total_leaf_nodes == 0:
            return []

        num_to_remove = total_leaf_nodes % self.batch_divisor
        if num_to_remove == 0:
            return retained_leaf_nodes

        target_leaf_count = total_leaf_nodes - num_to_remove
        if target_leaf_count == 0 and not self.allow_empty_result:
            raise ValueError(
                "Pruning would remove all leaf nodes. "
                "Set allow_empty_result=True if this is intended."
            )

        grouped_leaf_nodes = self._group_leaf_nodes(retained_leaf_nodes)
        removed_nodes: Set[TreeNode] = set()

        for _ in range(num_to_remove):
            # Recompute the target group each round because group sizes change
            # after every removal.
            group_id = self._select_group_to_prune(grouped_leaf_nodes)
            node_to_remove = grouped_leaf_nodes[group_id].pop(0)
            self._disconnect_node(node_to_remove)
            removed_nodes.add(node_to_remove)

            if len(grouped_leaf_nodes[group_id]) == 0:
                del grouped_leaf_nodes[group_id]

        return [node for node in retained_leaf_nodes if node not in removed_nodes]

    def _group_leaf_nodes(
        self, leaf_nodes: Sequence[TreeNode]
    ) -> Dict[str, List[TreeNode]]:
        """
        Group leaf nodes by idea (`tree_uid`) and sort each group.

        Each group is sorted by removal priority so index 0 is always the next
        node that should be removed from that group.
        """
        grouped_leaf_nodes: Dict[str, List[TreeNode]] = {}

        for node in leaf_nodes:
            grouped_leaf_nodes.setdefault(node.tree_uid, []).append(node)

        for group_id, group_nodes in grouped_leaf_nodes.items():
            grouped_leaf_nodes[group_id] = sorted(
                group_nodes,
                key=self._node_removal_priority,
            )

        return grouped_leaf_nodes

    def _select_group_to_prune(
        self, grouped_leaf_nodes: Dict[str, List[TreeNode]]
    ) -> str:
        """
        Select the next idea group to prune from.

        Priority:
        1. Larger groups first.
        2. If tied, prefer the group whose current worst node is worse.
        3. If still tied, use `tree_uid` for deterministic behavior.
        """
        if not grouped_leaf_nodes:
            raise ValueError("No groups available for pruning")

        return min(
            grouped_leaf_nodes,
            key=lambda group_id: (
                -len(grouped_leaf_nodes[group_id]),
                self._node_removal_priority(grouped_leaf_nodes[group_id][0]),
                group_id,
            ),
        )

    def _node_removal_priority(self, node: TreeNode):
        """Return a deterministic sort key for node removal within a group."""
        return (
            float(node.original_score),
            int(node.extra_info.get("prompt_index", 0)),
            node.node_uid,
        )

    def _disconnect_node(self, node: TreeNode) -> None:
        """
        Disconnect a removed node from its parent and children.

        For the current rollout tree this mainly removes the leaf node from its
        idea parent. Child cleanup is kept to make the helper safe if the tree
        structure becomes deeper later.
        """
        parent_node = node.parent_node
        if parent_node is not None:
            parent_node.child_node = [
                child for child in parent_node.child_node if child is not node
            ]
            node.parent_node = None

        if node.child_node:
            for child in node.child_node:
                if child.parent_node is node:
                    child.parent_node = None
            node.child_node = []


if __name__ == "__main__":
    import sys
    import os
    import textwrap
    from pathlib import Path

    def _build_search_method():
        from task_examples.admissible_set.evaluator import AdmissibleSetEvaluator
        from algodisco.methods.funsearch import FunSearch, FunSearchConfig

        template = textwrap.dedent(
            '''\
            import math
            import numpy as np
            
            def priority(el: tuple[int, ...], n: int = 15, w: int = 10) -> float:
                """Returns the priority with which we want to add `el` to the set.
                Args:
                    el: the unique vector has the same number w of non-zero elements.
                    n : length of the vector.
                    w : number of non-zero elements.
                """
                return 0.'''
        )
        config = FunSearchConfig(template_program=template)
        funsearch = FunSearch(
            config=config, evaluator=AdmissibleSetEvaluator(), tool_mode=True
        )
        funsearch.initialize()
        return funsearch

    package_root = str(Path(__file__).resolve().parents[2])
    if package_root not in sys.path:
        sys.path.insert(0, package_root)

    # Only set CUDA_VISIBLE_DEVICES when running directly (not via `python -m` on server)
    if not os.environ.get("RAY_ADDRESS"):
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        os.environ["NCCL_P2P_DISABLE"] = "1"

    import ray

    # Make all project packages available to the debug worker.
    if not ray.is_initialized():
        ray.init(
            runtime_env={
                "working_dir": package_root,
                "env_vars": {
                    "CUDA_VISIBLE_DEVICES": "0",
                    "NCCL_P2P_DISABLE": "1",
                },
            }
        )

    @ray.remote
    def test():
        import atpo_aad
        from pathlib import Path
        from omegaconf import OmegaConf
        from verl.utils.fs import copy_local_path_from_hdfs
        from verl.utils import hf_tokenizer

        config_path = (
            Path(atpo_aad.__file__).resolve().parent
            / "configs"
            / "qwen2.5-1.5b_1gpu.yaml"
        )
        config = OmegaConf.load(config_path)

        model_path = config.actor_rollout_ref.model.path
        copy_local_path_from_hdfs(model_path)
        tokenizer = hf_tokenizer(model_path)

        # ========================================
        # Build Search Method
        # ========================================
        search_method = _build_search_method()

        from verl.workers.fsdp_workers import ActorRolloutRefWorker
        from verl.single_controller.ray import RayWorkerGroup

        ray_worker_group_cls = RayWorkerGroup

        from atpo_aad.trainer.ray_trainer_atpo_aad import (
            ResourcePoolManager,
            Role,
            RayAlgoTreeTrainer,
        )

        role_worker_mapping = {
            Role.ActorRollout: ray.remote(ActorRolloutRefWorker),
        }
        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }
        mapping = {
            Role.ActorRollout: global_pool_id,
        }
        resource_pool_manager = ResourcePoolManager(
            resource_pool_spec=resource_pool_spec, mapping=mapping
        )
        trainer = RayAlgoTreeTrainer(
            config=config,
            tokenizer=tokenizer,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            search_method=search_method,
            ray_worker_group_cls=ray_worker_group_cls,
            debug=True,
        )
        trainer.init_workers()
        actor_rollout_wg = trainer.actor_rollout_wg

        print("============ init finished =================")

        # ========================================
        # Setup Algo Generation Config
        # ========================================
        algo_cfg = config.get("algo_tree_rl", {})
        gen_config = AlgoTreeGenerationConfig(
            training_config=config,
            num_gpus=int(config.trainer.n_gpus_per_node)
            * int(config.trainer.get("nnodes", 1)),
            n_ideas=int(algo_cfg.get("n_ideas", 2)),
            n_codes=int(algo_cfg.get("n_codes", 2)),
            top_k=int(algo_cfg.get("top_k", 2)),
            search_method=search_method,
        )

        generation_manager = AlgoTreeGenerationManager(
            tokenizer=tokenizer,
            actor_rollout_wg=actor_rollout_wg,
            config=gen_config,
        )

        # ========================================
        # Prepare Test Data
        # ========================================

        TRAINING_PROMPT = textwrap.dedent(
            '''\
            Your task is to design a `priority` function to solve admissible set problem. To solve this task, we design a priority function. \
            The input of the priority is a valid vector, and the priority function returns the score of the vector. \
            After scoring all valid vectors, we will append one with the highest score to the set. \
            An example priority is shown below:
            
            ```python
            import math
            import numpy as np
            
            def priority(el: tuple[int, ...], n: int = 15, w: int = 10) -> float:
                """Returns the priority with which we want to add `el` to the set.
                Args:
                    el: the unique vector has the same number w of non-zero elements.
                    n : length of the vector.
                    w : number of non-zero elements.
                """
                return 0.
            ```
            
            Please design a novel priority function that follow the above template.'''
        )

        prompt_text_list = [TRAINING_PROMPT, TRAINING_PROMPT]
        batch_size = len(prompt_text_list)

        prompt_input_text = []
        for prompt_text in prompt_text_list:
            messages = [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {
                    "role": "user",
                    "content": prompt_text
                    + "\n\nYou MUST first output your plan or idea and followed by your code implementation. "
                    "Output format:\n### Idea\n...Your idea here...\n\n### Code\n...Your code here...",
                },
            ]
            prompt_text_template = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            prompt_input_text.append(prompt_text_template)

        tensor_fn = TensorHelper(TensorConfig(pad_token_id=tokenizer.pad_token_id))

        tokenizer.padding_side = "left"
        tokenized_output = tokenizer(
            prompt_input_text,
            padding=True,
            truncation=True,
            max_length=int(config.data.max_prompt_length),
            return_tensors="pt",
        )

        print("\n--- Tensor Shapes ---")
        print(f"input_ids shape: {tokenized_output['input_ids'].shape}")
        print(f"attention_mask shape: {tokenized_output['attention_mask'].shape}")
        print(
            f"position_ids shape: {tensor_fn.create_position_ids(tokenized_output['attention_mask']).shape}"
        )
        print(f"vocabulary size: {tokenizer.vocab_size}")

        gen_batch = DataProto.from_dict(
            tensors={
                "prompts": tokenized_output["input_ids"],
                "input_ids": tokenized_output["input_ids"],
                "attention_mask": tokenized_output["attention_mask"],
                "position_ids": tensor_fn.create_position_ids(
                    tokenized_output["attention_mask"]
                ),
            },
            non_tensors={
                "uid": np.array(
                    ["test_uid_" + str(i) for i in range(batch_size)], dtype=object
                ),
                "data_source": np.array(["algo_test"] * batch_size, dtype=object),
                "reward_model": np.array(
                    [{"ground_truth": {"target": ["max_subarray_sum"]}}] * batch_size,
                    dtype=object,
                ),
            },
        )

        # ========================================
        # Run Algo Generation Tree Search
        # ========================================
        print("\n=== Starting Algo Generation Tree Search ===")
        final_output, generated_algo_protos = generation_manager.generate_algo_tree(
            gen_batch
        )

        print(f"\n=== Generation Complete ===")
        print(f"Final output batch size: {final_output.batch['input_ids'].shape[0]}")
        print(f"Total generated algos: {len(generated_algo_protos)}")

        # Print results
        for i, algo in enumerate(generated_algo_protos):
            print(f"\n--- Generated Algo {i + 1} ---")
            print(f"Score: {algo.score}")
            if algo.program:
                print(f"Code snippet (first 100 chars): {algo.program[:100]}...")

        print("\n--- Prompt / Tree / Code UIDs ---")
        tree_uids = final_output.non_tensor_batch["tree_uid"]
        prompt_idxs = final_output.non_tensor_batch["prompt_index"]
        token_level_scores = final_output.batch["token_level_scores"]
        idea_end_pos = final_output.batch["idea_end_pos"]
        responses = final_output.batch["responses"]
        response_lens = (responses != tokenizer.pad_token_id).sum(dim=1)
        for i, algo in enumerate(generated_algo_protos):
            idea_end = int(idea_end_pos[i].item())
            idea_score = (
                float(token_level_scores[i, idea_end - 1].item())
                if idea_end > 0
                else None
            )
            last_pos = int(response_lens[i].item()) - 1
            code_score = (
                float(token_level_scores[i, last_pos].item()) if last_pos >= 0 else None
            )
            idea_score_str = "NA" if idea_score is None else f"{idea_score:.4f}"
            code_score_str = "NA" if code_score is None else f"{code_score:.4f}"
            print(
                f"  [{i}] prompt_idx={prompt_idxs[i]}"
                f"  tree_uid={tree_uids[i]}"
                f"  code_uid={algo.get('tree_node_uid')}"
                f"  idea_score={idea_score_str}"
                f"  code_score={code_score_str}"
            )

        print("\n=== Test Complete ===")

    ray.get(test.remote())
