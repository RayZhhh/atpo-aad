import numpy as np
import torch


class TreeNode:

    def __init__(
        self,
        tree_uid: str,
        node_uid: str,
        prompts: torch.Tensor = None,
        input_ids: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
        position_ids: torch.Tensor = None,
        responses: torch.Tensor = None,
        # responses_with_info_mask: torch.Tensor = None,
        parent_node: "TreeNode" = None,
        depth: int = 0,
        is_leaf: bool = False,
        is_root: bool = False,
        tensor_fn=None,
    ):
        """
        One node in the Algo rollout tree (current shape: Idea root -> Code leaves).

        Args:
            tree_uid: Identifier shared by every node in the same trajectory.
                The root idea's UID is reused as `tree_uid` for all its descendants.
            node_uid: Per-node identifier.
            prompts: Original dataset prompt ids (see above).
            input_ids: Token sequence fed to the model to generate this node (see above).
            attention_mask: Attention mask for `input_ids`.
            position_ids: Position ids for `input_ids`.
            responses: Tokens along the path from the root to this node (see above).
                For an idea root, only the idea segment; for a code leaf, idea + code.
            # responses_with_info_mask: `responses` variant with the info-mask
            #     tokens overlaid; same shape as `responses`.
            parent_node: Parent node (`None` for a root).
            depth: 1 for root, 2 for the first generation of children, etc.
            is_leaf: True if this node will not be expanded further. Leaves
                carry the final `original_score` and feed into the DataProto.
            is_root: True if this node has no parent.
            tensor_fn: A `TensorHelper`-compatible instance, used for
                attention-mask construction inside scoring helpers.
        """
        self.tree_uid = tree_uid
        self.node_uid = node_uid

        self.prompts = prompts
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.position_ids = position_ids
        self.responses = responses
        # self.responses_with_info_mask = responses_with_info_mask

        self.parent_node = parent_node
        self.child_node = []

        self.depth = depth
        self.is_leaf = is_leaf
        self.is_root = is_root

        # Scores
        self.original_score = 0.0  # Code score
        self.idea_score = 0.0  # Idea score (computed from child code scores)
        self.valid_program = (
            True  # Whether the code evaluation is valid (not None/error)
        )

        self.extra_info = {}  # Store additional info like idea_str, code_str
        self.tensor_fn = tensor_fn

    def add_child(self, child_node: "TreeNode"):
        """Add a child node."""
        if child_node is self:
            raise ValueError("A node cannot be its own child")
        if child_node.node_uid == self.node_uid:
            raise ValueError("node_uid same!! A node cannot be its own child")
        self.child_node.append(child_node)

    def set_leaf_original_score(self, score: float):
        """Set the original score of the leaf (code score)."""
        self.original_score = score

    def compute_idea_score_from_children(
        self, top_k: int = 3, temperature: float = 1.0
    ):
        """
        Compute and set idea_score for all children (Code nodes).

        This method should be called on an Idea node to compute its idea_score
        from all its children's (Code nodes) original_scores.
        """
        idea_score = self.compute_idea_score(top_k=top_k, temperature=temperature)
        self.idea_score = idea_score
        # Set idea_score for all children
        for child in self.child_node:
            child.idea_score = idea_score

    def compute_idea_score(self, top_k: int = 3, temperature: float = 1.0) -> float:
        """
        Compute the idea score from child (code) nodes using Top-K + Softmax.

        This method should be called on an Idea node.
        It uses child_node.original_score and child_node.valid_program to compute the idea score.

        Args:
            top_k: Number of top scores to consider
            temperature: Temperature for softmax weighting

        Returns:
            Weighted idea score

        Note:
            - Only considers child nodes with valid_program=True
            - If all children have valid_program=False, returns -1.0
        """
        # Collect scores from valid children only
        valid_scores = []
        for child in self.child_node:
            if child.valid_program:
                valid_scores.append(child.original_score)

        if len(valid_scores) == 0:
            # All codes failed (valid_program=False), use a small negative score
            return -1.0

        # Top-K selection
        k = min(top_k, len(valid_scores))
        top_k_scores = sorted(valid_scores, reverse=True)[:k]

        # Softmax weighting with numerical stability
        max_s = max(top_k_scores)
        weights = [np.exp((s - max_s) / temperature) for s in top_k_scores]
        weights = np.array(weights) / sum(weights)

        # Weighted average
        idea_score = sum(s * w for s, w in zip(top_k_scores, weights))
        return idea_score

    def get_token_level_score_from_leaf(self):
        """
        Get the token-level score from the leaf using outcome reward (last-token-per-segment).

        Tree structure: [Idea tokens] [Code tokens]
                          |             |
                         len1          len2

        Token-level scores (outcome style, no length bias):
        - Position len1-1 (last Idea token):  idea_score
        - Position len2-1 (last Code token):  original_score

        All other token positions remain 0.
        """
        final_token_level_scores = torch.zeros_like(self.responses, dtype=torch.float32)

        # Collect path from Root to Leaf
        path = []
        node = self
        while node:
            path.append(node)
            node = node.parent_node
        path.reverse()  # [Root, ..., Parent, Leaf]

        # Compute cumulative segment lengths and scores
        valid_response_length_list = [0]
        scores_list = []

        for i, node in enumerate(path):
            length = self.tensor_fn.create_attention_mask(node.responses).sum().item()
            valid_response_length_list.append(int(length))
            if i < len(path) - 1:
                # Intermediate nodes (Idea) use idea_score
                scores_list.append(node.idea_score)
            else:
                # Leaf node (Code) uses original_score
                scores_list.append(node.original_score)

        # Place score at the LAST token of each segment only
        for i in range(len(scores_list)):
            last_pos = valid_response_length_list[i + 1] - 1
            if last_pos >= valid_response_length_list[i]:  # non-empty segment
                final_token_level_scores[last_pos] = scores_list[i]

        return final_token_level_scores

    def get_idea_end_pos(self):
        """
        Return the start position of the code segment within the full response.
        For a 2-level tree (idea -> code), this equals the idea segment length.
        """
        path = []
        node = self
        while node:
            path.append(node)
            node = node.parent_node
        path.reverse()  # [root_idea, ..., leaf_code]

        pos = 0
        for node in path[:-1]:  # all ancestors (idea nodes), not the leaf
            pos += int(
                self.tensor_fn.create_attention_mask(node.responses).sum().item()
            )
        return pos

    def get_prompt_ids_to_gen_child_nodes(self):
        pass


if __name__ == "__main__":
    # 1. Mock TensorFn for token-level score calculation
    class MockTensorFn:
        def create_attention_mask(self, responses):
            # Assume no padding, all tokens are valid
            return torch.where(responses != -1, 1, 0)

    mock_fn = MockTensorFn()

    # 2. Setup a Tree: [Prompt] -> [Idea] -> [Code1, Code2, Code3]
    # Root: Idea Node
    # Idea tokens: 10 tokens
    idea_node = TreeNode(
        tree_uid="tree_1",
        node_uid="idea_1",
        responses=torch.arange(10),
        is_root=True,
        tensor_fn=mock_fn,
    )

    # Children: 3 Code Nodes
    # Code 1: 10 idea tokens + 15 code tokens = 25 total
    code1 = TreeNode(
        tree_uid="tree_1",
        node_uid="code_1",
        responses=torch.arange(25),
        parent_node=idea_node,
        is_leaf=True,
        tensor_fn=mock_fn,
    )
    code1.set_leaf_original_score(1.0)  # High score

    # Code 2: 10 idea tokens + 20 code tokens = 30 total
    code2 = TreeNode(
        tree_uid="tree_1",
        node_uid="code_2",
        responses=torch.arange(30),
        parent_node=idea_node,
        is_leaf=True,
        tensor_fn=mock_fn,
    )
    code2.set_leaf_original_score(0.5)

    # Code 3: Invalid code (e.g. syntax error)
    code3 = TreeNode(
        tree_uid="tree_1",
        node_uid="code_3",
        responses=torch.arange(20),
        parent_node=idea_node,
        is_leaf=True,
        tensor_fn=mock_fn,
    )
    code3.set_leaf_original_score(-1.0)
    code3.valid_program = False  # Mark as invalid

    # Add children to Idea node
    idea_node.add_child(code1)
    idea_node.add_child(code2)
    idea_node.add_child(code3)

    # 3. Compute Idea Score
    # Top-K=2, Temperature=1.0
    print("\n" + "=" * 50)
    print("DEBUG: COMPUTING SCORES")
    print("=" * 50)
    idea_node.compute_idea_score_from_children(top_k=2, temperature=1.0)

    # 4. Debug Prints
    print(f"Idea Node UID: {idea_node.node_uid}")
    print(f"Idea Score (Weighted Avg of top-k children): {idea_node.idea_score:.4f}")

    print("\nChildren (Code Nodes) Details:")
    for i, child in enumerate(idea_node.child_node):
        print(f"  [{i + 1}] Code UID: {child.node_uid}")
        print(f"      Valid Program:  {child.valid_program}")
        print(f"      Original Score: {child.original_score:.4f}")
        print(f"      Idea Score:     {child.idea_score:.4f} (Propagated)")

    # 5. Token-level Score Debug
    print("\n" + "=" * 50)
    print("DEBUG: TOKEN-LEVEL REWARD ASSIGNMENT (Code 1)")
    print("=" * 50)
    token_scores = code1.get_token_level_score_from_leaf()
    print(f"Full response length (Idea+Code): {len(code1.responses)}")
    print(f"Idea range [0:10] tokens score:  {token_scores[0:10].unique().tolist()}")
    print(f"Code1 range [10:25] tokens score: {token_scores[10:].unique().tolist()}")
    print("=" * 50 + "\n")
    token_scores = code2.get_token_level_score_from_leaf()
    print(f"Full response length (Idea+Code): {len(code1.responses)}")
    print(f"Idea range [0:10] tokens score:  {token_scores[0:10].unique().tolist()}")
    print(f"Code2 range [10:] tokens score: {token_scores[10:].unique().tolist()}")
    print("=" * 50 + "\n")
