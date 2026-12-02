import traceback
from concurrent.futures import ThreadPoolExecutor
from enum import Enum

import os
from typing import List, Dict, Tuple
import numpy as np

from atpo_aad.rollout.tree_node import TreeNode
from algodisco.base.search_method import IterativeSearchBase
from algodisco.base.algo import AlgoProto

DEBUG = __name__ == "__main__" and bool(os.environ.get("DEBUG"))


def debug_print(*args, **kwargs):
    if DEBUG:
        print(*args, **kwargs)


class AlgoRewardState(Enum):
    EXTRACT_FAILED = "__EXTRACT_FAILED__"
    EVALUATE_FAILED = "__EVALUATE_FAILED__"
    WRONG_GENERATION_FORMAT = "__WRONG_GENERATION_FORMAT__"
    EVALUATE_SUCCESS = "__EXTRACT_SUCCESS__"


class AlgoTreeRewardManager:
    WRONG_FORMAT_SCORE = -1.0
    EXTRACT_FAILED_SCORE = -1.0
    EVALUATE_FAILED_SCORE = -0.5

    def __init__(
        self,
        search_method: IterativeSearchBase,
        language: str = "python",
        max_workers: int = os.cpu_count(),
    ):
        self.search_method = search_method
        self.language = language
        self.max_workers = max_workers

    def _syntax_similarity(self, code1: str, code2: str):
        from algodisco.third_party.codebleu.syntax_match import calc_syntax_match

        sim1 = calc_syntax_match([code1], code2, lang=self.language)
        sim2 = calc_syntax_match([code2], code1, lang=self.language)
        return float((sim1 + sim2) / 2)

    def _safe_calc_syntax_novelty_score(
        self, candidate_code: str, references: List[str]
    ):
        try:
            sim_score = []
            # Calculate similarity score between.
            # the candidate_code and each reference code.
            for ref in references:
                sim = self._syntax_similarity(candidate_code, ref)
                # Skip non-finite similarities to prevent NaN/Inf from
                # contaminating the whole novelty score.
                if not np.isfinite(sim):
                    continue
                sim_score.append(sim)

            # Fall back to 0 novelty if all similarity values are invalid.
            if len(sim_score) == 0:
                return 0.0

            avg_sim_score = float(np.mean(sim_score))
            # Explicitly guard against non-finite means to avoid silently returning NaN.
            if not np.isfinite(avg_sim_score):
                return 0.0

            # Calculate novelty score.
            novelty_score = 0.01 * (1 - avg_sim_score)
            # Apply one more safeguard to ensure the final novelty is finite.
            if not np.isfinite(novelty_score):
                return 0.0

            return float(novelty_score)
        except:  # noqa
            if DEBUG:
                traceback.print_exc()
            # When meeting error, return 0.
            return 0.0

    def _calc_group_syntax_novelty_score(self, algos: List[AlgoProto]):
        novelty_score_dict = {}
        for i, algo in enumerate(algos):
            tree_node_uid = algo.get("tree_node_uid")

            # If the code is invalid, set the novelty to 0.
            if algo["evaluate_state"] in [
                AlgoRewardState.EXTRACT_FAILED,
                AlgoRewardState.EVALUATE_FAILED,
                AlgoRewardState.WRONG_GENERATION_FORMAT,
            ]:
                novelty_score_dict[tree_node_uid] = 0.0
                continue

            # Construct candidate and reference code.
            candidate = algo.program
            references = algos[0:i] + algos[i + 1 :]
            references = [
                ref_algo.program for ref_algo in references if ref_algo.program
            ]

            if references:
                # Calculate novelty score if there is reference.
                novelty_score_dict[tree_node_uid] = (
                    self._safe_calc_syntax_novelty_score(candidate, references)
                )
            else:
                # Set the novelty score to 0 if the reference code is empty.
                novelty_score_dict[tree_node_uid] = 0.0

        return novelty_score_dict

    def _init_algos_from_tree_nodes(
        self, tree_nodes: List[TreeNode]
    ) -> List[AlgoProto]:
        """
        Build AlgoProto objects from tree leaf nodes before extraction/evaluation.

        We keep the raw generated code text in `response_text`, and mark
        wrong-format generations as early as possible so they can skip the
        later extraction/evaluation stages.
        """
        algos: List[AlgoProto] = []
        for node in tree_nodes:
            algo = AlgoProto.from_dict(
                {
                    "response_text": node.extra_info.get("code_str", ""),
                    "language": self.language,
                    "tree_node_uid": node.node_uid,
                    "prompt_index": node.extra_info.get("prompt_index"),
                }
            )
            # If format is invalid, mark it early.
            if not node.extra_info.get("is_valid_format", True):
                algo["evaluate_state"] = AlgoRewardState.WRONG_GENERATION_FORMAT
            algos.append(algo)

        return algos

    def _extract_algos_from_responses(self, algos: List[AlgoProto]) -> List[AlgoProto]:
        """
        Extract program strings from model responses.

        This stage parses the response into code and immediately marks
        extraction failures, so later stages do not need a separate pass.
        """
        for i, algo in enumerate(algos):
            # Skip algorithms that has wrong generation format.
            if algo.get("evaluate_state") == AlgoRewardState.WRONG_GENERATION_FORMAT:
                continue

            try:
                # Extract algorithm using the API provided by the search method.
                # The search method will read "algo.response_text" field,
                # the extracted program will update to the "algo.program" field.
                algos[i] = self.search_method.extract_algo_from_response(algo)
                # >>>>>>>>>>>>>>>>>>>> DEBUG >>>>>>>>>>>>>>>>>>>>
                if DEBUG and not algos[i].program:
                    debug_print(f"Failed to extract algo from response:\n {algo}")
                # <<<<<<<<<<<<<<<<<<<< DEBUG <<<<<<<<<<<<<<<<<<<<
            except:  # noqa
                pass

            # Mark extraction failures in the same stage so the next step can
            # directly decide whether to dispatch the evaluator.
            if algos[i].program is None or algos[i].program == "":
                algos[i]["evaluate_state"] = AlgoRewardState.EXTRACT_FAILED

        return algos

    def _evaluate_algos(self, algos: List[AlgoProto]) -> List[AlgoProto]:
        """
        Evaluate all candidates in parallel.

        Invalid-format / extract-failed samples bypass the real evaluator and
        are passed through directly. This function also normalizes evaluator
        outputs into concrete reward states, so later stages can consume them
        without another state-update pass.
        """
        # Evaluate all algorithms by using API of the search method.
        with ThreadPoolExecutor(max_workers=self.max_workers) as thread_pool:
            algo_eval_futures = []
            for algo in algos:
                # If the algorithm has wrong generation format, or the code fails to be extracted,
                # we just skip evaluation by executing a fake evaluation function.
                if algo.get("evaluate_state") in [
                    AlgoRewardState.EXTRACT_FAILED,
                    AlgoRewardState.WRONG_GENERATION_FORMAT,
                ]:
                    # Mock a future that just returns the algo directly.
                    def mock_eval(algo_):
                        return algo_

                    future = thread_pool.submit(mock_eval, algo)
                else:
                    # Evaluate using the API of search method.
                    future = thread_pool.submit(self.search_method.evaluate, algo)
                algo_eval_futures.append(future)

            # Wait until all algos are evaluated.
            algos = [future.result() for future in algo_eval_futures]

        # Update evaluation state of each evaluated code.
        # The search method will set the score to "algo.score" field.
        for algo in algos:
            # Skip unevaluated algos.
            if algo.get("evaluate_state") in [
                AlgoRewardState.EXTRACT_FAILED,
                AlgoRewardState.WRONG_GENERATION_FORMAT,
            ]:
                continue

            # Treat non-finite scores as evaluation failures so NaN/Inf do not
            # enter the downstream training pipeline.
            if algo.score is None or not np.isfinite(algo.score):
                # Add evaluation failed sign if the code is successfully extracted.
                if algo.get("evaluate_state") is None:
                    algo["evaluate_state"] = AlgoRewardState.EVALUATE_FAILED
            else:
                # Add evaluation success sign if evaluation success.
                algo["evaluate_state"] = AlgoRewardState.EVALUATE_SUCCESS

            assert algo.get("evaluate_state") is not None

        return algos

    def _build_evaluate_score_dict(self, algos: List[AlgoProto]) -> Dict[str, float]:
        """
        Convert evaluator outputs into scalar reward values.

        This is the raw reward before novelty score or any subclass-specific
        reward shaping is applied.
        """
        evaluate_score_dict: Dict[str, float] = {}
        for algo in algos:
            node_id = algo.get("tree_node_uid")
            if algo.get("evaluate_state") == AlgoRewardState.WRONG_GENERATION_FORMAT:
                evaluate_score_dict[node_id] = self.WRONG_FORMAT_SCORE
            elif algo.get("evaluate_state") == AlgoRewardState.EXTRACT_FAILED:
                evaluate_score_dict[node_id] = self.EXTRACT_FAILED_SCORE
            elif algo.get("evaluate_state") == AlgoRewardState.EVALUATE_FAILED:
                evaluate_score_dict[node_id] = self.EVALUATE_FAILED_SCORE
            else:
                evaluate_score_dict[node_id] = float(algo.score)

        return evaluate_score_dict

    def _build_novelty_score_dict(
        self, algos: List[AlgoProto], tree_nodes: List[TreeNode]
    ) -> Dict[str, float]:
        """
        Compute syntax novelty score for each candidate inside its idea group.

        This helper owns both:
        - grouping candidates by tree/idea uid
        - computing novelty inside each group

        Keeping these two steps together makes the novelty stage easier to read,
        because callers only care about the final novelty score dict.
        """
        idea_group: Dict[str, List[AlgoProto]] = {}
        for algo, tree_node in zip(algos, tree_nodes):
            if tree_node.tree_uid not in idea_group:
                idea_group[tree_node.tree_uid] = [algo]
            else:
                idea_group[tree_node.tree_uid].append(algo)

        novelty_score_dict: Dict[str, float] = {}
        for _, algo_group in idea_group.items():
            group_novel_score = self._calc_group_syntax_novelty_score(algo_group)
            novelty_score_dict.update(group_novel_score)

        return novelty_score_dict

    def _apply_scores_to_tree_nodes(
        self,
        algos: List[AlgoProto],
        tree_nodes: List[TreeNode],
        evaluate_score_dict: Dict[str, float],
        novelty_score_dict: Dict[str, float],
    ) -> None:
        """
        Merge score components and write the final score back to tree nodes.

        Base score composition:
        - raw evaluator score
        - syntax novelty score

        Subclasses can override this method to inject extra reward shaping while
        still reusing the rest of the `compute_score` pipeline.
        """
        for algo, tree_node in zip(algos, tree_nodes):
            node_id = algo.get("tree_node_uid")

            # Update valid_program status based on evaluation state.
            if algo.get("evaluate_state") in [
                AlgoRewardState.EXTRACT_FAILED,
                AlgoRewardState.EVALUATE_FAILED,
                AlgoRewardState.WRONG_GENERATION_FORMAT,
            ]:
                tree_node.valid_program = False

            raw_evaluate_score = float(evaluate_score_dict[node_id])
            syntax_novelty_score = float(novelty_score_dict[node_id])
            final_score = raw_evaluate_score + syntax_novelty_score

            # Apply a final guard against non-finite scores before writing
            # them back to leaf nodes.
            if not np.isfinite(final_score):
                tree_node.valid_program = False
                final_score = self.EVALUATE_FAILED_SCORE

            # Store intermediate components for later inspection/debugging.
            algo["raw_evaluate_score"] = raw_evaluate_score
            algo["syntax_novelty_score"] = syntax_novelty_score
            tree_node.extra_info["raw_evaluate_score"] = raw_evaluate_score
            tree_node.extra_info["syntax_novelty_score"] = syntax_novelty_score
            tree_node.set_leaf_original_score(float(final_score))

    def compute_score(
        self, tree_nodes: List[TreeNode]
    ) -> Tuple[List[AlgoProto], List[TreeNode]]:
        # Step 1: Initialize AlgoProto objects from rollout tree leaf nodes.
        algos = self._init_algos_from_tree_nodes(tree_nodes)

        # Step 2: Extract executable program strings from model responses.
        algos = self._extract_algos_from_responses(algos)

        # Step 3: Run evaluator in parallel for the remaining valid candidates.
        # This stage also finalizes each candidate's evaluation state.
        algos = self._evaluate_algos(algos)

        # Step 4: Convert evaluator outputs into raw scalar reward values.
        evaluate_score_dict = self._build_evaluate_score_dict(algos)

        # Step 5: Group candidates by idea/tree and compute per-group novelty.
        novelty_score_dict = self._build_novelty_score_dict(algos, tree_nodes)

        # Step 6: Merge score components and write final scores back to nodes.
        self._apply_scores_to_tree_nodes(
            algos=algos,
            tree_nodes=tree_nodes,
            evaluate_score_dict=evaluate_score_dict,
            novelty_score_dict=novelty_score_dict,
        )

        return algos, tree_nodes
