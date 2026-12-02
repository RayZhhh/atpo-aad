import sys
from pathlib import Path
from typing import Any

import numpy as np

# When this file is executed directly, Python places the task folder on
# ``sys.path`` instead of the repository root. Insert the repository root so
# ``import algodisco...`` keeps working for smoke tests.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algodisco.base.evaluator import Evaluator, EvalResult
from algodisco.toolkit.decorators import sandbox_run

from task_examples.online_bin_packing.dataset import l1_bound_dataset, weibull_5k
from task_examples.online_bin_packing.task_definition import template_program

REQUIRED_FUNCTION_NAME = "priority"


def generate_weibull_dataset(
    num_instances: int, num_items: int, capacity_limit: int, random_seed: int
) -> dict[str, dict[str, Any]]:
    """Generate a reproducible Weibull evaluation dataset."""
    rng = np.random.RandomState(random_seed)
    dataset: dict[str, dict[str, Any]] = {}

    for i in range(num_instances):
        samples = rng.weibull(3, num_items) * 45
        samples = np.clip(samples, 1, capacity_limit)
        sizes = np.round(samples).astype(int)

        dataset[f"instance_{i}"] = {
            "capacity": capacity_limit,
            "num_items": num_items,
            "items": sizes,
        }

    return dataset


def piecewise_bin_packing_score(
    mean_bins: float, mean_num_items: float, template_score: float, l1_bounds: float
) -> float:
    """Map mean bin usage to a piecewise score in [0, 1].

    Anchor points:
    - mean_num_items -> 0.0
    - template_score -> 0.3
    - l1_bounds -> 1.0
    """
    worst = mean_num_items
    midpoint = template_score
    best = l1_bounds

    if mean_bins >= worst:
        return 0.0

    if mean_bins >= midpoint:
        denominator = worst - midpoint
        if np.isclose(denominator, 0.0):
            return 0.3
        score = 0.3 * (worst - mean_bins) / denominator
        return float(np.clip(score, 0.0, 0.3))

    if mean_bins >= best:
        denominator = midpoint - best
        if np.isclose(denominator, 0.0):
            return 1.0
        score = 0.3 + 0.7 * (midpoint - mean_bins) / denominator
        return float(np.clip(score, 0.3, 1.0))

    return 1.0


def _extract_required_callable(program_globals: dict[str, Any]) -> Any:
    """Return the task-required callable from an executed program namespace."""
    if REQUIRED_FUNCTION_NAME not in program_globals:
        raise KeyError(
            f"Expected function `{REQUIRED_FUNCTION_NAME}` was not defined. "
            f"Do not rename the required task entrypoint."
        )
    return program_globals[REQUIRED_FUNCTION_NAME]


def get_valid_bin_indices(item: float, bins: np.ndarray) -> np.ndarray:
    """Return indices of bins whose remaining capacity can fit the item."""
    return np.nonzero((bins - item) >= 0)[0]


def online_binpack(
    items: tuple[float, ...], bins: np.ndarray, priority: callable
) -> tuple[list[list[float, ...], ...], np.ndarray]:
    """Pack items online using the provided priority rule.

    The evaluator passes only valid bins to the priority function. The function
    returns one score per valid bin, and the highest-scoring bin is chosen.
    """
    packing = [[] for _ in bins]
    for item in items:
        valid_bin_indices = get_valid_bin_indices(item, bins)
        if len(valid_bin_indices) == 0:
            continue
        priorities = priority(item, bins[valid_bin_indices])
        best_bin = valid_bin_indices[np.argmax(priorities)]
        bins[best_bin] -= item
        packing[best_bin].append(item)
    packing = [bin_items for bin_items in packing if bin_items]
    return packing, bins


class OnlineBinPackingEvaluator(Evaluator):
    """Evaluate candidate priority functions for online bin packing."""

    def get_original_score(self, normalized_score) -> float:
        """Invert the normalized score back to the underlying mean bin usage."""
        score = float(normalized_score)

        if not np.isfinite(score):
            raise ValueError("normalized_score must be finite.")

        worst = float(self.mean_num_items)
        midpoint = float(self.template_score)
        best = float(self.l1_bound)

        if score <= 0.0:
            return worst

        if score >= 1.0:
            return best

        if score <= 0.3:
            denominator = worst - midpoint
            if np.isclose(denominator, 0.0):
                return midpoint
            mean_bins = worst - (score / 0.3) * denominator
            return float(mean_bins)

        denominator = midpoint - best
        if np.isclose(denominator, 0.0):
            return best

        mean_bins = midpoint - ((score - 0.3) / 0.7) * denominator
        return float(mean_bins)

    def __init__(
        self,
        capacity: int = 100,
        num_items: int = 5000,
        num_instances: int = 5,
        use_default_dataset: bool = True,
        random_seed: int = 2026,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.capacity = capacity
        self.num_items = num_items
        self.num_instances = num_instances
        self.use_default_dataset = use_default_dataset
        self.random_seed = random_seed
        self.instances = self._load_instances()
        self.mean_num_items = float(
            np.mean([instance["num_items"] for instance in self.instances.values()])
        )
        self.l1_bound = float(l1_bound_dataset(self.instances))
        self.template_score = self._compute_template_score()
        self.tempalte_score = self.template_score

    def _load_instances(self) -> dict[str, dict[str, Any]]:
        """Load bundled instances or generate a reproducible Weibull dataset."""
        if self.use_default_dataset:
            return weibull_5k

        return generate_weibull_dataset(
            num_instances=self.num_instances,
            num_items=self.num_items,
            capacity_limit=self.capacity,
            random_seed=self.random_seed,
        )

    def _load_template_program(self) -> str:
        """Load the template algorithm source from the task text file."""
        template_path = Path(__file__).resolve().parent / "template_algo.txt"
        return template_path.read_text(encoding="utf-8")

    def _compute_mean_bins(self, priority_func: callable) -> float:
        """Compute the mean number of bins used across the dataset."""
        num_bins_list = []

        for instance in self.instances.values():
            capacity = instance["capacity"]
            items = tuple(instance["items"])
            bins = np.array([capacity for _ in range(instance["num_items"])])
            _, bins_packed = online_binpack(items, bins, priority_func)
            num_bins_list.append((bins_packed != capacity).sum())

        return float(np.mean(num_bins_list))

    def _compute_template_score(self) -> float:
        """Evaluate the template algorithm once and cache its mean bin usage."""
        template_program_str = self._load_template_program()
        g = {}
        exec(template_program_str, g)
        priority_func = _extract_required_callable(g)
        return self._compute_mean_bins(priority_func)

    @sandbox_run(timeout=30, redirect_to_devnull=True)
    def evaluate_program(self, program_str: str):
        """Execute a candidate program and score mean bin usage."""
        g = {}
        exec(program_str, g)
        priority_func = _extract_required_callable(g)
        mean_bins = self._compute_mean_bins(priority_func)
        score = piecewise_bin_packing_score(
            mean_bins=mean_bins,
            mean_num_items=self.mean_num_items,
            template_score=self.template_score,
            l1_bounds=self.l1_bound,
        )

        return {
            "score": score,
            "mean_bins": float(mean_bins),
            "l1_bound": float(self.l1_bound),
            "template_score": float(self.template_score),
        }


def main() -> None:
    """Run a simple smoke test with the bundled template program."""
    evaluator = OnlineBinPackingEvaluator()
    result = evaluator.evaluate_program(template_program)
    if result is None:
        raise RuntimeError("Template evaluation failed inside the sandbox.")

    print("Online Bin Packing Template Evaluation")
    print(f"instances: {len(evaluator.instances)}")
    print(f"score: {result['score']}")
    print(f"execution_time: {result.get('execution_time')}")
    print(f"error_msg: {result.get('error_msg')}")


if __name__ == "__main__":
    main()
