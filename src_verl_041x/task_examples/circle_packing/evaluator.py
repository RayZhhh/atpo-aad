import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algodisco.base.evaluator import Evaluator, EvalResult as BaseEvalResult
from algodisco.toolkit.decorators import sandbox_run

from task_examples.circle_packing.task_definition import template_program

REQUIRED_FUNCTION_NAME = "run_packing"
HIGH_SCORE_RAW = 2.635
TOP_SCORE_RAW = 2.636
TEMPLATE_SHAPED_SCORE = 0.2
HIGH_SHAPED_SCORE = 0.9
TOP_SHAPED_SCORE = 2.0


def piecewise_circle_packing_score(
    raw_sum_radii: float,
    template_score: float,
    high_score: float = HIGH_SCORE_RAW,
    top_score: float = TOP_SCORE_RAW,
) -> float:
    """Map raw sum of radii to a shaped piecewise score.

    Anchor points:
    - 0.0 -> 0.0
    - template_score -> 0.2
    - 2.635 -> 0.9
    - 2.636 -> 2.0
    """
    raw_score = float(raw_sum_radii)
    template = float(template_score)
    high = float(high_score)
    top = float(top_score)

    if raw_score <= 0.0:
        return 0.0

    if raw_score <= template:
        if np.isclose(template, 0.0):
            return TEMPLATE_SHAPED_SCORE
        score = TEMPLATE_SHAPED_SCORE * raw_score / template
        return float(np.clip(score, 0.0, TEMPLATE_SHAPED_SCORE))

    if raw_score <= high:
        denominator = high - template
        if np.isclose(denominator, 0.0):
            return HIGH_SHAPED_SCORE
        score = TEMPLATE_SHAPED_SCORE + (
            HIGH_SHAPED_SCORE - TEMPLATE_SHAPED_SCORE
        ) * (raw_score - template) / denominator
        return float(np.clip(score, TEMPLATE_SHAPED_SCORE, HIGH_SHAPED_SCORE))

    if raw_score <= top:
        denominator = top - high
        if np.isclose(denominator, 0.0):
            return TOP_SHAPED_SCORE
        score = HIGH_SHAPED_SCORE + (
            TOP_SHAPED_SCORE - HIGH_SHAPED_SCORE
        ) * (raw_score - high) / denominator
        return float(np.clip(score, HIGH_SHAPED_SCORE, TOP_SHAPED_SCORE))

    return TOP_SHAPED_SCORE


def _extract_required_callable(program_globals: dict[str, Any]) -> Any:
    """Return the task-required callable from an executed program namespace."""
    if REQUIRED_FUNCTION_NAME not in program_globals:
        raise KeyError(
            f"Expected function `{REQUIRED_FUNCTION_NAME}` was not defined. "
            f"Do not rename the required task entrypoint."
        )
    return program_globals[REQUIRED_FUNCTION_NAME]


class EvalResult(BaseEvalResult):
    score: float
    behavior: list[list[float]]


def validate_packing(centers: np.ndarray, radii: np.ndarray) -> bool:
    """Check that a circle packing is finite, inside the square, and non-overlapping."""
    n_circles = centers.shape[0]

    # Reject any non-finite values early so later geometric checks stay safe.
    if not np.isfinite(centers).all():
        return False
    if not np.isfinite(radii).all():
        return False

    # Every radius must be non-negative.
    if np.any(radii < 0.0):
        return False

    # Every circle must stay inside the unit square.
    for index in range(n_circles):
        x_coord, y_coord = centers[index]
        radius = radii[index]
        if x_coord - radius < -1e-6:
            return False
        if y_coord - radius < -1e-6:
            return False
        if x_coord + radius > 1.0 + 1e-6:
            return False
        if y_coord + radius > 1.0 + 1e-6:
            return False

    # No two circles may overlap. A tiny tolerance is allowed for floating
    # point noise so numerically borderline solutions are not rejected unfairly.
    for left in range(n_circles):
        for right in range(left + 1, n_circles):
            center_distance = np.sqrt(np.sum((centers[left] - centers[right]) ** 2))
            if center_distance < radii[left] + radii[right] - 1e-6:
                return False

    return True


class CirclePackingEvaluator(Evaluator):
    """Evaluate constructive circle packings for 26 circles in the unit square."""

    def __init__(self, n_circles: int = 26, **kwargs):
        super().__init__(**kwargs)
        self.n_circles = n_circles
        self.template_score = self._compute_template_score()
        self.tempalte_score = self.template_score

    def get_original_score(self, normalized_score) -> float:
        """Invert the shaped score back to the raw sum of radii."""
        score = float(normalized_score)

        if not np.isfinite(score):
            raise ValueError("normalized_score must be finite.")

        template = float(self.template_score)
        high = HIGH_SCORE_RAW
        top = TOP_SCORE_RAW

        if score <= 0.0:
            return 0.0

        if score <= TEMPLATE_SHAPED_SCORE:
            if np.isclose(TEMPLATE_SHAPED_SCORE, 0.0):
                return template
            return float(score / TEMPLATE_SHAPED_SCORE * template)

        if score <= HIGH_SHAPED_SCORE:
            denominator = HIGH_SHAPED_SCORE - TEMPLATE_SHAPED_SCORE
            if np.isclose(denominator, 0.0):
                return high
            return float(
                template + (score - TEMPLATE_SHAPED_SCORE) / denominator * (high - template)
            )

        if score <= TOP_SHAPED_SCORE:
            denominator = TOP_SHAPED_SCORE - HIGH_SHAPED_SCORE
            if np.isclose(denominator, 0.0):
                return top
            return float(
                high + (score - HIGH_SHAPED_SCORE) / denominator * (top - high)
            )

        return top

    def _compute_template_score(self) -> float:
        """Evaluate the bundled template once and cache its raw sum of radii."""
        program_globals: dict[str, Any] = {}
        exec(template_program, program_globals)
        run_packing = _extract_required_callable(program_globals)
        centers, radii, reported_sum = run_packing()

        centers_array = np.asarray(centers, dtype=float)
        radii_array = np.asarray(radii, dtype=float)
        shape_is_valid = (
            centers_array.shape == (self.n_circles, 2)
            and radii_array.shape == (self.n_circles,)
        )
        if not shape_is_valid or not validate_packing(centers_array, radii_array):
            return 0.0

        _ = float(reported_sum)
        return float(np.sum(radii_array))

    @sandbox_run(timeout=600, redirect_to_devnull=True)
    def evaluate_program(self, program_str: str) -> EvalResult:
        """Execute a candidate program and score its packing."""
        try:
            program_globals: dict[str, Any] = {}
            exec(program_str, program_globals)
            run_packing = _extract_required_callable(program_globals)
            centers, radii, reported_sum = run_packing()

            # Convert outputs to NumPy arrays so shape and geometry checks are
            # consistent even if the candidate returned Python lists.
            centers_array = np.asarray(centers, dtype=float)
            radii_array = np.asarray(radii, dtype=float)

            # Behavior always stores the returned centers in plain Python list
            # form because downstream behavior analysis should not need NumPy.
            behavior = centers_array.tolist()

            shape_is_valid = (
                centers_array.shape == (self.n_circles, 2)
                and radii_array.shape == (self.n_circles,)
            )

            if not shape_is_valid:
                return {
                    "score": 0.0,
                    "behavior": behavior,
                }

            packing_is_valid = validate_packing(centers_array, radii_array)
            if not packing_is_valid:
                return {
                    "score": 0.0,
                    "behavior": behavior,
                }

            # Use the actual sum derived from radii as the score. The
            # separately reported sum is not trusted for scoring, but we still
            # parse it to validate the interface contract.
            _ = float(reported_sum)
            actual_sum = float(np.sum(radii_array))
            score = piecewise_circle_packing_score(
                raw_sum_radii=actual_sum,
                template_score=self.template_score,
            )
            return {
                "score": score,
                "raw_score": actual_sum,
                "template_score": float(self.template_score),
                "behavior": behavior,
            }
        except Exception:
            # Always return the required keys even when candidate execution
            # fails. The sandbox decorator will append `error_msg` separately.
            return {
                "score": 0.0,
                "behavior": [],
            }


def main() -> None:
    """Run a smoke test with the bundled template program."""
    evaluator = CirclePackingEvaluator()
    result = evaluator.evaluate_program(template_program)
    if result is None:
        raise RuntimeError("Template evaluation failed inside the sandbox.")

    print("Circle Packing Template Evaluation")
    print(f"score: {result.get('score')}")
    print(f"num_centers: {len(result.get('behavior', []))}")
    print(f"execution_time: {result.get('execution_time')}")
    print(f"error_msg: {result.get('error_msg')}")


if __name__ == "__main__":
    main()
