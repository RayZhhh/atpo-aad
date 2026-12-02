import copy
import dataclasses
import random
from typing import List, Optional

from algodisco.base.algo import AlgoProto


@dataclasses.dataclass()
class PromptItem:
    """A replayable prompt candidate and its remaining replay budget."""

    algo_proto_with_prompt: AlgoProto
    count: int = 1


class PromptBuffer:
    """Store high-quality prompt candidates for limited replay."""

    def __init__(self, u_max=1):
        """Create an empty replay buffer.

        Args:
            u_max: Maximum number of times each registered prompt can be sampled.
        """
        self._u_max = u_max
        self._replay_buffer: List[PromptItem] = []

    def clear_replay_buffer(self):
        """Remove all registered prompt candidates."""
        self._replay_buffer = []

    def update_buffer(self):
        """Drop prompt candidates that have exhausted their replay budget."""
        self._replay_buffer = [item for item in self._replay_buffer if item.count > 0]

    def __len__(self):
        """Return the number of currently replayable prompt candidates."""
        return len(self._replay_buffer)

    def sample_algo_proto_with_prompt(self) -> Optional[AlgoProto]:
        """Sample one prompt candidate and decrement its remaining replay count."""
        if len(self._replay_buffer) == 0:
            return None
        selected_prompt_item = random.choice(self._replay_buffer)
        selected_prompt_item.count -= 1
        prompt_str = selected_prompt_item.algo_proto_with_prompt
        self.update_buffer()
        return prompt_str

    def register_algo_proto_with_prompt(self, algo_proto: AlgoProto):
        """Register an AlgoProto containing a prompt for future replay."""
        algo_proto = copy.deepcopy(algo_proto)
        self._replay_buffer.append(PromptItem(algo_proto, self._u_max))
