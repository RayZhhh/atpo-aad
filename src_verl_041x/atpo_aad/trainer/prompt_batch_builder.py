from typing import (
    Any,
    Dict,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    TypedDict,
    Union,
    cast,
)

import numpy as np
import torch

from verl.utils.model import compute_position_id_with_mask
from verl.utils.torch_functional import tokenize_and_postprocess_data


class ChatMessage(TypedDict, total=False):
    role: str
    content: str


ChatPrompt = Sequence[ChatMessage]
SinglePrompt = Union[str, ChatPrompt, np.ndarray, tuple[Any, ...]]
BatchPrompts = Union[Sequence[SinglePrompt], np.ndarray, tuple[SinglePrompt, ...]]


class TokenizerLike(Protocol):
    chat_template: Any
    pad_token_id: int

    def apply_chat_template(
        self, conversation: Sequence[Mapping[str, Any]], **kwargs: Any
    ) -> str: ...


def _normalize_raw_prompt(prompt: SinglePrompt) -> list[ChatMessage]:
    """Normalize a single prompt into the raw_prompt storage format."""
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]

    if isinstance(prompt, np.ndarray):
        prompt = prompt.tolist()

    if isinstance(prompt, tuple):
        prompt = list(prompt)

    if isinstance(prompt, list):
        return cast(list[ChatMessage], prompt)

    raise TypeError(f"Unsupported prompt type for raw_prompt: {type(prompt)}")


def _normalize_tokenizable_prompt(
    prompt: SinglePrompt,
    tokenizer: TokenizerLike,
    chat_template_kwargs: Dict = None,
) -> str:
    """Normalize a single prompt into a tokenizer-ready string."""
    chat_template_kwargs = chat_template_kwargs or {}

    if isinstance(prompt, str):
        if tokenizer.chat_template:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                tokenize=False,
                **chat_template_kwargs,
            )
        return prompt

    if isinstance(prompt, np.ndarray):
        prompt = prompt.tolist()

    if isinstance(prompt, tuple):
        prompt = list(prompt)

    if isinstance(prompt, list):
        if tokenizer.chat_template:
            return tokenizer.apply_chat_template(
                prompt,
                add_generation_prompt=True,
                tokenize=False,
                **chat_template_kwargs,
            )

        if len(prompt) == 1 and isinstance(prompt[0], dict) and "content" in prompt[0]:
            return prompt[0]["content"]

    raise TypeError(
        "Each sampled prompt must be either a string or a chat-style list "
        f"of messages. Got: {type(prompt)}"
    )


def build_batch_dict_from_prompts(
    batch_prompts: BatchPrompts,
    tokenizer: TokenizerLike,
    max_prompt_length: int,
    global_step: int,
    return_raw_chat: bool = False,
    extra_non_tensor_batch: Optional[Mapping[str, Sequence[Any]]] = None,
    chat_template_kwargs: Dict = None,
) -> Dict[str, Any]:
    """
    Convert a batch of prompts into the trainer-ready batch_dict.

    Each input prompt can be either a plain string or a chat-style
    message list.

    The returned batch_dict can be passed directly to
    DataProto.from_single_dict(), and satisfies the prompt-level field
    requirements expected by the current trainer before rollout.

    Args:
        batch_prompts: A batch of raw prompts.
        tokenizer: The tokenizer used to build training inputs.
        max_prompt_length: The maximum prompt length.
        global_step: The current global training step, used to generate the default index field.
        return_raw_chat: Whether to preserve raw_prompt in the output.
        extra_non_tensor_batch: Extra non-tensor fields that override the default values when provided.
        chat_template_kwargs: Kwargs passed to chat template, e.g., {'enable_thinking': False} for Qwen3 series.

    Returns:
        dict: A batch_dict containing input_ids, attention_mask,
              position_ids, and prompt-level non-tensor fields.
    """
    # Normalize common container types into a list for per-prompt processing.
    if isinstance(batch_prompts, np.ndarray):
        batch_prompts = batch_prompts.tolist()
    elif isinstance(batch_prompts, tuple):
        batch_prompts = list(batch_prompts)

    # This helper only accepts a per-sample prompt list, not a single string.
    if not isinstance(batch_prompts, list):
        raise TypeError(
            "batch_prompts must be a list/tuple/numpy array of prompts. "
            f"Got: {type(batch_prompts)}"
        )

    # The batch must be non-empty, otherwise stacking and training cannot proceed.
    batch_size = len(batch_prompts)
    if batch_size == 0:
        raise ValueError("batch_prompts must not be empty.")

    # Copy extra fields to avoid mutating the caller-provided dict in place.
    extra_non_tensor_batch = (
        {} if extra_non_tensor_batch is None else dict(extra_non_tensor_batch)
    )

    # Tokenize each prompt and collect the three core tensor fields needed
    # by training.
    input_ids_list: list[torch.Tensor] = []
    attention_mask_list: list[torch.Tensor] = []
    position_ids_list: list[torch.Tensor] = []

    for prompt in batch_prompts:
        # First normalize the prompt into a tokenizer-ready string.
        prompt_text = _normalize_tokenizable_prompt(
            prompt, tokenizer=tokenizer, chat_template_kwargs=chat_template_kwargs
        )
        input_ids, attention_mask = tokenize_and_postprocess_data(
            prompt=prompt_text,
            tokenizer=tokenizer,
            max_length=max_prompt_length,
            pad_token_id=tokenizer.pad_token_id,
            left_pad=True,
            truncation="error",
        )
        position_ids = compute_position_id_with_mask(attention_mask)

        # tokenize_and_postprocess_data returns tensors of shape (1, L);
        # extract the single-sample tensors here and stack them later.
        input_ids_list.append(input_ids[0])
        attention_mask_list.append(attention_mask[0])
        position_ids_list.append(position_ids[0])

    # Stack per-sample tensors into batch tensors used by training.
    batch_dict = {
        "input_ids": torch.stack(input_ids_list, dim=0),
        "attention_mask": torch.stack(attention_mask_list, dim=0),
        "position_ids": torch.stack(position_ids_list, dim=0),
    }

    # Provide the default non-tensor fields required by the current trainer.
    default_non_tensor_batch = {
        "index": [f"step_{global_step}_sample_{i}" for i in range(batch_size)],
        "data_source": ["dynamic_prompt_batch"] * batch_size,
        "reward_model": [{} for _ in range(batch_size)],
    }

    # Record raw_prompt when the config requires preserving raw chat data.
    if return_raw_chat:
        default_non_tensor_batch["raw_prompt"] = [  # noqa
            _normalize_raw_prompt(prompt) for prompt in batch_prompts
        ]

    # Allow the caller to override default non-tensor fields, such as
    # custom index or data_source values.
    merged_non_tensor_batch = default_non_tensor_batch
    merged_non_tensor_batch.update(extra_non_tensor_batch)

    # Every non-tensor field must align strictly with the batch size.
    for key, val in merged_non_tensor_batch.items():
        if len(val) != batch_size:
            raise ValueError(
                f"Non-tensor field '{key}' must have length {batch_size}, "
                f"got {len(val)}."
            )
        # DataProto requires non_tensor_batch values to be numpy arrays with dtype=object.
        batch_dict[key] = np.array(val, dtype=object)  # noqa

    return batch_dict
