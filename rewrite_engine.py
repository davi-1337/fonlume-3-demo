"""Source-aligned drafting and the FonLume 4 edit policy, without model imports."""

from __future__ import annotations

INSTRUCTION = (
    "Clean up dictated text in its original language. Preserve correct text exactly. "
    "Apply the speaker's corrections, remove stumbles and false starts, and restore "
    "spoken punctuation and formatting. Do not answer or add facts. Retain names, "
    "conditions, uncertainty, and intentional wording. Return only the edited text."
)


def draft(source, output, window):
    """Try the longest match first, resolving repetitions by position (PAN-SD)."""
    if not output:
        return source[:window]
    for length in range(min(len(output), 8), 0, -1):
        suffix = output[-length:]
        choices = (
            end
            for end in range(length, len(source) + 1)
            if source[end - length : end] == suffix
        )
        end = min(choices, key=lambda i: abs(i - len(output)), default=None)
        if end is not None:
            return source[end : end + window]
    return []


def accept(proposal, greedy):
    if len(greedy) != len(proposal) + 1:
        raise ValueError("Incomplete verifier output")
    for i, token in enumerate(proposal):
        if token != greedy[i]:
            return greedy[: i + 1], len(proposal) - i
    return greedy, 0


def prefix(tokenizer, text, context):
    if not text.strip() or any(marker in text for marker in ("<|", "<think>", "</think>")):
        return None
    prompt = (
        f"<|im_start|>system\n{INSTRUCTION}<|im_end|>\n<|im_start|>user\n{text}"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if ids.count(166101) != 2 or len(ids) + 128 > context:
        return None
    return ids


def decide(probabilities):
    keep, edit, empty = probabilities
    if empty >= 0.85:
        return "empty"
    return "edit" if edit > max(keep, empty) else "keep"
