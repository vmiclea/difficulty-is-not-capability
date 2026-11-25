"""Closed-set prompts: full label space or top-k candidates, optionally with labelled reference images.

All variants use a minimal formulation: list the classes, answer with the name only.
Reference images, when used: each is shown with its true label and
placed before the query image.
"""

import numpy as np

PROMPT = (
    "Which {task} is shown in {target}? Choose exactly one of the following options:\n"
    "{options}\n"
    "Answer with the option name only."
)
REFERENCE_PREFIX = "The first {n} images are labelled reference examples:\n{lines}\nThe last image is the query.\n"
# Reasoning variant (the "how much reasoning" axis): same options, but the VLM first compares the
# visual cues that separate them and ends with a parseable line.
COT_INSTRUCTION = (
    "First, briefly compare the visual features that distinguish these options in the image. "
    "Then give your final choice on the last line as 'Answer: <option name>'."
)
REASONING_MODES = ("none", "cot")

# POC-style prompt (Liu et al., arXiv 2512.15748): the expert's ranked candidates with confidences,
# plus one labelled reference image per candidate. Our strongest "fair prompting" baseline.
POC_PROMPT = (
    "An expert {task} classifier ranked these candidates for the query image, with its confidence:\n{ranked}\n"
    "Considering the expert's ranking and the visual evidence, which {task} is shown in the query image? "
    "Choose exactly one of the candidates. Answer with the option name only."
)
# Name-anonymised prompt: the same reference images, but the candidates are letters, so the VLM can only
# match images; comparing it with named references separates name knowledge from visual comparison.
ANON_PROMPT = (
    "The first {n} images are reference examples of {n} different options, one image per option:\n{lines}\n"
    "The last image is the query. Which option shows the same {task} as the query image? "
    "Answer with the letter only."
)
OPTION_LETTERS = "ABCDEFGHIJ"


def build_poc_prompt(task: str, ranked: list[str], confidences: list[float], with_references: bool) -> str:
    lines = "\n".join(f"{i}. {name} ({conf:.2f})" for i, (name, conf) in enumerate(zip(ranked, confidences,
                                                                                     strict=True), start=1))
    prompt = POC_PROMPT.format(task=task, ranked=lines)
    if with_references:
        refs = "\n".join(f"Image {i}: {name}" for i, name in enumerate(ranked, start=1))
        prompt = REFERENCE_PREFIX.format(n=len(ranked), lines=refs) + prompt
    return prompt


def build_anon_prompt(task: str, n: int) -> str:
    lines = "\n".join(f"Image {i}: option {OPTION_LETTERS[i - 1]}" for i in range(1, n + 1))
    return ANON_PROMPT.format(n=n, lines=lines, task=task)


def build_prompt(
    task: str, options: list[str], reference_labels: list[str] | None = None, reasoning: str = "none"
) -> str:
    """Prompt for one query image, preceded by len(reference_labels) reference images if given."""
    option_lines = "\n".join(f"- {option}" for option in options)
    target, prefix = "this image", ""
    if reference_labels:
        lines = "\n".join(f"Image {i}: {label}" for i, label in enumerate(reference_labels, start=1))
        target, prefix = "the query image", REFERENCE_PREFIX.format(n=len(reference_labels), lines=lines)
    prompt = prefix + PROMPT.format(task=task, target=target, options=option_lines)
    if reasoning == "cot":
        prompt = prompt.replace("Answer with the option name only.", COT_INSTRUCTION)
    return prompt


def top_k_candidates(probs: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k most probable classes, highest first."""
    return np.argsort(-probs)[:k]


def candidate_options(candidate_indices: np.ndarray, classes: list[str]) -> list[str]:
    """Candidate names in alphabetical order.

    Presenting candidates in the encoder's rank order would leak its preference and add a
    position bias; "top-k + probabilities" is a separate decision mode.
    """
    return sorted(classes[int(i)] for i in candidate_indices)
