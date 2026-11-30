r"""Run one VLM over a class-stratified image subset and cache every answer.

Decision modes:
    direct  the VLM chooses among all classes ("full label space")
    topk    the VLM chooses among the stage-0 top-k classes ("top-k constrained")
Optional retrieval adds labelled training images before the query ("top-k + visual references"):
    knn          the --n-refs most similar training images
    class_aware  the most similar training image of each candidate class (topk only)
Reasoning (--reasoning cot) asks for a short comparison of the options before an "Answer:" line;
thinking models (models.yaml `thinking: true`) reason on their own. Both get a larger token limit.
--route-budget F asks only about the F least-confident images of each subset (top-1 probability),
i.e. the images any router with call rate <= F would defer; used for the costly reasoning runs.
Prompt styles:
    minimal  dataset-agnostic; candidates in alphabetical order (the default for new experiments)

Each answer is appended to a JSONL file as soon as it is produced; re-running a command skips
images already answered, so a Colab disconnect loses at most one image. Peak VRAM is saved
next to the answers.

Usage:
    python scripts/run_vlm.py --vlm qwen3vl_8b --mode direct
    python scripts/run_vlm.py --vlm qwen3vl_8b --mode topk --stage0 dinov2_vitb14@518-ft1-s42
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from PIL import Image
from tqdm.auto import tqdm

from vfmvlm.artifacts import (
    append_jsonl,
    embeddings_path,
    load_arrays,
    resume_jsonl,
    stage0_path,
    vlm_mode,
    vlm_path,
    write_json,
)
from vfmvlm.config import load_config
from vfmvlm.data import DATASET_NAMES, load_dataset, stratified_subset
from vfmvlm.metrics import INVALID
from vfmvlm.models import list_vlms, load_vlm
from vfmvlm.prompts import (
    ANON_PROMPT,
    OPTION_LETTERS,
    POC_PROMPT,
    PROMPT,
    REASONING_MODES,
    REFERENCE_PREFIX,
    build_anon_prompt,
    build_poc_prompt,
    build_prompt,
    candidate_options,
    top_k_candidates,
)
from vfmvlm.retrieval import RETRIEVAL_POLICIES, class_aware_neighbors, nearest_neighbors
from vfmvlm.utils import peak_memory_gb, reset_peak_memory
from vfmvlm.vlm import VisionLanguageModel, VLMOutput, parse_choice

PROMPT_STYLES = ("minimal", "poc", "anon")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vlm", required=True, choices=list_vlms())
    parser.add_argument("--mode", required=True, choices=("direct", "topk"))
    parser.add_argument("--stage0", help="stage-0 name including the seed suffix (topk mode)")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NAMES), choices=DATASET_NAMES)
    parser.add_argument("--splits", nargs="+", default=["val", "test"], choices=("val", "test"))
    parser.add_argument("--n", type=int, default=1000, help="stratified subset size per split; 0 = whole split")
    parser.add_argument("--retrieval", default="none", choices=RETRIEVAL_POLICIES)
    parser.add_argument("--retrieval-encoder", help="frozen encoder tag whose embeddings select references")
    parser.add_argument("--n-refs", type=int, default=2, help="reference images for --retrieval knn")
    parser.add_argument("--prompt-style", default="minimal", choices=PROMPT_STYLES)
    parser.add_argument("--reasoning", default="none", choices=REASONING_MODES)
    parser.add_argument("--max-new-tokens", type=int, help="default: the model's; 768 with reasoning, 2048 thinking")
    parser.add_argument("--route-budget", type=float, default=0.0,
                        help="only the least-confident share of each subset (topk mode); 0 = every image")
    parser.add_argument("--workers", type=int, default=8, help="parallel requests for API backends")
    parser.add_argument("--limit", type=int, default=0,
                        help="answer at most this many new images per split (pilots); 0 = no limit")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.route_budget and args.mode != "topk":
        parser.error("--route-budget needs stage-0 confidences, i.e. --mode topk")
    if args.reasoning != "none" and args.prompt_style != "minimal":
        parser.error("reasoning uses the minimal prompt")

    if args.mode == "topk" and not args.stage0:
        parser.error("--stage0 is required in topk mode")
    if args.retrieval == "class_aware" and args.mode != "topk":
        parser.error("class_aware retrieval needs candidate classes, i.e. --mode topk")
    if args.retrieval != "none" and not args.retrieval_encoder:
        parser.error("--retrieval-encoder is required with retrieval")
    if args.prompt_style == "anon" and args.retrieval != "class_aware":
        parser.error("--prompt-style anon needs one reference per candidate, i.e. --retrieval class_aware")
    if args.prompt_style != "minimal" and args.mode != "topk":
        parser.error("this prompt style is candidate-constrained, i.e. --mode topk")
    return args


def main() -> None:
    args = parse_args()
    mode = vlm_mode(args.stage0 if args.mode == "topk" else None, args.k, args.retrieval, args.n_refs,
                    args.retrieval_encoder, args.prompt_style, args.reasoning)
    tasks = load_config("datasets")["datasets"]
    vlm = load_vlm(args.vlm)
    thinking = bool(vlm.spec.get("thinking"))
    reasons = thinking or args.reasoning != "none"
    max_new_tokens = args.max_new_tokens or (2048 if thinking else 768 if reasons else None)
    reset_peak_memory()

    for name in args.datasets:
        references = None
        if args.retrieval != "none":
            train_set = load_dataset(name, "train")
            train_emb = load_arrays(embeddings_path(args.retrieval_encoder, name, "train"))
            if train_emb["ids"].tolist() != train_set.ids:
                raise ValueError(f"{name}: cached train embeddings do not match the train split; re-extract them.")
            references = (train_set, train_emb)

        for split in args.splits:
            dataset = load_dataset(name, split)
            selected = stratified_subset(dataset.labels, args.n, args.seed)
            probs_by_id = None
            if args.mode == "topk":
                stage0 = load_arrays(stage0_path(args.stage0, name, split))
                if stage0["classes"].tolist() != dataset.classes:
                    raise ValueError(f"{name}: stage-0 class list differs from the dataset's; re-run stage 0.")
                probs_by_id = dict(zip(stage0["ids"].tolist(), stage0["probs"], strict=True))
                if args.route_budget:
                    selected = _least_confident(selected, dataset.ids, probs_by_id, args.route_budget)
            query_by_id = None
            if references is not None:
                split_emb = load_arrays(embeddings_path(args.retrieval_encoder, name, split))
                query_by_id = dict(zip(split_emb["ids"].tolist(), split_emb["embeddings"], strict=True))

            path = vlm_path(args.vlm, name, split, mode)
            done = {row["id"] for row in resume_jsonl(path)}
            todo = [i for i in selected if dataset.ids[i] not in done]
            if args.limit:
                todo = todo[:args.limit]
            # Loop variables are bound as defaults: the pool is drained within this iteration anyway.
            def answer_one(i: int, dataset=dataset, probs_by_id=probs_by_id, references=references,
                           query_by_id=query_by_id, name=name) -> dict:
                item = dataset[int(i)]
                candidates = None if probs_by_id is None else top_k_candidates(probs_by_id[item["id"]], args.k)
                refs = _references(args, references, query_by_id, item["id"], candidates, dataset.classes)
                probs = None if probs_by_id is None else probs_by_id[item["id"]]
                output, options = _ask(vlm, args.prompt_style, tasks[name]["task"], item["image"],
                                       candidates, dataset.classes, refs, args.reasoning, max_new_tokens, probs)
                # Every answer is parsed from its final statement (vfmvlm.vlm.parse_choice); POC lists ranks.
                answer = parse_choice(output.text, list(options), ranked=args.prompt_style == "poc", spec=vlm.spec)
                return {
                    "id": item["id"],
                    "label": item["label"],
                    "pred": options[answer] if answer is not None else INVALID,
                    "raw": output.text,
                    "candidates": None if candidates is None else [int(c) for c in candidates],
                    "gt_in_candidates": True if candidates is None else bool(np.isin(item["label"], candidates)),
                    "references": [ref_item["id"] for ref_item, _ in refs],
                    "input_tokens": output.input_tokens,
                    "output_tokens": output.output_tokens,
                    "reasoning_tokens": output.reasoning_tokens,
                    "latency_s": round(output.latency_s, 4),
                }

            # Local models answer one image at a time; API models are I/O-bound, so a few run in parallel.
            # Rows are appended as they finish, so an interruption loses at most the in-flight requests.
            workers = args.workers if vlm.spec.get("backend") else 1
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(answer_one, i) for i in todo]
                # as_completed: one slow request no longer holds back the rows finished after it
                for future in tqdm(as_completed(futures), total=len(todo), desc=f"{args.vlm}/{name}/{split}"):
                    append_jsonl(path, future.result())

            templates = {"minimal": (PROMPT, REFERENCE_PREFIX),
                         "poc": (POC_PROMPT, REFERENCE_PREFIX), "anon": (ANON_PROMPT,)}[args.prompt_style]
            write_json(path.with_suffix(".run.json"), {
                "vlm": args.vlm, "hf_id": vlm.spec["hf_id"], "dataset": name, "split": split, "mode": mode,
                "selection": f"stratified:n={args.n},seed={args.seed},route_budget={args.route_budget}",
                "n_selected": int(len(selected)), "reasoning": args.reasoning, "thinking": thinking,
                "max_new_tokens": max_new_tokens,
                "prompt_templates": templates, "peak_vram_gb": round(peak_memory_gb(), 2),
            })
            print(f"{name}/{split}: {len(selected)} images ({len(todo)} new) -> {path}")

    vlm.unload()


def _ask(
    vlm: VisionLanguageModel, style: str, task: str, image: Image.Image, candidates: np.ndarray | None,
    classes: list[str], refs: list[tuple[dict, float]], reasoning: str = "none", max_new_tokens: int | None = None,
    probs: np.ndarray | None = None,
) -> tuple[VLMOutput, dict[str, int]]:
    """Query the VLM; returns its output and the options shown, mapped to class indices."""
    images = [ref["image"] for ref, _ in refs] + [image]
    if style == "poc":
        ranked = [classes[int(c)] for c in candidates]   # rank order, as the expert sees it
        prompt = build_poc_prompt(task, ranked, [float(probs[int(c)]) for c in candidates], bool(refs))
        return vlm.generate(images, prompt, max_new_tokens), {name: int(c) for name, c in zip(ranked, candidates,
                                                                                             strict=True)}
    if style == "anon":
        # Letters follow the alphabetical candidate order, which is also the order of the references.
        order = [classes.index(name) for name in candidate_options(candidates, classes)]
        options = {OPTION_LETTERS[i]: c for i, c in enumerate(order)}
        return vlm.generate(images, build_anon_prompt(task, len(order)), max_new_tokens), options

    names = list(classes) if candidates is None else candidate_options(candidates, classes)
    options = {name: classes.index(name) for name in names}
    ref_labels = [classes[ref["label"]] for ref, _ in refs]
    prompt = build_prompt(task, names, ref_labels or None, reasoning)
    return vlm.generate(images, prompt, max_new_tokens), options


def _least_confident(selected: np.ndarray, ids: list[str], probs_by_id: dict, budget: float) -> np.ndarray:
    """The `budget` share of the selected images with the lowest stage-0 top-1 probability."""
    confidence = np.array([probs_by_id[ids[int(i)]].max() for i in selected])
    keep = confidence <= np.quantile(confidence, budget)
    return selected[keep]


def _references(
    args: argparse.Namespace, references: tuple | None, query_by_id: dict | None,
    image_id: str, candidates: np.ndarray | None, classes: list[str],
) -> list[tuple[dict, float]]:
    """(training item, cosine similarity) of each reference image for one query; empty without retrieval."""
    if references is None:
        return []
    train_set, train_emb = references
    query = query_by_id[image_id]
    if args.retrieval == "knn":
        idx, sims = nearest_neighbors(query[None], train_emb["embeddings"], args.n_refs)
        picked = list(zip(idx[0].tolist(), sims[0].tolist(), strict=True))
    else:
        # class_aware: one reference per candidate, in the order the candidates are shown
        # (rank order in the poc prompt, alphabetical in the minimal one).
        if args.prompt_style == "poc":
            order = [int(c) for c in candidates]
        else:
            order = [classes.index(name) for name in candidate_options(candidates, classes)]
        picked = class_aware_neighbors(query, train_emb["embeddings"], train_emb["labels"], order)
    return [(train_set[index], similarity) for index, similarity in picked]


if __name__ == "__main__":
    main()
