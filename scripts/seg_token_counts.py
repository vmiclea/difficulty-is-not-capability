r"""[D1] Exact per-call token counts for the ReasonSeg answers of the Gemini models (cost of each pipeline path).

seg_cell.py logs, per query, the summed tokens of three calls (image + rewrite prompt, image + box prompt, text-only
rewrite prompt). This script counts, with the Vertex AI count-tokens endpoint (no charge), the tokens of each text
prompt and of each answer string, so that each call's cost follows exactly:
    text-only rewrite:  prompt_text + answer_textnp
    image rewrite:      image + prompt_np + answer_np
    image box:          image + prompt_box + (logged output - answer_np - answer_textnp)
where image = (logged input - prompt_np - prompt_box - prompt_textnp) / 2 (the same image is sent twice). Thinking
tokens (only for budgets > 0) are not attributable per call and are split equally across the three calls.

Output: outputs/cells/seg/token_counts.json  {query id: {prompt_np, prompt_box, prompt_textnp, ans_np, ans_textnp}}

Usage:
    GOOGLE_CLOUD_PROJECT=... python scripts/seg_token_counts.py
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor

from datasets import load_dataset
from google import genai
from seg_cell import BOX_PROMPT, CELL, NP_PROMPT, TEXT_NP_PROMPT
from tqdm.auto import tqdm

MODEL = "gemini-2.5-flash"
OUT = CELL / "token_counts.json"


def main() -> None:
    client = genai.Client(vertexai=True, project=os.environ["GOOGLE_CLOUD_PROJECT"], location="global")
    text = {str(r["ann_id"]): r["text"] for r in load_dataset("Ricky06662/ReasonSeg_val", split="test")
            .select_columns(["ann_id", "text"])}
    answers = {}
    for f in CELL.glob("gemini*_answers.jsonl"):
        for r in map(json.loads, f.read_text().splitlines()):
            answers.setdefault(r["id"], set()).update({r["np"], r.get("textnp", "")})
    done = json.loads(OUT.read_text()) if OUT.is_file() else {}
    strings = {s for i in text for s in (NP_PROMPT.format(q=text[i]), BOX_PROMPT.format(q=text[i]),
                                         TEXT_NP_PROMPT.format(q=text[i]))}
    strings |= {s for v in answers.values() for s in v if s}
    cache = done.get("_strings", {})

    def count(s):
        return s, client.models.count_tokens(model=MODEL, contents=s).total_tokens

    with ThreadPoolExecutor(8) as pool:
        for s, n in tqdm(pool.map(count, [s for s in strings if s not in cache]), desc="count tokens"):
            cache[s] = n
    OUT.write_text(json.dumps({"_strings": cache, "model": MODEL}, indent=0))
    print(f"{len(cache)} strings counted -> {OUT}")


if __name__ == "__main__":
    main()
