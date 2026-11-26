# Answer parsing

How every VLM answer is turned into a prediction. Rules as implemented after the parser audit of 26 Nov 2026
(`scripts/audit_parsers.py` re-checks them against the cached answers; regression tests in `tests/test_parsers.py`;
cached answers re-scored with `scripts/rescore_answers.py`). An answer the rules cannot read is **invalid** and is
scored as wrong.

## 1. Recognition (class names, anonymised letters, POC ranks)

`src/vfmvlm/vlm.py`: `parse_choice` -> `final_answer` -> `match_label`; called by `scripts/run_vlm.py`,
`scripts/handoff_sweep.py`, `scripts/smoke_vlm.py`.

- **Final answer** (`final_answer`): keep the text after the last `</think>`; then take, in order, the last
  `\boxed{...}` (`\text{}` removed); the last `Answer: X` / `Answer - X` / `the|final|correct|my answer is (:) X`
  in the last paragraph; the last non-empty line. A one-line answer is its own final answer.
- **Matching** (`match_label`, on the final answer only, never on the reasoning): lower-case, non-alphanumerics to
  spaces; an exact option wins; else the longest option contained as whole words. Aliases (`ALIASES`) map known
  misspellings to the dataset's name (only "Arctic Tern" -> CUB's "Artic Tern").
- **Single-letter options** (name-anonymised prompt, A-C): the whole final answer is a letter (`B`, `(B)`,
  `Option B.`); else the last `option X`; else the only standalone capital option letter; else invalid.
- **Invalid**: the final answer starts "none of the"; it names several options (none nested in another, e.g.
  "Both 727-200 and 747-100"); the last line of a multi-line answer looks cut off (more than 12 words, no closing
  punctuation); a Qwen thinking trace without `</think>` (`thinking_unfinished`).
- **POC prompt** (`ranked=True`, candidates listed as `1. name (0.83)`): a bare `1`..`k` (`Option 2`) picks the
  candidate at that rank.
- `handoff_sweep` verify variants: the first candidate whose yes/no answer contains the word "yes" (else top-1).
  Its "rank" variant lists numbered candidates and is parsed with `ranked=True`.

## 2. Yes / no (POPE, D3 presence)

`scripts/pope_cell.py` (`vlm_answers`), `scripts/d3_decouple.py` (`presence`), `scripts/pope_handoff.py` (`parse`).

- Text after the last `</think>`, lower-cased; **1** if the word "yes" occurs anywhere, else **0** if the word "no"
  occurs, else **-1** (invalid). "yes" wins if both occur (no cached answer has both).
- `pope_handoff.parse` also maps "did not find", "do not see", "cannot see", "there is/are no" to 0.
- A Qwen thinking trace without `</think>` (token cap) is -1.

## 3. Multiple choice

**CV-Bench depth / distance, fresh depth, depth hand-off**: `scripts/depth_cell.py` `parse_option` (also used by
`scripts/handoff_tasks.py`). The last `\boxed{A|B}`; else the last `answer (is) (:) (X)`; else a last line that is
only a letter (`B`, `(B)`, `B.`); else the last `(A)` / `(B)` anywhere; else -1. An answer cut at the token cap or
naming an object without a letter is -1.

**Planner**: `scripts/planner.py` `parse_letter`. The last `\boxed{X}`; else the last `answer (is) (:) X`; else the
last bold `**X**`; else the last line that is only a letter; else the last standalone capital option letter as a
token (never a letter inside a word; the article "A" at the start of a sentence is skipped); else no choice. The full
answer text is stored. `--reask-unreliable` re-asks only stored answers that are not a bare letter (parsed by the
first version, which took the first A-G character of the upper-cased text; their stored text was cut at 200
characters); `--reparse` re-parses the stored answers without calls.

## 4. Grounding boxes (D3, GroundingME, ReasonSeg)

- `scripts/d3_cell.py` `parse_boxes` (D3 and GroundingME VLM boxes, via `_vlm_answers`): every `[n, n, n, n]` of
  non-negative numbers in the text after the last `</think>`, divided by 1000 and read in the model's `box_order`
  from `configs/models.yaml` (Gemini `[ymin, xmin, ymax, xmax]` = default `yxyx`; Qwen3-VL `[x1, y1, x2, y2]` =
  `xyxy`; checked against ground truth), scaled to the original image size. No box -> `[]` ("nothing matches",
  correct for an absent object). A quad with a negative number is skipped.
- Qwen thinking trace without `</think>`: `boxes = None` (invalid); `d3_cell.score(None, gt) = 0` for present and
  absent queries alike.
- `scripts/seg_cell.py` `parse_box` (ReasonSeg): the first such quad only, same order rule; none -> no mask.
- `scripts/handoff_tasks.py` `boxes_clamped` (D3 / GroundingME / ReasonSeg hand-off, Gemini): every quad including
  negative numbers, each coordinate clamped to [0, 1000], read as `yxyx`; ReasonSeg keeps the first box.

## 5. Thinking models

- Qwen3-VL-Thinking: the answer is the text after the last `</think>`. If the output has no `</think>` (it hit the
  token cap inside its trace) the answer is invalid in every family (`vfmvlm.vlm.thinking_unfinished`: models.yaml
  `thinking: true` and `family: qwen`).
- Gemini (thinking budgets t1k/t4k/t16k, Pro): the API returns only the final text (the thoughts are counted in
  `reasoning_tokens`); the final answer is extracted as in section 1.
- Gemma 4 thinking: no cached runs; its trace markers are not handled by `thinking_unfinished`.
