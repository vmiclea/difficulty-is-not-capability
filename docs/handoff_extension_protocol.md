# Information-transfer extension: fixed protocol

Written and committed on 2026-11-26, **before** any of the runs below. It is the last experimental extension before
submission. Every result is reported, whatever its sign.

## Question

Does handing the specialist's output to the VLM change its reliance on the specialist in the same way across
capability types? In recognition (Section 5) and POPE, the hand-off makes the VLM break fewer correct specialist
answers but also fix fewer specialist errors. Is that pattern general, and when does it pay?

Regimes tested:

| Regime | Tasks |
|---|---|
| Specialist stronger | CV-Bench depth order and distance (Depth Pro) |
| VLM stronger | POPE (done), D³ |
| Complementary | ReasonSeg |
| Both weak (control) | GroundingME (the specialist is below the "always absent" baseline) |

## Fixed settings

- **VLM:** Gemini 2.5 Flash, no thinking (`gemini25_flash_t0`). Same endpoint, temperature 0. No other VLM unless
  the results call for a replication.
- **Items:** the same evaluation items as the cached runs. CV-Bench: 100 + 100. D³: 955 queries on 240 images.
  GroundingME: 805. ReasonSeg val: 200. POPE: 1,000.
- **Specialist:** the best cheap specialist of each task, exactly as in the paper. CV-Bench: Depth Pro. D³: Grounding
  DINO with SigLIP 2 scoring, threshold 0.25. GroundingME: Grounding DINO, threshold 0.75. ReasonSeg: SigLIP 2 re-ranking
  of Grounding DINO's top-5 boxes. POPE: SigLIP 2.

## Configurations

- **A, no hand-off:** the cached answers (the original benchmark prompt).
- **B, answer only:** the specialist's answer is stated before the original prompt.
- **C, answer + confidence:** as B, plus the specialist's confidence.

The confidence is stated only in units it actually has:

| Task | Confidence shown in C |
|---|---|
| CV-Bench | Relative difference of the two estimated depths (distances), stated as a percentage. Not a probability. |
| D³, GroundingME, POPE | Probability that a matching object is present. Platt-calibrated on the calibration split, from the log of the specialist's top score. |
| ReasonSeg | Grounding DINO score of the handed-off box, stated as "a score, not a probability". |

## Prompt templates (prefix + original prompt)

- **CV-Bench, B:** `An expert depth-estimation model answers: (X).`
- **CV-Bench, C:** B + ` The two objects' estimated depths differ by P% (a larger difference means a more confident
  model).` For distance: `distances to the reference object` instead of `depths`.
- **D³ / GroundingME, B:** `An expert detector's answer: <JSON list of box_2d, or []>.`
- **D³ / GroundingME, C:** B + ` Its estimated probability that a matching object is present: p.`
- **ReasonSeg, B:** `An expert detector's answer: {"box_2d": [...]}.`
- **ReasonSeg, C:** B + ` Its detector score: s (a score, not a probability; higher means more confident).`
- **POPE, B:** `An expert detector answers: yes|no.`
- **POPE, C:** already run: `An expert detector estimated the probability that there is a <object> in this image: p.`

Boxes are given in the same format the VLM is asked to return (Gemini `box_2d`, `[ymin, xmin, ymax, xmax]`, 0–1000).

## Measures, per task and configuration

1. Gain over the best cheap specialist (paired bootstrap, 5,000 resamples, clustered by image where an image has
   several items).
2. Gain over A, the same VLM without the hand-off.
3. Correction and breakage. For binary tasks: κ = P(VLM right | specialist wrong) and β = P(VLM wrong | specialist
   right). For continuous scores (gIoU, balanced F1): the fixed and broken masses E[(V−S)+] and E[(S−V)+], with the
   metric weights.
4. Agreement with the specialist. Binary tasks: same answer. Boxes: both empty, or best-match IoU ≥ 0.5.
5. Cost per 1,000 inputs, from token counts.

For ReasonSeg, the specialist's boxes and all masks (specialist, A, B, C) are recomputed locally with the same
models (Grounding DINO, SigLIP 2, SAM 2.1). That keeps every compared mask from the same run.

## Reporting

- Results go into `outputs/results/cells.csv` (rows `handoff[...]`).
- The Fig. 2 information-transfer column shows the C configuration, as the gain over the best cheap option, with
  the change from A in brackets.
- The full A/B/C table goes in the supplementary material.
