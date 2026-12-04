# Difficulty Is Not Capability — code and data

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24841700.svg)](https://doi.org/10.5281/zenodo.24841700)

Code, cached per-item outputs and frozen result tables for the article

> **Difficulty Is Not Capability: A Systematic Study of Specialist–VLM Fusion under Accuracy–Cost Constraints**
> Vlad-Cristian Miclea, Anca Chetan, Paul Pop, Patric Fulop, Sergiu Nedevschi
> (submitted to *Information Fusion*).

Release v1.0.1, the version cited in the article, is archived on Zenodo:
[10.5281/zenodo.24841700](https://doi.org/10.5281/zenodo.24841700). The concept DOI
[10.5281/zenodo.24792179](https://doi.org/10.5281/zenodo.24792179) always resolves to the latest release.

The study compares decision-level fusion policies between cheap visual specialists (frozen encoders with probes,
OCR, depth, detection and segmentation pipelines) and vision–language models (Qwen3-VL-8B, Gemma 4 12B,
Gemini 2.5 Flash, Gemini 2.5 Pro, Gemini 3.1 Pro) along four axes — selection, information transfer, decomposition
and reasoning budget — on six capability types. Every model answer used in the article is cached here, so all
tables can be regenerated without calling a model.

## Contents

| Path | What it holds |
|---|---|
| `outputs/results/` | Frozen result tables behind every number in the article and its supplementary material (CSV/JSON) |
| `outputs/stage0/` | Specialist outputs: class probabilities, labels and image ids on the test and validation splits (`.npz`) for the linear probes, the two-encoder joint-feature probes, the OCR probe and the five classifier heads |
| `outputs/vlm/` | Every cached VLM answer for recognition (JSONL, one line per image) with token counts, plus run metadata |
| `outputs/cells/` | Cached answers and specialist outputs for the other tasks (ReasonSeg, D³, GroundingME, POPE, CV-Bench, fresh NYUv2 questions, hand-off study, planner, score fusion), token counts |
| `scripts/` | Scripts that query the models, freeze the results and draw the figures |
| `src/vfmvlm/` | Shared package (data loading, models, prompts, cached artefacts) |
| `configs/` | Dataset and model configuration (Hugging Face ids, Vertex AI model names) |
| `tests/` | Regression tests for the group-aware cross-fitting folds and for every answer parser |
| `docs/` | The protocol of the information-transfer extension, fixed before its runs, and the answer-parsing rules of every task (`answer_parsing.md`) |

Benchmark images and annotations are **not** included (see `LICENSE-DATA.md`).

## Reproducing the results

Two kinds of reproducibility are distinguished:

- **Result reproducibility** — regenerating every published number from the released cached outputs. This is
  fully supported and tested: a clean environment installed from this repository regenerates the result tables
  identically (Level 1 below; Level 2 additionally needs the public benchmarks).
- **Experimental reproducibility** — re-running inference with the original models. Possible for the open models
  (Level 3), but not guaranteed for the commercial ones (Gemini), whose endpoints and versions change over time.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
./reproduce.sh                  # level 1: no data, GPU or API needed
./reproduce.sh --with-datasets  # level 2: also needs the public benchmarks
git diff --stat outputs/results # should be empty
```

**Level 1** re-derives, from the cached outputs alone, the recognition deferral results, the hand-off contrasts
(including the correction/breakage terms κ and β), the learned routers and their fold-seed sensitivity, the gain
decomposition, score-level fusion and the supplementary tables. We checked that a clean copy of this repository
regenerates these files identically.

**Level 2** additionally regenerates the results of the other tasks (`freeze_cells.py`), the planner baselines, the
price-sensitivity analysis and the figures. It needs the public benchmarks: POPE, ReasonSeg, CV-Bench and
GroundingME are fetched from the Hugging Face Hub on first use; the D³ annotations must be downloaded from the
official D³ release into `$VFMVLM_D3_ROOT` (default `./dataset/d3`); the recognition datasets are configured in
`configs/datasets.yaml` (`$VFMVLM_DATA_ROOT`, default `./dataset`).

**Level 3** (re-running the models) uses `run_vlm.py`, `handoff_sweep.py` and the task scripts (`seg_cell.py`,
`d3_cell.py`, `gme_cell.py`, `pope_cell.py`, `pope_handoff.py`, `handoff_tasks.py`, `depth_cell.py`, `fresh_depth.py`, `planner.py`, `score_fusion.py
--score`). Open models need a GPU (one NVIDIA L4 was used); Gemini models need a Google Cloud project with Vertex AI
(`GOOGLE_CLOUD_PROJECT`). Closed-model versions change over time, so re-running them will not reproduce the cached
answers exactly; the model identifiers and query dates are given in the article.

### What has been verified

In a fresh virtual environment installed only from this repository (`pip install -e .`):

- **Level 1**, offline: all 20 result files it writes to `outputs/results/` are regenerated identically (re-checked on
  the public v1.0.1 release). It also writes the LaTeX tables of the article to `paper/` (ignored by git).
- **Level 2**, with the public benchmarks downloaded into an empty cache (plus the D³ annotations and the
  recognition datasets supplied through the environment variables above): the results of all other tasks
  (`cells.csv`, 877 rows), the planner baselines and the price-sensitivity analysis are regenerated identically, and
  `make_figures.py` reproduces the article's accuracy–cost frontier and correction/breakage figures pixel for pixel.

Some article figures are designed versions of script output (the four-axes overview, the results map, the deferral
curves and the confidence/headroom figure): `make_figures.py` regenerates their data versions from the same results.
The case-gallery figures (`make_casebook.py`) additionally need the benchmark images and recompute a few
segmentation masks with Grounding DINO and SAM 2.1.

## Statistical protocol (summary)

Paired comparisons on identical items; 95% paired bootstrap intervals (5,000 resamples) clustered by image where an
image has several items; out-of-fold operating points (two-fold cross-fitting, 20 random splits, halves drawn by
image or stratified by label) with a nested bootstrap (1,000 image resamples × 5 inner splits) as a sensitivity
check; image-level sign-flip permutation tests; Holm correction within the richer-evidence family. Seeds are fixed in
the scripts; Supplementary Table S4 lists every setting.

## Licences

Code: MIT (`LICENSE`). Derived data in `outputs/`: CC BY 4.0 (`LICENSE-DATA.md`). Benchmark data: the providers'
licences.

## Changes

- **v1.0.1** (December 2026): in `freeze_classification.py`, the nested bootstrap now keeps the routing threshold of
  each budget fixed on the full evaluation subset (the policy's definition), so a resample can never route an image
  the VLM did not answer (previously possible for VLMs run only on the 10 % or 40 % least-confident images, whose
  missing answers then counted as errors); the cost of a cross-fitted budget is now that of the images actually
  routed on the held-out halves, not a projection over the whole subset. Only the nested intervals and the cost and
  call-count columns of the selected-budget rows of `classification_deferral.csv` change; no point estimate, no plain
  interval and no significance marker in the article changes.
- **v1.0.0** (December 2026): release accompanying the submission.

## Citation

Please cite the article (citation to be added on publication) and, for the code and data, the Zenodo archive:

> V.-C. Miclea, A. Chetan, P. Pop, P. Fulop, S. Nedevschi. *Difficulty Is Not Capability: A Systematic Study of
> Specialist–VLM Fusion under Accuracy–Cost Constraints (code and data)*, v1.0.1, Zenodo, 2026.
> https://doi.org/10.5281/zenodo.24841700

Machine-readable metadata: `CITATION.cff`.
