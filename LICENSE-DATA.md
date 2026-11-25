# Licence of the released data

The **code** in this repository is under the MIT licence (`LICENSE`).

The **derived data** in `outputs/` — model answers, specialist probabilities, token counts, cost traces and result
tables produced in this study — are released under the
[Creative Commons Attribution 4.0 International licence (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

**Not included, and not covered by these licences:** the benchmark images and annotations. They remain under the
terms set by their providers (CUB-200-2011, Stanford Cars, FGVC Aircraft, Oxford-IIIT Pets, FineGrainOCR, CV-Bench,
NYU Depth v2, ReasonSeg, D³, GroundingME, POPE). The released files refer to benchmark items by identifier and
class label only; they contain no benchmark images, queries or annotations. Text fields are model outputs (answers,
rewritten noun phrases) and the study's own prompts, including the fresh geometry questions written for NYU Depth v2
images. Obtain the benchmarks from their official sources before re-running any model.

Outputs of closed models (Gemini) were produced through Vertex AI and are shared for research reproducibility.
