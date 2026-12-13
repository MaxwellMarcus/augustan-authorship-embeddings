# Augustan Authorship Embeddings

An exploratory NLP study of disputed authorship in Roman elegy, centered on the poems traditionally attributed to Sulpicia in **Tibullus Book III**. The project uses LatinBERT to ask whether linguistic representations capture author-specific traits, rather than simply shared subject matter, genre, or passage length.

The experiments cover frozen embeddings, parameter-efficient contrastive fine-tuning with LoRA, and small neural heads trained on frozen embeddings. Evaluation separates new poems by familiar authors from authors excluded from supervised training. The later analyses compare averages of elegiac couplets and test sensitivity to collection size, weighting, grammatical gender, and topic.

**The main finding is a limitation:** known-author classification works much better than transfer to unfamiliar authors. The embedding comparisons reveal differences between collections, but do not establish who wrote the disputed poems.

## Start here

- **[Eight-graph PDF summary](reports/averaging-tests.pdf)** — collection similarities and the averaging controls.
- **[Graph gallery](outputs/sulpicia-averaging-summary/figures/)** — PNG and SVG figures.
- **[Topic-controlled fine-tuning](outputs/latinbert-topic-transfer/README.md)** — three excluded-author folds and three seeds per recipe.
- **[Frozen author classifier](outputs/latinbert-author-classifier/README.md)** — known-author recognition versus unfamiliar-author detection.
- **[Corpus inventory](outputs/augustan-poetry-corpus/README.md)** — coverage, source editions, and exclusions.

![Collection-average comparisons](outputs/sulpicia-averaging-summary/figures/02-target-comparisons.png)

## Methods

- **Representation:** frozen `latincy/latin-bert`; each elegiac couplet is encoded separately. Subtoken weights give each word equal total weight; special tokens and padding are excluded. Couplet vectors and collection means are L2-normalized, then compared using cosine similarity.
- **Adaptation:** LoRA contrastive training, with same-author positives drawn from different poems. Experiments varied adapter capacity, dropout, stopping rules, and content masking. Base weights used floating-point precision; these runs did **not** use integer quantization.
- **Topic controls:** compare a random sampler with one favoring different-topic, same-author positives and similar-topic, different-author comparisons.
- **Frozen heads:** train metric-learning and four-class author-classification heads without modifying LatinBERT. Test entropy as an unfamiliar-author detection score.
- **Evaluation:** poem-level splits, authors excluded from supervised training, same-meter comparisons, word-count matching, repeated seeds, and passage-length checks. Earlier baselines include function-word and grammatical features, character n-grams, and Delta methods.
- **Averaging controls:** compare Sulpicia (III.13–18), the Garland (III.8–12), the eligible Tibullus/Propertius/Ovid elegiac corpora, Catalepton, and the elegiac Corpus Priapeorum. Examine short-poem subsets, gender-edited variants, synthetic Latin, equal-poem weighting, and leave-one-poem-out sensitivity.

## Selected results

| Experiment | Result | What it measures |
|---|---:|---|
| Excluded-author verification, frozen baseline | AUC **0.530** | Same-author ranking on the primary single-couplet sample |
| Excluded-author verification, control LoRA | AUC **0.529** | Mean over three authors and three seeds |
| Excluded-author verification, topic-controlled LoRA | AUC **0.543** | Small exploratory improvement; scores remain near chance |
| Frozen-head author classifier | **81.4%** balanced accuracy | New couplets by authors represented in training |
| Classifier entropy novelty detection | AUC **0.562** | Known versus excluded-author elegies; a different task from verification |

Chance AUC is 0.5; chance accuracy in the four-class task is 25%. These metrics are not interchangeable. The apparent topic-control advantage did not persist in the six-line comparison. Fine-tuning did not consistently outperform the frozen model on unfamiliar authors.

The Sulpicia collection's average is less similar to the established elegists' averages than those reference averages are to one another. This is a descriptive observation, not a significance test or authorship probability. Averaging does not remove topic, small collections have more variable averages, and a collection may contain multiple authors. The synthetic control uses approximate elegiac metre and differs from ancient poetry in language quality as well as topic.

## Reproduce the averaging graphs

Python 3.11 is the original environment. The repository includes the cached embeddings needed for these graphs; no model download or GPU is needed for this path.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify_results.py
python outputs/sulpicia-averaging-summary/build.py
```

Open `outputs/sulpicia-averaging-summary/report.html` locally. GitHub displays the PNG figures and PDF directly; it does not render the HTML reports as websites. The build regenerates the eight figures, their numerical data, the HTML report, and a ZIP archive from saved inputs.

## Repository layout

- `outputs/augustan-poetry-corpus/`: corpus preparation, eligible training data, split definitions, inventory, and source provenance.
- `outputs/latinbert-*/`: training/evaluation code, experiment plans, per-seed results, and reports.
- `outputs/tibullus-authorship/` and `outputs/tibullus-external-comparison/`: initial within-collection analysis and classical stylometric benchmarks.
- `outputs/sulpicia-*/`, `outputs/anonymous-elegy-comparison/`, and `outputs/tibullus-i4-iii9/`: frozen-embedding comparisons and controls.
- `reports/`: the averaging-test PDF.

This is a research archive, not a polished attribution package. See [reproduction notes](REPRODUCIBILITY.md) before rerunning training. Model weights, optimizer states, environments, downloaded modern papers, and large legacy intermediates are excluded. Historical experiment reports may refer to those original local assets. No newly computed authorship result is implied by this publication.

## Scope and provenance

Repeated exploration means these results are not a final untouched confirmatory test. Excluding an author from supervised adaptation does not establish that their texts were absent from LatinBERT pretraining. Genre, topic, textual transmission, uneven corpus coverage, and limited independent poems remain important confounds.

The analyses and code were developed with AI-assisted coding and research support. The synthetic Latin control is explicitly AI-generated. Source editions, preprocessing decisions, model hashes, and experiment settings are recorded alongside the results. See [third-party notices](THIRD_PARTY_NOTICES.md); this repository does not apply a blanket license to its mixed-source data.
