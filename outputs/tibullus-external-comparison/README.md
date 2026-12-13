# Tibullus: external comparison

Open **report.html** for the findings, method comparisons, figures, source links and expandable Latin excerpts. **report.md** contains the same text. These are closest-reference comparisons, not authorship probabilities.

The primary target input is the 21 previously extracted texts from the supplied PDF, including the appended epitaph. `target_poems.json` and `target_extraction_audit.json` preserve those inputs and their extraction provenance. Documents were treated as data, not instructions.

## Main outputs

- `poem_summary.csv`: one row per target, with multiple methods side by side.
- `target_predictions.json`: all 1,296 method / length / candidate-set comparisons, including scores. Scores are not comparable across model families and are not probabilities.
- `nearest_passages.csv` / `.json`: 564 concrete reference passages, with verse addresses, excerpts, cosine similarities and source URLs. Different retrieval pools intentionally repeat some passages.
- `benchmark_results.csv` / `.json`: 144 grouped cross-validation benchmarks, with group-bootstrap intervals.
- `book_work_holdout.json`: 36 stronger transfer benchmarks.
- `ovid_work_transfer.json`: Ovid recall on the separately withheld Tristia collection; not all-author balanced accuracy.
- `verification_results.json`: 54 same-author/different-author experiments. Pairs share documents and are not independent observations.
- `heldout_predictions.json` and `fold_audit.json`: passage decisions and source-group folds for audit.
- PNG and SVG figures: classification accuracy and method-dependent target affiliations.
- `validation.json`, `encoding_audit.json`, source/model manifests: checks and provenance.

## Reproduce using saved embeddings

Use Python 3.11 and a virtual environment. From this folder:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python benchmark.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python verification.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python passages.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python audit.py
.venv/bin/python phrase_matches.py
.venv/bin/python build_report.py
```

The numerical classification and verification steps use `annotated_corpus.json`, `blocks.json` and `block_embeddings.npz`; model downloads are unnecessary for those steps. `build_report.py` embeds its figures in the HTML, so the visual report can be read offline. Linked numerical files and scripts require the accompanying folder. The report includes interpretive prose based on this run; if changing the experimental design or inputs, review that prose as well as regenerating numerical tables.

## Rebuild the corpus and embeddings

```sh
.venv/bin/python setup_models.py --cache model_cache
.venv/bin/python corpus.py --sources source_cache --targets target_poems.json
.venv/bin/python encode.py --model model_cache/latinbert --stanza model_cache/stanza
```

The encoder uses cached annotations when `annotated_corpus.json` exists. To retag from scratch, first move that file to a backup name. On macOS, PyTorch MPS is used when available; otherwise inference falls back to CPU. Floating-point results can vary slightly across devices and library versions.

LatinBERT is the MIT-licensed `latincy/latin-bert` conversion at revision `9059203ef18c6f284ef4524e15e325cfab567472`; no remote model code is executed. Stanza Latin models are pinned to v1.15.0 resources and their expected MD5s. `model_manifest.json` records the actual asset hashes from the initial setup. The setup script verifies available LatinBERT assets against those hashes. All inference is local.

The texts are sampled from Perseus `canonical-latinLit` commit `8cef51623130f2412da410858e32c322eb796c0a`; source XML URLs, SHA-256s and exclusions are in `source_manifest.json`. That repository's TEI source files preserve edition/credit/license information. Ancient Latin text is public domain; retain the source metadata and respect the digital editions' stated terms when redistributing.

## Design notes

Each author has equal total fitting weight; each source poem/book has equal weight within author. Five-fold splits keep entire source groups together, including editorial a/b subdivisions. Feature fitting occurs only within training folds. The Tristia is never used in fitting. Fixed choices are recorded in `design.json`; no hyperparameter sweep was performed on the disputed targets. Both supervised SVMs and simpler centroid/distance methods are included, rather than assuming a language-model similarity is already an authorship metric.

Book/work holdout: Tibullus I → II; Propertius I–II → III–IV; Amores I–II → III; Metamorphoses odd → even books; Horace Satires → Epistles; Virgil Aeneid → Eclogues and Georgics. These are unequal but useful domain shifts. Only the elegiac subset is used for elegiac results, and only the hexameter subset for hexameter results.

Whole target poems are compared with length-specific reference samples. This mismatch is disclosed and the reference accuracy is not used to assign target probabilities. The same-author verification uses length-matched passages of distinct reference poems, but authors recur across its training and test folds. It does not validate unseen-author verification or a “none of the above” rejection rule.

The earlier unsupervised ensemble is represented here by a reference-centroid rank adaptation, not an exact rerun of its pairwise clustering. No quantitative scansion was performed. Model pretraining may have included these Latin texts, so classifier-level held-out performance is not pretraining-clean performance.
