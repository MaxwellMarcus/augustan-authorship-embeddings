# Tibullus Book III: exploratory authorship affinities

This experiment analyzes only the user's 20 numbered poems and the appended epitaph. It does not use external comparison poems, fit author labels, or estimate authorship probabilities. Read **report.md** for findings and qualifications.

## Files

- `poem_embeddings.npz`: 768-dimensional poem vectors for four representations, two context sizes and two layer sets. `labels` gives row order.
- `block_embeddings.npz`: independently embedded passages, their poem IDs, verse intervals and pooling weights; includes overlapping four-verse passages solely for equal-length sensitivity analysis.
- `pairwise_results.csv`: every one of the 210 unordered pairs, similarity scores and stability diagnostics.
- `*_cosine.csv`: actual centered and uncentered model cosine matrices. Consensus is an additional heuristic, not a replacement for these embeddings.
- `style_consensus.csv`: average of neural and structural percentile-rank affinities; values are relative scores, not probabilities.
- `cleaned_poems.txt`, `poems.json`: source texts with formatting artifacts removed, preserving the PDF's readings.
- `annotated_poems.json`, `structural_features.json`, `function_words.json`: inspectable grammatical annotations and counts.
- `design.json`, `run_manifest.json`, `extraction_audit.json`, `tokenization_audit.json`: analysis choices, versions, hashes and extraction/tokenization records.
- `comparison_heatmap.png`, `dendrogram.png`, `stability.png`: figures.
- Python scripts and `requirements.txt`: reproducibility materials. Large model weights are downloaded separately.

## Reproduce

Use Python 3.11 in a fresh virtual environment. CPU inference works; the original run used Apple MPS. Minor floating-point differences across devices are possible.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python setup_models.py --cache model_cache
# Cleaned source text is included. Re-extraction is optional:
# .venv/bin/python prepare.py '/path/to/Tibullus Book III.pdf'
.venv/bin/python embed.py --model model_cache/latinbert --stanza model_cache/stanza
.venv/bin/python analyze.py
```

`embed.py` reuses the included annotations. Remove `annotated_poems.json` to repeat automatic grammatical tagging. These tags are estimates, not a scholarly parsing of every line. `analyze.py` regenerates numerical results and figures; `report.md` is a human-readable interpretation of the recorded run.

Read the vectors:

```python
import numpy as np
z = np.load('poem_embeddings.npz')
print(z['labels'])
raw = z['c4_raw_last4']            # (21, 768)
style = z['c4_mask100_last4']      # (21, 768)
x = style - style.mean(axis=0)    # equal weight for each poem
x /= np.linalg.norm(x, axis=1, keepdims=True)
similarity = x @ x.T
```

The literal `mask100` label means every non-function-word unit is replaced by one BERT `[MASK]`, with productive `-que` retained separately. Function-word positions alone are pooled in the style views. `mask50` averages three deterministic partial-mask variants, always masking recognized names. `raw` and `function` share original-text model activations but use different pooling positions.

The primary embedding bank uses non-overlapping four-verse blocks (final two-verse remainder retained). Eight-verse blocks test context sensitivity. Sliding four-verse windows start every two verses, ensuring the final verses of six- or ten-verse poems can participate in equal-length draws. They are not counted as independent poems or used in the primary mean.

## Sources

- User-provided PDF, printed from the Latin Library on November 17, 2026. No replacement edition or external comparison text was fetched.
- [LatinBERT original repository](https://github.com/dbamman/latin-bert), MIT license.
- [Pinned Hugging Face packaging](https://huggingface.co/latincy/latin-bert/tree/9059203ef18c6f284ef4524e15e325cfab567472), same pretrained encoder weights.
- [Stanza](https://github.com/stanfordnlp/stanza), Perseus POS/morphology tagger; pretrained resources only.
- [Stamatatos (2017), Authorship Attribution Using Text Distortion](https://aclanthology.org/E17-1107/), motivation for masking topic vocabulary. This particular LatinBERT adaptation has not been externally validated.
