# Reproduction and archive boundaries

## Tested lightweight path

Install `requirements.txt`, run `python scripts/verify_results.py`, then run
`python outputs/sulpicia-averaging-summary/build.py` from the repository root.
This uses archived embeddings, not a new neural-model inference pass. It checks
that the collection similarities agree with the original numerical results and
regenerates the graph gallery. Numerical data for each figure are in the
summary's `data/` directory. The original research PDF is retained as an artifact;
the plotting command regenerates HTML, PNG and SVG, not the PDF.

The cached frozen-model inputs/embeddings for the group-average, gender-swap,
synthetic-poem and anonymous-collection experiments are included. The model-free
I.4 / III.9 comparison can also be rerun with:

```bash
python outputs/tibullus-i4-iii9/compare.py
```

## Neural encoding and training

The training code is archived with its original experiment plans, split
membership, diagnostic histories, selection rules, and results. The original
platform was an Apple M3 Pro laptop; inference generally used MPS float16, with
float32 trainable adapters. CPU fallbacks exist in many scripts, but this release
does not claim a tested full training rerun on every platform.

For fresh training, install `requirements-ml.txt` and read the chosen experiment's
README and command-line options. Use a separate copy of the experiment directories
to preserve the recorded runs: some preparation/selection scripts deliberately
refuse to overwrite completed plans. Others write results into their own directory.

The base model is `latincy/latin-bert` at Hugging Face revision
`9059203ef18c6f284ef4524e15e325cfab567472`. Later experiments expect its files under
`work/model/`. Download the pinned model separately, retain its license, and verify
its asset hashes against the experiment manifests. The original setup scripts are
archived, but their default cache layout is for the earlier experiments and must
be aligned with the later `work/model/` layout. No remote model code is needed by
the later AutoModel / PreTrainedTokenizerFast encoder.

Full training also requires regenerating experiment-specific feature/content
caches. For example, the frozen-head experiment's cache stage supplies features
used by the classifier; the topic-transfer preparation stage supplies its content
cache. Trained heads, LoRA weights, optimizer states and training caches are not
part of this Git repository. The large legacy external-comparison intermediates
(`corpus.json`, `blocks.json`, `annotated_corpus.json`, `heldout_predictions.json`
and its embedding cache) are also omitted. Code, aggregate results and audit
records remain available; do not expect every legacy entry point to run solely
from this checkout.

## Provenance

`publication_manifest.json` lists copied files, excluded artifacts and sanitized
metadata paths. Experiment manifests describe the original runs; their original
hashes are not silently replaced with claims about a new training run. A small
number of machine-local metadata paths were sanitized for publication. Such a
metadata file can differ byte-for-byte from its original even when the scientific
results are unchanged. The publication manifest records the published snapshot's
hashes. Local graph rebuilds naturally update generated artifacts afterward.

All scores are exploratory. Reusing previously inspected authors and shared
reference poems limits confirmatory interpretation. AUC, classification accuracy,
raw cosine similarity, and historical authorship probability are different things.
