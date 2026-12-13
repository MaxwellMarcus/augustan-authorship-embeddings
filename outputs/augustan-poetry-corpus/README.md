# Augustan poetry corpus · version 1

Built 17 November 2026. **68,047 verse records, 572 poem/book/fragment documents, 20,967 conservatively filtered two-line training candidates.** Thirteen named poets are represented, plus anonymous/disputed works and the original Book III targets. This is a substantial first collection, **not yet all extant Augustan poetry**. Some records remain provisional source lines rather than verified metrical verses. No fine-tuning or authorship evaluation has been run on this release.

[Dataset inventory](inventory.json) · [Coverage and remaining authors](coverage_ledger.json) · [Evaluation design and split sizes](evaluation_plan.json) · [Source provenance](source_manifest.json) · [Quality audit](quality_audit.json)

## The contemporary test I recommend

The strongest scored test is to **hide a securely attributed contemporary author from fine-tuning**. Three prepared folds separately hide all Tibullus, all Propertius, or all Ovid. For the primary elegiac test, compare only elegiac units: can different poems by the hidden author cluster together, and remain distinguishable from poems by authors the model has learned? The held-out author is known to us, so this question has an answer we can score. Being famous does not invalidate that controlled test. “Unseen” means absent from supervised fine-tuning; LatinBERT may already have encountered these texts during pretraining.

Each fold retains four other named training authors overall, but **only two substantial elegists**. That is a real limitation: a large number of line pairs does not create a large number of independent author styles. The folds test transfer; they cannot establish universal authorship accuracy. Three folds are separate runs of one proposed encoder, not an ensemble of different attribution methods.

**Grattius** is the strongest niche contemporary control found so far. His incomplete *Cynegetica* supplies 541 lines, and its Augustan dating is supported by Ovid’s testimony. I have permanently reserved all of it: 270 adjacent pairs, 258 without the current quality flags. However, it is a hunting poem in hexameters. Compare it against hexameter poetry, including didactic passages; otherwise meter or hunting vocabulary could masquerade as a new author’s style. Because only one work survives, even a successful result cannot fully separate author from work/topic. [Oxford’s scholarly collection on Grattius](https://academic.oup.com/book/12660).

**Gallus** is closer to the desired love-elegy control, but the preserved evidence is tiny: the nine principal papyrus lines and one separately quoted pentameter. The papyrus is split into its separate surviving groups, not treated as a continuous ten-line poem. Damaged verses retain flags. This is an exploratory probe, not an adequate accuracy benchmark. Four lines transmitted in Virgil and attributed to Gallus by Servius are recorded as contested testimony, not duplicated as secure Gallus training examples. [Durham’s guide to the evidence](https://livingpoets.awh.durham.ac.uk/w/index.php/Gallus%3A_A_Guide_to_Selected_Sources).

**Anonymous elegy is useful as a challenge, not as ground truth.** The 38-line *Copa* is included, along with the *Catalepton*, the *Elegies on Maecenas*, and other Appendix poems. The *Copa*’s authorship and date are disputed. The *Elegies on Maecenas* are particularly unsuitable as a securely Augustan control: the revised Oxford Classical Dictionary account places them after Seneca. They remain chronologically uncertain exploratory material, and no “Unknown” label is used as though all anonymous poems share an author. [Copa scholarship](https://www.cambridge.org/core/journals/classical-quarterly/article/abs/copa/C25BF1241800F16897040E16B1DDF4C5); [updated account of the Elegies on Maecenas](https://academic.oup.com/edited-volume/61673/chapter-abstract/548753430).

The original Book III poems, including those associated with Sulpicia and Lygdamus, stay completely outside training and tuning. They are the eventual investigation, not a validation answer key. A later imperial poet is no longer the planned primary control.

## What has been collected

| Attributed author / category | Verse records | Eligible training pairs |
|---|---:|---:|
| Albinovanus Pedo | 22 | 0 |
| Cornelius Severus | 27 | 0 |
| Gallus | 10 | 0 |
| Germanicus | 725 | 0 |
| Grattius | 541 | 0 |
| Horace | 7,819 | 2,022 |
| Maecenas | 5 | 0 |
| Manilius | 4,297 | 0 |
| Ovid | 32,102 | 10,129 |
| Propertius | 4,011 | 1,966 |
| Sextilius Ena | 1 | 0 |
| Tibullus | 1,245 | 615 |
| Unknown | 4,327 | 0 |
| Virgil | 12,915 | 6,235 |

For the five major poets this expands the earlier sampled passages to full source texts: Tibullus I–II; all four books of Propertius; Virgil’s three major works; Horace’s six collections; and ten Ovidian works. “Full source text” does not mean a critical edition has no lacunae or omitted verses. The original edition and every retained line label are preserved. Propertius has 105 source sections, some belonging to the same poem; shared grouping prevents a/b subdivisions leaking across splits.

Ovid’s *Amores* 3.5 and *Heroides* 15–21 are quarantined as disputed cases rather than given Ovid training labels. This is a conservative dataset decision, not a claim that the scholarly case is identical for each poem. The Appendix is similarly never labeled Virgil.

Manilius and Germanicus are archived separately because their works cross or raise questions at the Augustan/Tiberian boundary, and their plain-text lineation still needs checking. Grattius’s numeric anchors were checked through line 541 and one explicit wrapped line repaired. Small witness quotations by Maecenas, Cornelius Severus, Albinovanus Pedo, and Sextilius Ena are retained as fragments, not training classes. Their collection is partial. Pedo’s Germanicus expedition fragment also carries a Tiberian-date caution.

The coverage ledger lists missing fragmentary poets, including Varius, Valgius, Marsus, Macer, Rabirius, Montanus, and Augustus. Chronological boundary authors and lost/contested works need individual decisions. The MQDQ author index was used as a coverage reference; its poetry was not bulk downloaded.

## Source checks and exclusions

The initial TEI extraction revealed malformed verse records in *Fasti*, *Tristia*, and *Ex Ponto*. Examples include *Fasti* 5.625 combining verse material, 5.662 including calendar headings, and *Tristia* 1.3.101 joining two verses. **All three works are withheld from training pending independent lineation correction.** *Tristia* remains reserved for a later work-transfer check, but is not yet ready to score. Earlier project comparisons involving those source passages should be revisited before being treated as evidence.

The training filter additionally excludes marked lacunae, editorial deletions/additions, partial or suspiciously short/long lines, embedded numbers, duplicated line labels, repeated pair inputs, and complete verses shared across poem groups or with the target collection. These checks reduce contamination; they do not prove that every retained line is free from transcription error, allusion, or editorial influence.

Pairs contain two adjacent source verses, with consecutive numeric labels and a consistent odd/even starting phase. Gaps and rearrangements are recorded rather than silently bridged. Elegiac pairs thus normally retain hexameter–pentameter order. Horace’s lyrics and mixed meters are collected but excluded from the initial elegiac/hexameter training pool. No pair crosses a source poem or book. Tiny fragments and anonymous collections are never silently stitched together.

The normalized input lowercases, normalizes u/v and i/j, removes editorial punctuation, preserves the line break, and neutralizes literal author-name signatures. Original text is also retained. Metadata, titles, author labels, references, and source filenames are separate fields and must never be passed to LatinBERT.

## Prepared training and evaluation structure

Use one LatinBERT encoder with a contrastive authorship objective. Positive examples should come from **different poems by the same author**; negative examples should use different authors with the same meter and similar token lengths. Sample authors evenly: otherwise Ovid dominates the training pool. Keep whole poem groups or epic books together. For a single-book poem, distant passages can supply a secondary within-work comparison, but not independent cross-work evidence.

The three `fold_without_*.jsonl` files assign every eligible pair to train, validation, known-author test, or unseen-author test. Held-out authors have zero training or validation examples. Evaluate the main question using different poems, and summarize uncertainty by poem/author rather than pretending every couplet is an independent observation. Add work/book-holdout diagnostics before relying on results from poems within familiar collections.

The evaluation should measure both whether unknown-author poems group together and whether the model separates them from known-author poems. It must allow rejection of all candidate authors. No rejection threshold has been selected, and anonymous or Book III outcomes must not be used to select one. With just three substantial elegists, fully independent same-meter calibration of unknown-author rejection is limited; report ranking/separation evidence before claiming a calibrated probability.

## Files and reproduction

- `documents.jsonl`: original text, verse records, source labels, authorship/date status, poem groups.
- `line_pairs.jsonl`: all candidate pairs, normalized model inputs, quality flags, and eligibility.
- `training_pool.jsonl`: **20,967** eligible pairs; use an evaluation fold before training.
- `fold_without_tibullus.jsonl`, `fold_without_propertius.jsonl`, `fold_without_ovid.jsonl`: group-preserving assignments.
- `sources/`, `source_manifest.json`: saved source texts, exact repository revisions, hashes, attribution and licensing notes.
- `quality_audit.json`, `coverage_ledger.json`: source anomalies and remaining coverage work.
- `build_corpus.py`, `prepare_evaluation.py`, `validate_corpus.py`: reproducible build, split preparation, and validation.

Rebuild with Python 3.11+ and lxml: `python build_corpus.py`, then `python prepare_evaluation.py`, then `python validate_corpus.py`. Source snapshots are bundled, so rebuilding needs no network. Report prose is an editorial description of version 1 and should be updated if the corpus changes.

Perseus-derived material retains its repository’s CC BY-SA 4.0 notice and original edition/transcription credits. CLTK’s Latin Library snapshot carries Public Domain Mark 1.0. Other fragments retain their source-specific provenance; no single permissive license is asserted for every bundled source or the user-provided target text. The package is a local research dataset, not a newly published public corpus.
