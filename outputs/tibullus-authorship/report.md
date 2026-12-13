# Tibullus Book III: an exploratory authorship experiment

November 17, 2026 · LatinBERT · 21 texts · 4,402 words · 210 poem pairs

**The experiment found tentative stylistic affinities, but it did not establish reliable author groups.** The most useful longer-poem lead is **III–IV–V**, with **II and VI** nearby. Among the very short poems, **XIII–XVIII** is a recurring affinity; **XVI and XVII** are possible, less stable neighbors. These are hypotheses for investigation, not findings that the poems were probably written by the same person.

Only the supplied PDF was analyzed. No external comparison poems were collected or embedded, and no conventional author labels were supplied to the model. The PDF's appended epitaph was included as a separate text; its printed attribution was removed from the input.

## What the comparisons suggest

| Texts | Reading of the evidence |
|---|---|
| **III, IV, V** | The clearest recurring neighborhood among the longer elegies. The same pairs recur in original, function-focused and masked embeddings, with similar broad grammatical profiles. Their strength diminishes substantially when each poem contributes only four verses. |
| **II and VI** | Often near that neighborhood; the experiment supports a broad affinity more than a clean boundary around a single author's work. I is less consistently attached. This does not exclude I from the same authorship. |
| **X and XII** | A secondary lead. They are mutual nearest neighbors in function-focused embeddings, but their resampling support is limited. Similar address/prayer conventions remain an alternative explanation. |
| **XIII and XVIII** | A recurring short-poem pairing across all three style embedding views, with some structural agreement. It survives equal-length draws better than several long-poem matches. There are only 10 and 6 verses, so a stable-looking relationship can rest on very few choices. |
| **XVI and XVII near XVIII** | Both recur as neighbors in the model views, but membership depends on representation and resampling. There is insufficient evidence to assert one author for XIII–XVIII as a whole. |
| **XIV and XV** | Strong in some embedding views, weak in the independent structural check. Their shared birthday/travel situation is a plausible source of similarity. They remain unresolved. |
| **VII** | Initially the strongest whole-poem match is IV–VII, but VII has 212 verses versus IV's 96. Its apparent strength drops sharply under equal-length comparison. Do not assign VII to the III–IV–V neighborhood on this evidence. |
| **XIX and XX** | Close in original and partially masked embeddings, much less distinctive after complete masking; XX is only four verses. Shared subject or diction cannot be separated from authorship. |
| **VIII, IX, XI, and the epitaph** | No sufficiently stable, distinctive author assignment emerged. Being isolated or moving between groups is not evidence of a different author. |

The model identifies relationships, not historical names. Without comparison poems there is no basis here for assigning a cluster to Tibullus or another named poet. The document's headings are editorial metadata, not experimental ground truth.

## The important failure mode: length

The initial whole-poem style score correlates strongly with the shorter text's word count in each pair: **Spearman ρ = 0.77**. The independent structural score is even more affected (**0.88**). Longer poems provide better-sampled grammatical distributions and more averaged embeddings, which can create apparent affinities unrelated to common authorship.

Matching every text to four-verse passages reduces that descriptive correlation to **0.19**. It also changes the rankings substantially. These are descriptive correlations among dependent pairs; no significance test is claimed.

![Length control](length_control.png)

For example, IV–VII are mutual top-three neighbors in **99.2%** of ordinary block-resampling runs, but only **18.2%** of equal four-verse draws. Keeping each poem's original length can therefore make a misleading association look highly stable.

The equal-length analysis has its own limitation: four verses carry little information. Its top average pairs include XVII–XX and XV–XX, and even XVII–epitaph. All involve extremely short texts. Those unexpected matches are included in the data rather than discarded, and they further argue against interpreting the rankings as calibrated authorship evidence. A four-line poem has only one available four-line passage; repeated draws do not create new evidence about it.

## Selected pairwise results

The score is a relative affinity from 0 to 1. **A value of 0.99 is not a 99% chance of common authorship.** The percentages below describe how often a pair is mutually among the three nearest neighbors in 500 resampling draws. They are not confidence levels for an authorship claim. Different available passage lengths and text counts affect these frequencies.

| Pair | Whole-poem relative affinity | Mutual top-three: ordinary resampling | Mutual top-three: equal four-verse draws |
|---|---:|---:|---:|
| III–IV | 0.989 | 80.2% | 22.6% |
| IV–V | 0.985 | 67.6% | 31.2% |
| III–V | 0.955 | 37.4% | 25.0% |
| IV–VII | 0.997 | 99.2% | 18.2% |
| X–XII | 0.849 | 41.6% | 20.2% |
| XIII–XVIII | 0.716 | 60.0% | 64.2% |
| XVI–XVIII | 0.617 | 50.6% | 35.2% |
| XVII–XVIII | 0.622 | 37.0% | 46.4% |
| XIX–XX | 0.560 | 3.2% | 21.4% |

The complete table contains all 210 pairs, actual model cosines, sensitivity scores, and conditional bootstrap intervals: [pairwise_results.csv](pairwise_results.csv). The bootstrap intervals describe this statistic under resampling the observed blocks, not uncertainty over historical authorship or unseen language.

## Did suppressing content actually help?

There is no external authorship validation in this run, as requested. As an internal diagnostic, I split each of the 13 poems with at least 20 verses into two parts and asked whether one part retrieved the other among 13 candidate counterparts. Alternating blocks spread a poem's subject matter across both parts; contiguous halves are a harder check on changes within a poem.

| Representation | Alternating blocks | Contiguous halves |
|---|---:|---:|
| Original text | 11/13 | 4/13 |
| Function positions in original text | 9/13 | 3/13 |
| Partial content masking | 8/13 | 1/13 |
| Complete content masking | 3/13 | 2/13 |

Chance top-one retrieval would be 1/13 for uniform guesses, but these small, dependent diagnostics are not a formal accuracy estimate. They cannot distinguish authorship from shared subject within a poem. **The sharp deterioration under full masking shows that it removes useful information as well as content.** In particular, the full-mask representation does not earn special authority merely because it contains fewer topic words.

The style matrices still correlate with original-text similarities. For complete masking, the correlation is **0.76**; for partial masking, **0.84**. This is not a measurement of how much “topic” remains, but it demonstrates that the representations are not independent views.

Changing the block context from four to eight verses has little effect on the combined ranking (**ρ = 0.988**); changing from the last four model layers to layers 5–8 likewise has little effect (**0.988**). Such stability does not repair the length problem. The consensus is partly held constant by its shared structural component.

## Interpretable stylistic evidence

III, IV and V have broadly similar automatic grammatical profiles: nouns account for roughly 29–30% of words and verbs for 20–22%. All use repeated negation and conjunctions such as *nec* and *et*. These are compatible stylistic habits, but they are also common resources of Latin elegy and are not unique author signatures.

X and XII both have relatively prominent verbs, auxiliaries, and address-related function words, including *tibi*. That helps explain their proximity while also illustrating why discourse situation can mimic an authorial habit. XIII and XVIII both use compact first-person constructions involving comparison, qualification, and perfect infinitives; their small size makes individual constructions disproportionately influential.

These observations are inspectable feature-level support, not a causal explanation of the neural vectors. Full token annotations, grammatical counts, and the function-word list are included. Automatic tags occasionally misclassify poetic Latin; no claim of fully validated grammatical parsing is made.

## What was run

1. **Text preparation.** Extracted 20 numbered poems plus the appended epitaph: 688 verses, 4,402 orthographic words. Removed page furniture, headings and printed line numbers; expanded PDF ligatures. Preserved uncertain source readings rather than silently emending them. Poem VII retains printed line 112b; poem X retains the PDF's transposed verse order. Original cleaned verse text is supplied separately.
2. **Normalization.** Lowercased model input, normalized v/u and j/i, and removed punctuation to reduce editorial effects. Verse boundaries determine passage windows and positional features. The encoder receives ordinary word sequences, not special metrical markers. No English translation was used.
3. **Model.** Used the 111,308,544-parameter LatinBERT encoder, in evaluation mode, from the pinned public packaging at revision `9059203ef18c6f284ef4524e15e325cfab567472`. No fine-tuning or authorship instruction prompt was used. Each passage contains words from exactly one poem. Model inputs were below 256 subtokens; nothing was truncated.
4. **Four views.** Original text with all word positions pooled; original text with only function-word positions pooled; three partially masked variants averaged; and completely masked content. In masked views, function-word positions alone are pooled. A fixed explicit list defines function words; productive *-que* is separated with reviewed exceptions for lexical endings such as *quinque*, *torque*, and *propinque*. Recognized names are always masked in partial masking; every non-function unit is masked in complete masking. The partial scheme masks approximately half of the remaining content positions. These are heuristics, not a guaranteed separation of content and style.
5. **Vectors.** Averaged subtokens within a word/unit, then selected word/unit vectors, using layers 9–12 or 5–8. Poem vectors are weighted averages of their non-overlapping passage vectors, with weight equal to the number of pooled units. Final short remainders are retained. Raw and function views share original-text activations but have different pooling. The saved vectors have 768 dimensions.
6. **Structural comparison.** Computed three equally weighted families: function-word counts; POS unigrams, within-verse POS bigrams, and morphology; verse-initial/final POS and function status plus words-per-verse distributions. Used Stanza's pretrained Latin Perseus POS/morphology tagger in four-verse contexts. Person and gender morphology were excluded to reduce dependence on speaker identity. These features do not include full syntactic parsing or quantitative metrical scansion; meter is handled by a subset sensitivity check.
7. **Similarities.** Saved both uncentered cosine and cosine after subtracting the equally weighted mean of the 21 poem vectors. Centering reduces common embedding directions but makes scores collection-dependent. For the descriptive consensus, converted each style cosine matrix to off-diagonal percentile ranks, averaged the three neural ranks, and gave that result equal weight with the structural similarity rank. This hand-chosen score is uncalibrated, and the study's observed structural length bias limits it.
8. **Sensitivity.** Used four- and eight-verse contexts, two layer sets, centered and uncentered comparisons, 500 ordinary block-bootstrap replicates, and 500 draws of one four-verse passage per poem. Equal-length candidates slide by two verses, so the end of a six- or ten-verse poem is not systematically omitted. Overlapping candidates are sampling choices, not independent observations. Added the equal-length mean ranking and length correlations after the initial result exposed the sample-size effect; these are diagnostic follow-ups, not an independent validation set.
9. **Clustering.** Inspected average-linkage solutions for 2–6 clusters and repeated centering/ranking/clustering without VII and the epitaph. No number of authors was assumed. The full-data solutions mix a broad longer-poem group with unstable short-poem groups. They do not justify reporting a discovered author count. The dendrogram is retained for transparency, not as an attribution result.

![Original versus style views](comparison_heatmap.png)

## Every poem's nearest neighbors

These are literal nearest neighbors under the indicated centered model embeddings, not assignments. The table deliberately shows disagreements between views. An asterisk means fewer than 12 verses; that cutoff is a conservative reporting rule, not a validated minimum sample size.

| Poem | Verses / words | Original-text nearest three | Function-word nearest three | Fully masked nearest three |
|---|---:|---|---|---|
| I | 28 / 171 | II, XII, III | II, XII, VI | VI, VII, II |
| II | 30 / 188 | III, IV, I | VI, IV, III | III, VI, IV |
| III | 38 / 238 | IV, V, VII | V, IV, VII | VII, IV, VIII |
| IV | 96 / 586 | V, III, VI | V, III, VII | VII, V, VIII |
| V | 34 / 199 | IV, III, VI | IV, III, VII | IV, VII, VI |
| VI | 64 / 397 | V, IV, III | IV, II, IX | V, VII, II |
| VII | 212 / 1403 | III, IV, VIII | IV, III, V | IV, VIII, V |
| VIII | 24 / 148 | XII, IV, X | VII, XII, IV | IV, VII, V |
| IX | 24 / 155 | VI, VIII, VII | VI, II, VIII | VIII, IV, III |
| X | 26 / 170 | XII, VIII, XI | XII, XI, VIII | XII, VII, VIII |
| XI | 20 / 140 | XII, X, XIX | X, VI, I | XIX, XVIII, XVI |
| XII | 20 / 132 | VIII, X, XI | X, VIII, I | IV, VII, VIII |
| XIII * | 10 / 61 | XII, XVIII, II | XVIII, XIV, XII | XVIII, XX, XIV |
| XIV * | 8 / 49 | XV, XVI, XVIII | XV, XIII, XX | XV, XVIII, XVI |
| XV * | 4 / 26 | XIV, XVI, XVIII | XIV, XIX, XIII | XIX, XIV, XVI |
| XVI * | 6 / 41 | XVIII, XIV, XVII | XVIII, XVII, XV | XVIII, XV, XIX |
| XVII * | 6 / 42 | XVIII, XVI, Epitaph | XVIII, XI, XVI | XVIII, XV, XX |
| XVIII * | 6 / 37 | XVI, XVII, XX | XVI, XVII, XIII | XVI, XVII, XIII |
| XIX | 24 / 165 | XX, XI, X | XX, X, XI | XI, XV, XVIII |
| XX * | 4 / 27 | XIX, XVIII, XV | XIX, XIV, XVIII | XIII, XVII, XIV |
| Epitaph * | 4 / 27 | IX, VIII, VII | VII, VIII, III | XVIII, XIV, XVI |

## Limits and reproducibility

**No individual common-authorship assignment is established by this run.** There are no known-author controls, no calibrated match threshold, and no estimate of false matches. Similarity could reflect genre, rhetorical situation, imitation, shared literary conventions, or editorial/textual transmission as well as authorship. LatinBERT was pretrained on sources including the Latin Library and Perseus, so prior exposure to these poems is possible; removing labels does not eliminate that issue.

The most defensible use of this attempt is to prioritize III–IV–V and XIII–XVIII for closer examination while keeping VII and the very short poems unresolved. I would not turn the dendrogram into named author groups or numerical authorship probabilities.

All comparisons use the PDF only. Model downloads include pretrained resources, not new comparison poems. See [README.md](README.md) for runnable commands, [design.json](design.json) for fixed initial choices, and [run_manifest.json](run_manifest.json) for software versions and model hashes. `poem_embeddings.npz` and `block_embeddings.npz` retain the actual computed vectors; `annotated_poems.json` and the audit files make input handling inspectable. The small *-que* exception corrections were made during a linguistic audit and the embeddings were recomputed; no author labels were used to tune them.

Sources for the methods: [LatinBERT original code and training description](https://github.com/dbamman/latin-bert), [pinned model packaging](https://huggingface.co/latincy/latin-bert/tree/9059203ef18c6f284ef4524e15e325cfab567472), [Stanza](https://github.com/stanfordnlp/stanza), and [Stamatatos's content-masking research](https://aclanthology.org/E17-1107/). The masking implementation here is a new exploratory adaptation, not an externally validated authorship model.
