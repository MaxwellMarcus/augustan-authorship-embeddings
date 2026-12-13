# Sulpicia: the scholarly attributions and what our data can test

17 November 2026 · Supplement to the Tibullus Book III experiments

**The standard attribution to Sulpicia is XIII–XVIII in your PDF: six poems totaling 40 verses. Our results provide limited evidence that these poems resemble one another, but cannot identify their historical author. They do not disprove Sulpicia’s authorship.** IX and XI are important proposed additions; attribution of the entire VIII–XVIII cycle is a broader scholarly position.

## Which poems?

| Position | Your PDF | Standard references | Status |
| --- | --- | --- | --- |
| Conventional core | XIII, XIV, XV, XVI, XVII, XVIII | Tibullus 3.13–18; also 4.7–12 in editions dividing the appendix into Books III and IV | The usual six-poem Sulpicia corpus, although not universally accepted |
| Expanded first-person corpus | IX and XI, plus XIII–XVIII | 3.9, 3.11, 3.13–18; alternatively 4.3, 4.5, 4.7–12 | A substantive scholarly argument for eight poems |
| Whole Sulpicia cycle | VIII–XVIII | 3.8–18; alternatively 4.2–12 | A broader attribution advocated by some scholars; others consider collaboration or multiple authors |

The six-poem identification and alternative numbering are explicit in [Laurel Fulkerson’s Oxford reference article](https://doi.org/10.1093/acrefore/9780199381135.013.6126) and the [Dickinson College commentary](https://dcc.dickinson.edu/sulpicia/intro/introduction-sulpicia). “Standard” describes the conventional attribution in these sources; this is not a numerical survey of scholarly votes.

The distinction matters: VIII–XII are poems **about, or in the voice of, Sulpicia**, traditionally assigned to an anonymous *amicus Sulpiciae* or *auctor de Sulpicia*. They are not automatically all attributed to her simply because they belong to the Sulpicia cycle. IX and XI use her first-person voice, whereas VIII, X and XII present her in the third person. [Parker’s 1994 article](https://www.academia.edu/708006/Sulpicia_the_Auctor_de_Sulpicia_and_the_Authorship_of_3_9_and_3_11_of_the_Corpus_Tibullianum) argues for assigning IX and XI to her as well. [Jacqueline Fabre-Serris’s 2020 chapter](https://academic.oup.com/book/40538/chapter/347865170) supports this position through a close study of IX’s intertexts and its relation to XIII and XVIII.

Hallett’s case for all eleven poems is discussed in [Emily Hauser’s research article](https://www.academia.edu/28751786/_Optima_tu_proprii_nominis_auctor_The_semantics_of_female_authorship_in_ancient_Rome_from_Sulpicia_to_Proba_). An alternative to a simple one-author/two-author division is [Ian Fielding’s collaborative-authorship model](https://academic.oup.com/book/40538/chapter/347865270). These are different hypotheses, not interchangeable descriptions of an agreed corpus.

This is the elegiac Sulpicia associated with Messalla’s circle, not the later poet of the same name associated with Martial. Much of the biographical reconstruction depends on the poems and contested identifications. In XVI.4 the speaker explicitly names herself *Servi filia Sulpicia*—“Sulpicia, daughter of Servius.” That is textual evidence, but the historical relationship between a poetic speaker and an author remains part of the debate. [Fulkerson](https://doi.org/10.1093/acrefore/9780199381135.013.6126) supplies the biographical context and distinguishes the two Sulpicias.

| PDF poem | Verses | Opening words |
| --- | --- | --- |
| XIII | 10 | Tandem uenit amor |
| XIV | 8 | Inuisus natalis adest |
| XV | 4 | Scis iter ex animo |
| XVI | 6 | Gratum est, securus |
| XVII | 6 | Estne tibi, Cerinthe |
| XVIII | 6 | Ne tibi sim, mea lux |

The mappings and verse counts were checked against our saved extraction of your PDF. IX begins *Parce meo iuueni* (24 verses), and XI begins *Qui mihi te, Cerinthe* (20 verses).

## What the existing data says about the core six

There is a real descriptive pattern in the saved embeddings. In the original function-word embedding view, **all six poems have another member of XIII–XVIII as their nearest neighbor among all 21 supplied texts**:

| Poem | Nearest poem in the original function-word embedding view |
| --- | --- |
| XIII | XVIII |
| XIV | XV |
| XV | XIV |
| XVI | XVIII |
| XVII | XVIII |
| XVIII | XVI |

The partially masked embedding view also keeps all six nearest neighbors within the group; the raw-text view does so for five of six. These are correlated views of the same model, not independent replications. They support describing the six as a stylistically related group, without proving that one author wrote them.

The evidence is weaker in the earlier combined ensemble: only three of the six nearest neighbors stay within the group. Its hierarchical clustering also does not cleanly recover all six: at a three-cluster cut, five join a cluster with XX while XVII sits elsewhere. Thus “all six nearest neighbors are internal” is a result of specified embedding views, not a result shared by every analysis.

**Length is a major confound.** All six are short, and the first experiment showed a strong relationship between poem length and its ensemble scores. I therefore re-examined the previously computed comparison that samples one four-verse excerpt per poem, repeated 500 times. No new author labels or model parameters were fitted for this supplement.

| Existing four-verse ensemble comparison | Mean relative affinity |
| --- | --- |
| Within XIII–XVIII: 15 distinct pairs | 0.597 |
| Between XIII–XVIII and the other 13 numbered elegies: 78 pairs | 0.461 |
| Poem XX to XIII–XVIII: six comparisons | 0.695 |

Some within-group resemblance remains after equalizing excerpt length. But **XX is, on average, even closer to the six than they are to one another** in this measure. This is an important counterexample to treating the result as a uniquely Sulpician signature. XX is not part of the conventional six- or eight-poem attributions. The comparison excludes the hexameter VII and the appended epitaph from its “other numbered elegies” category; both remained present when the original scores were calculated.

These are relative rank-based ensemble scores, not probabilities, cosine similarities, or statistical significance levels. The group was selected from a scholarly hypothesis after the initial analysis; pair scores share poems and are not independent observations. The ensemble itself underperformed the leading methods in external validation. Its values are descriptive leads, not a formal attribution test.

![Four-verse affinities](sulpicia_affinities.png)

## What about IX, XI, and the wider cycle?

Among the five poems VIII–XII, **XI has the strongest average affinity to the core six** in both the original function-word embeddings and the equal-length ensemble. The latter gives:

| Candidate | Mean four-verse affinity to XIII–XVIII |
| --- | --- |
| XI | 0.583 |
| XII | 0.519 |
| X | 0.483 |
| IX | 0.440 |
| VIII | 0.336 |

XI is therefore the more promising addition **for these particular computational features**. Its connection with XVII is also visible in the original function-word nearest-neighbor list. IX does not show the corresponding link: it looks more like the longer surrounding elegies and, in the external experiment, closely resembles Tibullus.

This does not establish that XI is Sulpicia’s or that IX is not. IX’s hunting subject and XI’s birthday setting differ from much of the short core. Short epigrams and longer elegies by one author can differ, and intertextuality can pull a poem toward another poet’s style. The literary case for IX concerns detailed verbal, rhetorical and intertextual choices; a pooled vector need not capture those particular features. The computed ranking does not confirm the proposed eight-poem set as a whole.

Nor do the results establish a single author for all eleven poems VIII–XVIII. The cycle is not recovered as a uniformly cohesive author cluster. That leaves the broader hypothesis unconfirmed, rather than refuted; the models were not validated to adjudicate collaboration, changes of voice, or an absent author across these very short works.

## Why the earlier Ovid / Propertius labels do not argue against Sulpicia

The external classifier’s candidates were **Tibullus, Ovid, Propertius, Horace, and Virgil**. There was no Sulpicia class and no “none of these” output. It had to choose a reference author even if a poem was written by someone entirely different.

For example, the function-word classifier selects Ovid for XIII and XVI and Propertius for XIV, XV, XVII and XVIII in the main elegiac comparison. Those labels mean resemblance among the offered references; they neither identify the author nor show that the six have different authors. The models were not designed or trained to infer an author’s sex, and the data provides no basis for doing so.

Literary resemblance is especially unsurprising here. [Alison Keith’s 2025 study of Sulpicia and Propertius](https://doi.org/10.1093/9780198972631.003.0006) analyzes Sulpicia’s engagement with Propertian themes, characters, vocabulary, syntax and meter. A Propertius-like signal could reflect this shared poetic language or engagement. That is a plausible interpretation, not a finding that our embeddings have identified a specific allusion.

Our external **same-author verification** is the decisive limitation. For function-word embeddings among the three elegiac reference authors, the four-verse test has AUC **0.541**, only slightly above the chance value 0.5. At 16 verses AUC rises to **0.646**, but none of the six core poems is that long. High accuracy at choosing a known reference author elsewhere in the experiment does not repair this weak pairwise verification at the relevant length.

We also lack an independent, substantial, undisputed Sulpicia corpus outside these candidate poems. Training on XIII–XVIII under the label “Sulpicia” and then recovering that label would assume the historical identification we were trying to test. A leave-one-poem-out experiment could assess internal consistency conditional on that attribution, but would still not establish the author’s name. Pretraining exposure to these poems and their literary contexts is another unresolved limitation of LatinBERT.

## Assessment

The data is **compatible with the conventional attribution of XIII–XVIII to Sulpicia and offers limited positive evidence of their internal stylistic affinity**. It does not independently prove a single author, the author’s name, or the author’s sex. XI is a more promising extension than IX in the features we measured, but neither extension is settled. The eleven-poem hypothesis is not confirmed by the present computational analysis.

The scholarly identification should therefore remain explicit rather than being displaced by the classifier’s forced male-author labels. The most useful next test would compare the six-, eight-, and eleven-poem hypotheses using independently checked grammatical and metrical features, with controls matched for both length and poetic form. A classifier that can reject all offered authors would also be preferable to forced labels.

## Files and reproducibility

This supplement reuses saved results; it does not change the previous reports or retrain LatinBERT. [assessment_data.json](assessment_data.json) contains exact aggregates, all-view nearest-neighbor counts, verification context and input hashes. [group_affinities.csv](group_affinities.csv) contains each outside poem’s mean affinity to the six. [analyze_sulpicia.py](analyze_sulpicia.py) reproduces these calculations and the figure from the sibling `tibullus-authorship` and `tibullus-external-comparison` result folders. Only the matrix values rounded to eight decimal places in the original CSV exports were used; reported values are rounded to three decimal places.

The sources were read directly where available; several Oxford chapters expose only their abstracts or extracts. The discussion above distinguishes the positions documented in those abstracts from findings of our own experiment. No claim is made to have checked inaccessible full chapter arguments.
