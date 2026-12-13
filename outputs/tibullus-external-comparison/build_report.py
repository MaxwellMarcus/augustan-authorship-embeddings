"""Build the research report, tables and standalone scientific figures from saved results."""
from pathlib import Path
from collections import Counter,defaultdict
import base64,csv,html,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import markdown

OUT=Path(__file__).resolve().parent
def read(name):return json.loads((OUT/name).read_text())
LABELS={
 'bert_raw_centroid':'Raw LatinBERT · centroid',
 'bert_function_centroid':'Function-word LatinBERT · centroid',
 'bert_mask50_centroid':'Partially masked LatinBERT · centroid',
 'bert_mask100_centroid':'Fully masked LatinBERT · centroid',
 'bert_function_svm':'Function-word LatinBERT · SVM',
 'burrows_delta_100':'Burrows’s Delta · 100 words',
 'cosine_delta_100':'Cosine Delta · 100 words',
 'function_svm':'Function-word frequencies · SVM',
 'char_3_5_svm':'Character 3–5 grams · SVM',
 'masked_char_3_5_svm':'Masked character 3–5 grams · SVM',
 'grammar_svm':'Grammatical features · SVM',
 'old_rank_consensus':'Earlier ensemble · centroid adaptation'}
def pct(n):return f'{100*n:.1f}%'
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])

def main():
    bench=read('benchmark_results.json');hold=read('book_work_holdout.json');transfer=read('ovid_work_transfer.json')
    pred=read('target_predictions.json');ver=read('verification_results.json');docs=read('corpus.json')
    targets=[d for d in docs if d['split']=='target'];passages=read('nearest_passages.json')
    def metric(data,m,s='elegiac_three',l=16):
        return next(r for r in data if r['method']==m and r['scenario']==s and r['length']==l)
    selected=['bert_function_svm','char_3_5_svm','bert_function_centroid','bert_mask100_centroid','cosine_delta_100']
    colors=['#1c6576','#b96534','#51978a','#9c5372','#747b93']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,3,figsize=(13,4.5),sharey=True)
    for ax,s,title,chance in zip(axs,['all_five','elegiac_three','hexameter_three'],['All five authors','Elegy: Tibullus / Ovid / Propertius','Hexameter: Ovid / Horace / Virgil'],[.2,1/3,1/3]):
        for m,c in zip(selected,colors):
            rr=[metric(bench,m,s,l) for l in [4,8,16,32]]
            ax.plot([4,8,16,32],[r['balanced_group_accuracy'] for r in rr],'-o',color=c,lw=2,label=LABELS[m])
            ax.fill_between([4,8,16,32],[r['ci_low'] for r in rr],[r['ci_high'] for r in rr],color=c,alpha=.07)
        ax.axhline(chance,color='#999999',ls=':',lw=1);ax.set_title(title,fontsize=10.5,pad=12)
        ax.set_xticks([4,8,16,32]);ax.set_ylim(.15,1.02);ax.set_xlabel('Verses per reference passage');ax.grid(axis='y',alpha=.15)
    axs[0].set_ylabel('Balanced accuracy, held-out source poems')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,bbox_to_anchor=(.5,-.01),frameon=False,fontsize=9)
    fig.subplots_adjust(bottom=.27,top=.88,wspace=.12)
    for ext in ['png','svg']:fig.savefig(OUT/f'benchmark_by_length.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    methods=['bert_raw_centroid','bert_function_centroid','bert_function_svm','char_3_5_svm','cosine_delta_100','masked_char_3_5_svm']
    shortlabels=['Raw BERT\ncentroid','Function BERT\ncentroid','Function BERT\nSVM','Character\nSVM','Cosine\nDelta','Masked character\nSVM']
    authors=['Tibullus','Propertius','Ovid','Horace','Virgil'];ac=['#c4e2d6','#d7d1ee','#f2d8b4','#b8dce8','#ebc0c4']
    matrix=[];targetrows=[]
    for d in targets:
        n=d['source_total_verses'];l=max(x for x in [4,8,16] if x<=n)
        scenario='elegiac_three' if d['meter']=='elegiac' else 'hexameter_three'
        qq=[next(r for r in pred if r['poem']==d['id'] and r['method']==m and r['reference_length']==l and r['scenario']==scenario) for m in methods]
        matrix.append([authors.index(q['closest']) for q in qq])
        row={'poem':d['reference'],'verses':n,'reference_length':l,'scenario':scenario}
        row.update({m:q['closest'] for m,q in zip(methods,qq)});targetrows.append(row)
    with (OUT/'poem_summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(targetrows[0]));w.writeheader();w.writerows(targetrows)
    matrix=np.array(matrix);fig,ax=plt.subplots(figsize=(10,9))
    ax.imshow(matrix,cmap=ListedColormap(ac),vmin=-.5,vmax=4.5,aspect='auto')
    for (y,x),v in np.ndenumerate(matrix):ax.text(x,y,['T','P','O','H','V'][v],ha='center',va='center',fontsize=10,color='#263342')
    ax.set_xticks(range(len(methods)),shortlabels,fontsize=9);ax.xaxis.tick_top()
    ax.set_yticks(range(len(targets)),[f"{d['reference']}  ({d['source_total_verses']} lines)" for d in targets])
    ax.set_xticks(np.arange(-.5,len(methods),1),minor=True);ax.set_yticks(np.arange(-.5,len(targets),1),minor=True)
    ax.grid(which='minor',color='white',linewidth=2);ax.tick_params(which='both',length=0)
    ax.legend(handles=[Patch(color=c,label=a) for a,c in zip(authors,ac)],loc='lower center',bbox_to_anchor=(.5,-.085),ncol=5,frameon=False)
    ax.set_title('Closest reference author depends on the method',loc='left',fontsize=15,pad=48)
    fig.text(.5,.01,'Verse-form-controlled comparisons. Reference length: 16, or 8/4 for shorter poems.\nThese are forced choices among references, not authorship assignments.',ha='center',fontsize=9,color='#596573')
    fig.subplots_adjust(bottom=.12,top=.88,left=.18)
    for ext in ['png','svg']:fig.savefig(OUT/f'poem_comparisons.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    rows=[]
    for m in LABELS:
        b=metric(bench,m);h=metric(hold,m);t=metric(transfer,m)
        rows.append([LABELS[m],pct(b['balanced_group_accuracy']),f"{pct(b['ci_low'])}–{pct(b['ci_high'])}",pct(h['balanced_group_accuracy']),pct(t['balanced_group_accuracy'])])
    benchmark_table=table(['Method','Poem-held-out accuracy','95% group-bootstrap interval','Book-held-out accuracy','Tristia: Ovid recall'],rows)
    corpusrows=[]
    for a in authors:
        ds=[d for d in docs if d['author']==a and d['split']=='main']
        corpusrows.append([a,', '.join(dict.fromkeys(d['work'] for d in ds)),len({d['cv_group'] for d in ds}),sum(len(s['lines']) for d in ds for s in d['segments'])])
    corpus_table=table(['Author','Main reference works','Independent source groups','Sampled verses'],corpusrows)
    poem_table=table(['Poem','Verses','Reference verses','BERT classifier','BERT centroid','Character classifier','Cosine Delta'],
        [[r['poem'],r['verses'],r['reference_length'],r['bert_function_svm'],r['bert_function_centroid'],r['char_3_5_svm'],r['cosine_delta_100']] for r in targetrows])
    verification_table=table(['Representation / distance','4-line AUC','16-line AUC','16-line balanced accuracy','16-line false-positive rate'],
        [[LABELS[m].replace(' · SVM',' · cosine similarity'),f"{metric(ver,m,l=4)['auc']:.3f}",f"{metric(ver,m)['auc']:.3f}",
          pct(metric(ver,m)['balanced_accuracy']),pct(metric(ver,m)['false_positive_rate'])]
         for m in ['bert_raw_centroid','bert_function_centroid','bert_mask50_centroid','bert_mask100_centroid','cosine_delta_100','char_3_5_svm','grammar_svm']])
    md=f'''# Tibullus Book III: external comparisons and method validation

Research run · 17 November 2026 · 21 supplied texts · five reference authors · 144 classification benchmarks

**The clearest external resemblance is to Tibullus for VIII and IX, with XII also predominantly Tibullan. The other poems do not yield a dependable author assignment.** II–VI often resemble Propertius in the supervised embedding model, but several switch to Tibullus in other methods. VII divides between Horace and Virgil. The tiny poems give unstable or insufficiently validated signals.

This is a completed computational comparison, not a resolution of the historical authorship dispute. All author names below mean “closest among these reference authors.” The actual author can be absent from the reference set; two poems selecting the same reference author need not share an author.

## What was compared

{corpus_table}

The main corpus contains **237 independent source groups**. A group is an entire elegy, satire, epistle, or eclogue; for the long epic and didactic works it is a book. Editorial subdivisions such as 9a/9b remain in one group. Ovid’s **51 Tristia poems** were reserved separately, contributing 3,551 sampled verses, to test recognition across collections; none entered classifier fitting or cross-validation. Reference texts come from a [pinned Perseus release](https://github.com/PerseusDL/canonical-latinLit/tree/8cef51623130f2412da410858e32c322eb796c0a); exact files, hashes, exclusions, and verse addresses are in [the source manifest](source_manifest.json).

Tibullus references include only Books I–II. The disputed Amores 3.5 is excluded as a ground-truth example, as is the prefatory epigram. Horace is represented by his hexameter Satires and Epistles, not the Odes; Virgil by Eclogues, Georgics, and Aeneid. The target set is the PDF’s I–XX plus its appended epitaph labeled Domitius Marsus; the epitaph is a separate comparison item, not a newly disputed poem. The PDF’s verse order and readings are retained, including VII’s extra printed line and X’s transposition.

Each source section contributes at most 96 verses. Longer sections contribute three disjoint 32-verse spans from the beginning, middle, and end. This provides broad coverage without letting long epics dominate the comparison. It is a sample of the named works, not an exhaustive textual search.

There are three separate comparisons: all five authors; **elegy only** (Tibullus, Ovid’s Amores, Propertius); and **hexameter only** (Ovid’s Metamorphoses, Horace, Virgil). VII is the sole hexameter target. Controlling verse form reduces a major confound, although love elegy, satire, pastoral, and epic still differ in register and subject matter.

## Results for each supplied poem

![Closest-reference comparisons](poem_comparisons.png)

{poem_table}

Both BERT columns use function-word embeddings. The classifier learns a linear boundary between reference authors; the centroid method compares with an average author vector. The main table uses 16-verse reference passages, falling back to 8 or 4 for short poems. Queries always contain the **whole target poem**. Thus the reference benchmark’s accuracy is contextual evidence, not a calibrated probability for any target, especially for six-line or long poems. Every applicable 4/8/16/32-verse comparison and all five-author scores are saved in [target_predictions.json](target_predictions.json).

**VIII and IX:** all six displayed methods select Tibullus. The supervised function-word model also stays with Tibullus at every available reference length, both in the elegiac comparison and among all five authors. These are the strongest reference affiliations in the set; resemblance and possible imitation still do not establish identity.

**XII:** five of the six displayed methods select Tibullus; Cosine Delta selects Ovid. The supervised embedding model is stable across lengths. This supports a predominantly Tibullan resemblance, less uniformly than VIII and IX.

**I–VI:** there is no clean external attribution for the sequence. At 16 verses the supervised embedding model chooses Tibullus for I and Propertius for II–VI. Character n-grams choose Propertius for I–II and Tibullus for III–VI. II–V retain the Propertius prediction across the supervised model’s available lengths; VI switches to Tibullus in the 32-verse elegiac comparison. The disagreement is evidence against treating one model’s preferred author as a verdict. In particular, the earlier III–IV–V similarity cluster cannot now be relabeled “written by Propertius.”

**VII:** the hexameter comparison selects Horace using the embedding methods, but Virgil using raw character n-grams and Cosine Delta. The all-five supervised result changes from Virgil at 4/8 reference verses to Horace at 16/32. This points to a register or method dependence worth studying, not an attribution to either poet.

**X and XI:** both look Tibullan to the raw embeddings, character model, and short-reference supervised model. At 16 reference verses the supervised model chooses Propertius. Their resemblance to VIII–IX is therefore less secure than the initial shorter-reference results suggested.

**XIII–XVIII and XX:** these have only 4–10 verses. XIII and XVI have Ovidian affinities in several views; XIV, XV, XVII, and XVIII frequently select Propertius. XVI even switches from Ovid to Horace when the supervised comparison admits all five authors. The direct same-author validation below is close to chance on four-line elegiac samples. These labels should not be used to split or identify the authors of the short-poem group.

**XIX:** Propertius in the supervised embeddings, Tibullus in character n-grams and Cosine Delta, Ovid in the function-word centroid. **The appended epitaph:** mixed four-line results; its Tibullus prediction in two classifiers illustrates why a forced nearest-author label is not an authorship finding.

## Do these techniques recognize known authors?

All methods use the same reference passages and five source-group folds. No part of a held-out poem, nor another editorial subdivision of it, appears in its training set. Vocabulary selection, scaling, and centering are fitted only to training data. Authors receive equal total fitting weight, with equal weights for source groups within each author. The reported score averages passage accuracy within each source group, then groups within each author, then authors. It therefore cannot be inflated simply by the many Propertius poems or by a long epic book.

![Accuracy by reference passage length](benchmark_by_length.png)

At 16 verses, the all-five supervised embedding classifier scores **92.6%**, versus **88.7%** when restricted to the more closely comparable elegists. The hexameter classifier reaches **100.0%** on this sampled, poem/book-held-out cross-validation task, but falls to **92.2%** on the stronger work/book split. These are conditional results for the selected corpus, not estimates of success on unknown ancient authors.

The main comparison below concerns **16-verse elegiac passages**, where the chance baseline for three balanced authors is 33.3%.

{benchmark_table}

The intervals resample source groups within author (1,000 bootstrap draws). They describe uncertainty in this fixed corpus and split, not variation across editions, random fold choices, pretraining corpora, or unknown authors. At 4/8/16/32 verses the all-five benchmarks contain 237/236/233/179 groups: poems shorter than a reference length drop out. Length curves therefore reflect both more text and some change in corpus membership.

The **book-held-out** elegiac test trains on Tibullus I, Propertius I–II, and Amores I–II, then tests on Tibullus II, Propertius III–IV, and Amores III. Character n-grams slightly outperform the embedding classifier here, **80.6% vs 79.0%**. Propertius is especially difficult: the embedding classifier recognizes 57.1% of his held-out book passages by the group-weighted metric, despite 92.9% in ordinary poem-held-out cross-validation. That limits how confidently a disputed poem’s Propertius match should be interpreted.

The broader work/book split also trains Horace on Satires and tests Epistles, trains Virgil on Aeneid and tests Eclogues/Georgics, and divides Metamorphoses into odd training and even test books. These are deliberately stronger shifts, not identical challenges for each author. Detailed author-specific results are in [book_work_holdout.json](book_work_holdout.json).

**Tristia is an independent collection check.** Its table column is Ovid recall only, not balanced multiclass accuracy: all those test poems are Ovid. The embedding classifier recognizes 98.4% by the group-weighted metric, versus 69.3% for character n-grams. This is useful evidence of transfer beyond Amores, but it does not prove that a disputed Ovid-like poem is Ovid’s.

## The harder question: do two passages share an author?

Author classification and authorship verification are different tasks. A model can learn a useful boundary among three reference authors while the untrained distance between any two passages remains a weak guide to shared authorship.

I tested this directly with one length-matched passage from each source group. Each fold holds out entire source poems; the similarity threshold is chosen only on training-poem pairs and then tested on held-out-poem pairs. Same-author and different-author examples receive balanced weight, as do author-pair combinations. The following results concern elegy only. AUC = 0.5 is chance; larger is better.

{verification_table}

The function-word embedding’s **16-line AUC is only 0.646**, and its threshold produces a **45.8% false-positive rate** on different-author pairs. At four lines its AUC is **0.541**. These results do **not** justify converting the initial similarity matrix into confident same-author groups. In particular, the earlier short-poem cluster XIII–XVIII remains a hypothesis rather than a validated authorship result.

For verification, character and grammar rows use cosine distance in their fitted feature spaces, not SVM class decisions. Five fold metrics are averaged. Pairs share poems and are statistically dependent; no inflated pair-count confidence intervals are reported. This checks verification among the known reference authors, not generalization to a wholly unseen author. All 54 verification results and thresholds are in [verification_results.json](verification_results.json).

## How this compares with established authorship techniques

| Technique | What I implemented and what it tells us |
| --- | --- |
| Frequent-word stylometry / Burrows’s Delta | Standardize the 100 most frequent training word forms, then compare with balanced author centroids using mean absolute difference; also test cosine on standardized frequencies. This is a recognizable classical baseline in the [stylo methodological tradition](https://journal.r-project.org/articles/RJ-2016-007/index.html). It is transparent and relatively inexpensive, but frequency estimates from 4–32 verses are sparse. Its weaker scores here do not show that Delta is generally inferior on long texts. |
| Character n-grams | TF–IDF counts of character sequences of lengths 3–5, a linear SVM, and no pretrained language model. These encode endings and local patterns as well as vocabulary. [Sapkota et al.](https://aclanthology.org/N15-1010/) study distinctions among n-gram categories; our baseline pools all 3–5 grams and is not a reproduction of their typed-feature experiments. It is competitive here and stronger on the elegiac book split. |
| Function words and grammatical style | A fixed function-word lexicon, plus a separate model of POS counts, within-line POS bigrams, morphology, first/last POS, and line-length bins. These remove much lexical content, but automatic Latin tags can be wrong and extreme brevity makes their frequencies noisy. No dependency parsing or quantitative scansion is claimed. |
| Text distortion to suppress topic | [Stamatatos’s distortion approach](https://aclanthology.org/E17-1107/) motivates retaining structural material while obscuring lexical content. I tested both masked character strings and partially/fully masked neural input. These are adaptations, not an exact reproduction. Full neural masking performs badly here: it removes useful context along with content. |
| Contextual language-model embeddings | Frozen [LatinBERT](https://github.com/dbamman/latin-bert), with pooling restricted to function words, can represent their grammatical surroundings. A linear classifier then learns which embedding directions separate reference authors. This performs well in the benchmark, but function-word vectors still contain topic and contextual information. It is not a pure author-style representation. |
| Meter and poetic technique | [Nagy’s hexameter study](https://arxiv.org/html/1911.12478) analyzes quantities, feet, caesurae, word breaks and elision, reporting strong binary results at 10–80 lines in its own setup. These are directly relevant to Latin verse. I reviewed this technique but did not implement or claim to reproduce validated scansion; binary published scores are not comparable to this three-/five-author benchmark. |

Two research lessons matter particularly here. [Altakrori, Cheung and Fung](https://arxiv.org/abs/2104.08530) demonstrate how topic can mislead attribution and motivate grammatical controls; their modern-language results cannot be transferred numerically to Latin. [Nagy’s study of the Heroides](https://arxiv.org/html/2202.11864) combines poetic and lexico-grammatical evidence and shows that different collections by one author can occupy distinct stylistic groups. Its “shorter” elegies start at 20 lines, already longer than our most difficult fragments.

**What I would change about the first attempt:** retain the raw and function-word embeddings as exploratory views, emphasize the supervised function-word model and independent character baseline for reference affiliation, and substantially downweight full masking and the earlier rank ensemble. The ensemble’s external centroid adaptation scores 69.6% on 16-line elegy, below both leading alternatives. This adaptation is not the original all-pairs clustering procedure, so it tests the recipe’s transfer rather than reproducing that clustering exactly. Similarity clusters should not receive author names without stronger verification.

## A concrete shared phrase—and why it is not an attribution

An exact six-word search across the sampled corpus finds **V.18**, *cum cecidit fato consul uterque pari*, also at **Ovid, Tristia 4.10.6**. This textual overlap is independently visible in the supplied poem and [the pinned Tristia source](https://raw.githubusercontent.com/PerseusDL/canonical-latinLit/8cef51623130f2412da410858e32c322eb796c0a/data/phi0959/phi008/phi0959.phi008.perseus-lat2.xml).

It is a concrete reason to examine Ovidian connections, but quotation, allusion, imitation, or a common source can also create an exact match. The broader style models do not consistently select Ovid for V. The search covers our sampled verses, not the full Latin corpus, and does not establish priority or direction of borrowing.

## Inspect the actual reference passages

[Nearest passages, with full excerpts and scores](nearest_passages.csv) records the three closest distinct source poems per author for each target, plus separate same-meter and Tristia retrievals. [JSON version](nearest_passages.json) preserves verse arrays. Similarity is cosine in the function-word embedding space, centered using the balanced main reference corpus. Each target is compared with 16-verse references, or 8/4 if shorter. The following expandable entries show the closest passage from each of the five authors and, for elegies, the separate closest Tristia passage. Excerpts show the first four lines of the selected span; complete spans are in the data.

Nearest-passage retrieval is descriptive and differs from author-centroid scoring or a trained classifier. All-five centering is used consistently for this retrieval, even when filtering by verse form. More numerous reference passages have more opportunities to be close; a single nearest passage is not balanced evidence of authorship.

{{PASSAGE_DETAILS}}

## Technical and interpretive limits

The 111-million-parameter LatinBERT checkpoint is pinned to revision `9059203ef18c6f284ef4524e15e325cfab567472` and runs locally. Each four-verse block is encoded separately; no target is concatenated with another poem or given author labels. The last four transformer layers are averaged, subtokens are averaged within lexical units, and longer passage/whole-poem vectors are weighted averages of block vectors. Raw vectors pool all units. Style vectors pool only a fixed function-word lexicon, including a heuristic split of productive *-que*. Partial masking averages three seeded replicas, masking recognized proper names and approximately half of other content units. Full masking replaces all non-function units. Both reduce lexical input without proving topic independence.

Case, diacritics, v/u and j/i are normalized; editorial punctuation is omitted. Literal signatures for the five candidate authors are replaced uniformly by *nomen*. Stanza supplies automatic Latin POS and morphology. This reduces some editorial and name leakage but does not eliminate spelling, edition, intertextuality, register, or tagger effects. A different edition or lexicon may change close calls.

**Pretraining exposure is a material limitation.** LatinBERT’s documented training sources include Perseus and the Latin Library, so it may have encountered both references and disputed targets. Stanza also uses Latin treebank training. The held-out tests are clean at the present classifier-fitting stage, not guaranteed clean at the pretraining stage. High neural accuracy cannot be interpreted as proof of generalization to wholly unseen Latin texts. The character baseline provides an independent comparison without language-model pretraining.

The study does not estimate authorship probabilities, the number of authors, or the probability of a “none of these authors” alternative. In particular, the five named authors are comparison anchors, not an exhaustive candidate list. Agreement across correlated embedding views is weaker evidence than agreement across genuinely different feature families. No metrical scansion, manuscript transmission model, chronology analysis, or specialist philological judgment has been substituted by these scores.

The most useful next evidential step would be independently checked metrical features, especially hexameter/pentameter endings, elision, caesurae, and clause placement, with book-held-out validation and an explicit unseen-author rejection test. The current evidence supports prioritized comparisons—VIII/IX/XII with Tibullus, the divided I–VI signals, and VII’s Horace/Virgil contrast—not confident reassignment of the poems.

## Reproducibility and checks

The bundle contains cleaned and annotated corpora, 4,496 block embeddings, model/source hashes, all 144 classification benchmarks, 54 verification experiments, 1,296 target comparisons, 564 passage retrievals, source-group fold assignments, and Python scripts. [README](README.md) gives the commands. The pretrained weights can be downloaded separately with the pinned setup script; they are not duplicated in the bundle.

[Validation](validation.json) confirmed all required exclusions, finite arrays, balanced author weights, disjoint train/test source groups, no exact cross-fold duplicate reference passages at any benchmark length, and consistent score/label outputs. The encoding audit found zero unknown subtokens and no truncation. Two reference blocks had no recognized function words; their style vectors receive zero weight rather than invented information. The run produced no SVM convergence warnings. All figures and tables above are generated from saved numerical results.
'''
    # Compute this corpus quantity instead of retaining an assumed count in the prose.
    tristia_lines=sum(len(s['lines']) for d in docs if d['split']=='transfer' for s in d['segments'])
    md=md.replace('3,551 sampled verses',f'{tristia_lines:,} sampled verses')
    details=[]
    for d in targets:
        rr=[r for r in passages if r['poem']==d['reference'] and r['rank_within_author']==1 and r['pool'] in ['all_five_main','ovid_tristia_transfer']]
        bits=[f'<details><summary>Poem {html.escape(d["reference"])} · nearest passages by author</summary>']
        for r in rr:
            label=f"{r['reference_poem']}, lines {r['line_start']}–{r['line_end']}"
            note=' · held-out Tristia' if r['pool']=='ovid_tristia_transfer' else ''
            bits.append(f'<p><a href="{html.escape(r["source_url"],quote=True)}">{html.escape(label)}</a> · cosine {r["cosine"]:.3f}{note}</p><blockquote>'+ '<br>'.join(html.escape(x) for x in r['lines'][:4])+'</blockquote>')
        bits.append('</details>');details.append('\n'.join(bits))
    md=md.replace('{PASSAGE_DETAILS}','\n\n'.join(details))
    (OUT/'report.md').write_text(md)
    body=markdown.markdown(md,extensions=['tables','fenced_code'])
    for name in ['poem_comparisons.png','benchmark_by_length.png']:
        body=body.replace(f'src="{name}"',f'src="data:image/png;base64,{base64.b64encode((OUT/name).read_bytes()).decode()}"')
    css='''body{font-family:Georgia,serif;color:#213547;background:#f6f4ee;margin:0;line-height:1.65}main{max-width:1120px;margin:40px auto;background:#fffefb;padding:50px 60px;border-top:8px solid #1c6576}h1,h2,h3,summary{font-family:system-ui,sans-serif;line-height:1.3}h1{font-size:2.2rem;letter-spacing:-.03em}h2{margin-top:2.6em;color:#1c6576;font-size:1.4rem}p{max-width:100ch}a{color:#156579;text-underline-offset:3px}table{border-collapse:collapse;width:100%;font-family:system-ui,sans-serif;font-size:.83rem;line-height:1.5;margin:22px 0}th{text-align:left;background:#eaf1ef}td,th{padding:9px 11px;border-bottom:1px solid #dce4e4;vertical-align:top}tr:nth-child(even){background:#f8f9f7}img{width:100%;height:auto;margin:20px 0}details{padding:12px 15px;border:1px solid #dce4e4;margin:12px 0;border-radius:4px}summary{cursor:pointer;font-size:.95rem;color:#1c6576}blockquote{color:#50616a;border-left:3px solid #cadbd6;margin:12px 0;padding-left:20px;font-style:italic}code{font-size:.8em;overflow-wrap:anywhere}pre{overflow:auto;padding:15px;background:#edf2f1}@media(max-width:800px){main{margin:0;padding:24px 15px}table{font-size:.7rem}td,th{padding:6px}h1{font-size:1.8rem}}@media print{main{margin:0;padding:0;border:0}details{break-inside:avoid}a{color:inherit}}'''
    (OUT/'report.html').write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Tibullus: external comparison</title><style>{css}</style></head><body><main>{body}</main></body></html>')
    print('Report and figures written;',len(md.split()),'words including expandable excerpts.')

if __name__=='__main__':main()
