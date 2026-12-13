"""Frozen LatinBERT group centroids; run with work/venv/bin/python.

No fitted parameters, target-driven feature selection, centering, or PCA.
--reuse reuses embeddings only when input, encoder, and model hashes agree.
"""
import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import argparse
import hashlib
import html
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
CORPUS = ROOT / 'outputs/augustan-poetry-corpus'
BASE = ROOT / 'work/model'
LABELS = ['Sulpicia', 'Garland', 'Tibullus', 'Propertius', 'Ovid']
ROMAN = ['VIII', 'IX', 'X', 'XI', 'XII', 'XIII', 'XIV', 'XV', 'XVI', 'XVII', 'XVIII']
TARGET_MAP = {'Target:' + s: ('Garland' if i < 5 else 'Sulpicia') for i, s in enumerate(ROMAN)}
SEED = 20261119

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

def centroid(x):
    return unit(np.mean(x, axis=0))

def encode(rows):
    import torch
    from transformers import AutoModel, PreTrainedTokenizerFast
    torch.set_num_threads(2)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    tok = PreTrainedTokenizerFast.from_pretrained(BASE, local_files_only=True)
    model = AutoModel.from_pretrained(BASE, local_files_only=True,
        torch_dtype=torch.float16 if device == 'mps' else torch.float32).to(device).eval()
    model.requires_grad_(False)
    vectors, cache = [], {}
    with torch.inference_mode():
        for start in range(0, len(rows), 24):
            examples = []
            for row in rows[start:start+24]:
                lines = row['model_text'].split('\n')
                assert len(lines) == 2
                ids, types, weights = [tok.cls_token_id], [0], [0.]
                for typ, line in enumerate(lines):
                    for word in line.split():
                        if word not in cache:
                            cache[word] = tok.encode(word, add_special_tokens=False)
                        sub = cache[word]
                        ids += sub
                        types += [typ] * len(sub)
                        weights += [1. / len(sub)] * len(sub)
                    ids.append(tok.sep_token_id)
                    types.append(typ)
                    weights.append(0.)
                assert len(ids) <= 96, row['id']
                examples.append((ids, types, weights))
            width = 8 * math.ceil(max(len(e[0]) for e in examples) / 8)
            inp = {'input_ids': [], 'token_type_ids': [], 'attention_mask': []}
            weights = []
            for ids, types, w in examples:
                n = width - len(ids)
                inp['input_ids'].append(ids + [tok.pad_token_id] * n)
                inp['token_type_ids'].append(types + [0] * n)
                inp['attention_mask'].append([1] * len(ids) + [0] * n)
                weights.append(w + [0.] * n)
            inp = {k: torch.tensor(v, device=device) for k, v in inp.items()}
            w = torch.tensor(weights, device=device, dtype=torch.float32)
            h = model(**inp).last_hidden_state.float()
            z = (h * w[:, :, None]).sum(1) / w.sum(1, keepdim=True)
            vectors.append(torch.nn.functional.normalize(z, dim=-1).cpu().numpy())
            if start % 1200 == 0:
                print(f'Encoded {min(start+24,len(rows))}/{len(rows)}', flush=True)
    return np.concatenate(vectors), {'device': device, 'dtype': str(next(model.parameters()).dtype),
        'torch': torch.__version__, 'batch_size': 24}

def savefig(fig, name):
    fig.savefig(OUT / (name + '.png'), dpi=180, bbox_inches='tight', facecolor='white')
    fig.savefig(OUT / (name + '.svg'), bbox_inches='tight', facecolor='white')
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reuse', action='store_true')
    ap.add_argument('--trials', type=int, default=1000)
    args = ap.parse_args()
    allrows = [json.loads(l) for l in (CORPUS/'line_pairs.jsonl').read_text().splitlines()]
    rows = [r for r in allrows if r['document_id'] in TARGET_MAP or
        (r['training_eligible'] and r['meter'] == 'elegiac' and r['author'] in ['Tibullus', 'Propertius', 'Ovid'])]
    targets = [r for r in rows if r['document_id'] in TARGET_MAP]
    assert len(targets) == 77 and all(not r['quality_flags'] for r in targets)
    assert set(r['document_id'] for r in targets) == set(TARGET_MAP)
    provenance = {'corpus_sha256': sha(CORPUS/'line_pairs.jsonl'),
        'base_model_sha256': sha(BASE/'model.safetensors'), 'script_sha256': sha(__file__),
        'tokenizer_sha256': sha(BASE/'tokenizer.json'), 'seed': SEED, 'trials_per_author_pair': args.trials,
        'input_sha256': hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()}
    (OUT/'inputs.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))
    if args.reuse and (OUT/'embeddings.npz').exists():
        old = json.loads((OUT/'manifest.json').read_text())
        for k in ['corpus_sha256','base_model_sha256','script_sha256','tokenizer_sha256','input_sha256']:
            assert old[k] == provenance[k], f'Cache provenance mismatch: {k}'
        cache = np.load(OUT/'embeddings.npz')
        assert list(cache['ids']) == [r['id'] for r in rows]
        vectors = cache['embeddings']
        runtime = old['runtime']
    else:
        vectors, runtime = encode(rows)
        np.savez_compressed(OUT/'embeddings.npz', ids=np.array([r['id'] for r in rows]), embeddings=vectors)
    provenance['runtime'] = runtime
    (OUT/'manifest.json').write_text(json.dumps(provenance, indent=2))
    assert vectors.shape == (len(rows), 768) and np.isfinite(vectors).all()
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    bypoem = defaultdict(list)
    for i, row in enumerate(rows):
        bypoem[row['cv_group']].append(i)
    poemvec = {p: centroid(vectors[ix]) for p, ix in bypoem.items()}
    groups = {g: [] for g in LABELS}
    ovidworks = defaultdict(list)
    for poem, ix in bypoem.items():
        r = rows[ix[0]]
        group = TARGET_MAP.get(r['document_id'], r['author'])
        if group == 'Ovid':
            ovidworks[r['work']].append(poem)
        groups[group].append(poem)
    equal_poem = np.stack([centroid([poemvec[p] for p in groups[g]]) for g in LABELS])
    centroids = np.stack([centroid(vectors[[i for p in groups[g] for i in bypoem[p]]]) for g in LABELS])
    cosine = centroids @ centroids.T
    assert np.allclose(cosine, cosine.T) and np.allclose(np.diag(cosine), 1)
    counts = {g: {'poems': len(groups[g]), 'couplets': sum(len(bypoem[p]) for p in groups[g])} for g in LABELS}
    counts['Sulpicia']['lines'] = 40
    counts['Garland']['lines'] = 114
    print('COUNTS', counts, flush=True)
    print('COSINES', np.round(cosine, 6), flush=True)
    loo = []
    for gi, g in enumerate(LABELS[:2]):
        for removed in groups[g]:
            c = centroid(vectors[[i for p in groups[g] if p != removed for i in bypoem[p]]])
            loo.append({'group': g, 'removed': removed,
                'similarity': {h: float(c @ centroids[j]) for j, h in enumerate(LABELS) if j != gi}})
    # Work-specific centroids use the same equal-couplet rule as the main analysis.
    workvec = {w: centroid(vectors[[i for p in pp for i in bypoem[p]]]) for w, pp in ovidworks.items()}
    ovid_all = centroid(list(workvec.values()))
    ovid_sensitivity = {'work_counts': {w: {'sections':len(pp),'couplets':sum(len(bypoem[p]) for p in pp)} for w,pp in ovidworks.items()},
        'similarities_by_work': {w: {g: float(v @ centroids[i]) for i,g in enumerate(LABELS[:2])} for w,v in workvec.items()},
        'equal_work_centroid': {g: float(ovid_all @ centroids[i]) for i,g in enumerate(LABELS[:2])}}
    # Length-matched pseudo-collections from known authors. Each poem contributes one
    # contiguous block; no shared poem within an author-pair trial, no replacement.
    profiles = {g: [len(bypoem[p]) for p in groups[g]] for g in LABELS[:2]}
    candidates = {}
    for g in LABELS[2:]:
        candidates[g] = {}
        for length in set(profiles['Sulpicia'] + profiles['Garland']):
            candidates[g][length] = {}
            for p in groups[g]:
                ix = bypoem[p]
                valid = []
                for start in range(len(ix)-length+1):
                    chunk = ix[start:start+length]
                    # cv_group may merge a/b sections: never cross a source document or gap.
                    rr = [rows[i] for i in chunk]
                    if len(set(r['document_id'] for r in rr)) != 1:
                        continue
                    if any(rr[k+1]['line_offsets'][0] != rr[k]['line_offsets'][0]+2 for k in range(length-1)):
                        continue
                    valid.append(np.mean(vectors[chunk], axis=0))
                if valid:
                    candidates[g][length][p] = np.stack(valid)
    rng = np.random.default_rng(SEED)
    def draw(g, profile, excluded):
        vv, chosen = [], set()
        for n in sorted(profile, reverse=True):
            eligible = [p for p in candidates[g][n] if p not in excluded and p not in chosen]
            assert eligible, (g, n, excluded, chosen)
            p = eligible[int(rng.integers(len(eligible)))]
            blocks = candidates[g][n][p]
            vv.append(n * blocks[int(rng.integers(len(blocks)))])
            chosen.add(p)
        return centroid(vv), chosen
    simulations = {}
    for ga in LABELS[2:]:
        for gb in LABELS[2:]:
            vals = []
            for _ in range(args.trials):
                b, chosen = draw(gb, profiles['Garland'], set())
                a, _ = draw(ga, profiles['Sulpicia'], chosen if ga == gb else set())
                vals.append(float(a @ b))
            simulations[ga+' | '+gb] = np.array(vals)
    same = np.concatenate([v for k,v in simulations.items() if k.split(' | ')[0] == k.split(' | ')[1]])
    different = np.concatenate([v for k,v in simulations.items() if k.split(' | ')[0] != k.split(' | ')[1]])
    observed = float(cosine[0,1])
    summary = {'observed_sulpicia_garland': observed,
        'same_author_quantiles_025_50_975': np.quantile(same,[.025,.5,.975]).tolist(),
        'different_author_quantiles_025_50_975': np.quantile(different,[.025,.5,.975]).tolist(),
        'fraction_same_author_at_or_below_observed': float(np.mean(same <= observed)),
        'fraction_different_author_at_or_below_observed': float(np.mean(different <= observed)),
        'descriptive_same_vs_different_auc': float(roc_auc_score(np.r_[np.ones(len(same)),np.zeros(len(different))],np.r_[same,different]))}
    print('MATCHED CONTEXT', summary, flush=True)
    result = {'groups': groups, 'counts': counts, 'labels': LABELS, 'cosine': cosine.tolist(),
        'leave_one_out': loo, 'equal_poem_weighted_cosine': (equal_poem@equal_poem.T).tolist(),
        'ovid_sensitivity': ovid_sensitivity, 'matched_context': summary,
        'matched_profiles_couplets': profiles,
        'matched_pair_quantiles': {k: np.quantile(v,[.025,.5,.975]).tolist() for k,v in simulations.items()},
        'poems': [{'id':p,'couplets':len(ix),'documents':sorted(set(rows[i]['document_id'] for i in ix))} for p,ix in bypoem.items()]}
    (OUT/'results.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))
    np.savez_compressed(OUT/'centroids.npz', labels=np.array(LABELS), centroids=centroids,
        poem_ids=np.array(list(poemvec)), poem_embeddings=np.stack(list(poemvec.values())))
    np.savez_compressed(OUT/'matched_samples.npz', **simulations)
    (OUT/'cosine.csv').write_text(','+','.join(LABELS)+'\n'+'\n'.join(g+','+','.join(f'{x:.8f}' for x in row) for g,row in zip(LABELS,cosine))+'\n')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    names = ['Sulpicia\nIII.13–18','Garland\nIII.8–12','Tibullus\nI–II','Propertius\nElegies','Ovid\nAll usable elegy']
    fig, ax = plt.subplots(figsize=(8.6,7))
    vmin = math.floor(float(cosine.min())*100)/100
    im = ax.imshow(cosine, cmap='YlGnBu', vmin=vmin, vmax=1)
    ax.set(xticks=range(5),yticks=range(5),xticklabels=names,yticklabels=names)
    for i in range(5):
        for j in range(5):
            ax.text(j,i,f'{cosine[i,j]:.4f}',ha='center',va='center',color='white' if cosine[i,j] > vmin+.65*(1-vmin) else '#172b3a',fontsize=12)
    ax.set_title('Similarity of average corpus embeddings',loc='left',pad=22,fontweight='bold',fontsize=17)
    fig.colorbar(im,ax=ax,shrink=.72,label='Cosine similarity · expanded color scale')
    fig.text(.13,.015,'Frozen LatinBERT • equal couplet weights • high cosine is not an authorship probability',fontsize=9,color='#475569')
    fig.tight_layout(rect=[0,.045,1,1]); savefig(fig,'similarity_heatmap')
    fig, axes = plt.subplots(1,2,figsize=(11.5,4.7),sharex=True)
    for gi, ax in enumerate(axes):
        others = [j for j in range(5) if j != gi]
        entries = [r for r in loo if r['group']==LABELS[gi]]
        for y,j in enumerate(others):
            vv = [r['similarity'][LABELS[j]] for r in entries]
            ax.plot([min(vv),max(vv)],[y,y],color='#99b7ca',lw=5,zorder=1)
            ax.scatter(vv,[y]*len(vv),color='#628aa0',s=20,zorder=2)
            ax.scatter(cosine[gi,j],y,color='#b84425',s=65,zorder=3)
        ax.set(yticks=range(4),yticklabels=[LABELS[j] for j in others],xlabel='Cosine similarity',title=LABELS[gi]+' average')
        ax.invert_yaxis(); ax.grid(axis='x',alpha=.2)
    fig.suptitle('Does one poem drive the comparison?',x=.06,ha='left',fontweight='bold',fontsize=17)
    fig.text(.06,.015,'Orange: all poems. Blue: remove one poem from the named target group; comparator stays fixed.\nRanges are sensitivity checks, not confidence intervals.',fontsize=9,color='#475569')
    fig.tight_layout(rect=[0,.09,1,.95]); savefig(fig,'leave_one_poem_out')
    fig, ax = plt.subplots(figsize=(9.6,5.4))
    bins = np.linspace(min(same.min(),different.min(),observed)-.001,max(same.max(),different.max(),observed)+.001,55)
    ax.hist(different,bins=bins,density=True,alpha=.50,color='#d6873c',label='Different known authors')
    ax.hist(same,bins=bins,density=True,alpha=.50,color='#447b9f',label='Same known author · disjoint poems')
    ax.axvline(observed,color='#982f3b',lw=2.5,label=f'Sulpicia–Garland: {observed:.4f}')
    ax.set(xlabel='Cosine between matched collection averages',ylabel='Density')
    ax.set_title('How distinctive is the Sulpicia–Garland similarity?',loc='left',pad=18,fontweight='bold',fontsize=16)
    ax.legend(fontsize=10,loc='upper left')
    fig.text(.08,.02,'Known-author collections match the targets’ 6/5 poem counts and 20/57 couplet totals.\nContiguous excerpts from distinct poems; repeated draws are dependent. Descriptive context, not a significance test.',fontsize=9,color='#475569')
    fig.tight_layout(rect=[0,.09,1,1]); savefig(fig,'matched_collection_context')
    render_report(result, provenance)

def render_report(r, manifest):
    c = np.array(r['cosine']); s = r['matched_context']
    table = '<table><tr><th>Group</th><th>Poems / sections</th><th>Usable couplets</th></tr>' + ''.join(f'<tr><td>{html.escape(g)}</td><td>{v["poems"]}</td><td>{v["couplets"]}</td></tr>' for g,v in r['counts'].items())+'</table>'
    simtable = '<table><tr><th>Comparison</th><th>Sulpicia</th><th>Garland</th></tr>'+''.join(f'<tr><td>{html.escape(LABELS[j])}</td><td>{c[0,j]:.4f}</td><td>{c[1,j]:.4f}</td></tr>' for j in range(2,5))+'</table>'
    ovid = r['ovid_sensitivity']
    worktable = '<table><tr><th>Ovid work</th><th>Sections</th><th>Couplets</th><th>vs Sulpicia</th><th>vs Garland</th></tr>'+''.join(f'<tr><td>{w}</td><td>{n["sections"]}</td><td>{n["couplets"]}</td><td>{ovid["similarities_by_work"][w]["Sulpicia"]:.4f}</td><td>{ovid["similarities_by_work"][w]["Garland"]:.4f}</td></tr>' for w,n in ovid['work_counts'].items())+'</table>'
    primary = '\n'.join(f'- {LABELS[j]}: Sulpicia {c[0,j]:.4f}; Garland {c[1,j]:.4f}.' for j in range(2,5))
    finding = f'Sulpicia–Garland cosine: {c[0,1]:.4f}. Sulpicia’s nearest full reference average is {LABELS[2+np.argmax(c[0,2:])]}; the Garland’s is {LABELS[2+np.argmax(c[1,2:])]}. These are similarities of frozen language-model representations, not authorship probabilities.'
    interpretation = '''The Garland is closer to Tibullus than to either Propertius or Ovid, and that ordering survives every leave-one-Garland-poem-out calculation and equal-poem weighting. Sulpicia's corpus is less similar to every reference corpus than the Garland is. Its very small Ovid-versus-Propertius preference reverses under equal-poem weighting, so there is no robust nearest-author result for Sulpicia. In the matched-length comparison, Sulpicia–Garland similarity is unusually low relative to both same-author and different-author samples. This makes a difference between the two collections worth investigating, but it also cautions that the reference experiment may not capture their short-poem form and shared literary setting. The same-author and different-author distributions overlap substantially. These results do not establish different authors or identify the Garland's author as Tibullus.'''
    methods = '''Each intact pair of lines is encoded separately by the untouched local latincy/latin-bert model. Pool the last hidden layer with equal weight per word (divide a word’s weight among its subword tokens; exclude special and padding tokens), then L2-normalize. Within each collection, average ALL its couplet vectors with equal weight and normalize. Thus each intact couplet contributes equally, and long works contribute in proportion to their usable length. Compare collection vectors by cosine. As a sensitivity check, also normalize each poem's mean vector and give each poem/section equal weight in its collection centroid. No fitted head, fine-tuning, centering, or removal of embedding dimensions is used. Propertius sections sharing a corpus cv_group count as one poem. Existing preprocessing lowercases, harmonizes u/v and i/j, removes editorial punctuation and replaces canonical author-name signatures with nomen. Other names, including Sulpicia and Cerinthus, remain. Normalization and exclusions come from the existing corpus; the exact model_text inputs are archived. Reference texts use training_eligible elegiac pairs. Target texts remain target-only, and all 77 target couplets are intact and unflagged.'''
    limitations = '''Averaging reduces some poem-specific variation, but does not subtract topic. Shared love themes, names, dramatic situation, metre, textual transmission, and LatinBERT’s common embedding direction can survive averaging. The two target groups are related literary sequences, so thematic resemblance is especially plausible. Differences in similarity to large reference centroids are descriptive; the much shorter Sulpicia corpus has more sampling variation. Grouping by a scholarly attribution does not independently test whether the poems within that group share an author. A centroid can also hide mixed authorship. LatinBERT’s pretraining may include these ancient texts: this is an exploratory representation analysis, not a held-out authorship test.'''
    sources = '''<p>The conventional division is III.8–12 (Garland / amicus Sulpiciae) and III.13–18 (six poems attributed to Sulpicia); equivalent four-book numbers are IV.2–6 and IV.7–12. <a href="https://academic.oup.com/book/59961/chapter/513027782">Anke Walter, 2025, “Elegiac Appendices: Sulpicia and Ovid’s Tristia”</a> explains both this division and competing attributions, including assigning III.9 and III.11 to Sulpicia. We use the requested conventional groups as hypotheses. See also <a href="https://litgloss.buffalo.edu/sulpicia/text.php">University at Buffalo’s six-poem text</a> and <a href="https://classics.princeton.edu/events/2025/distributed-authorship-sulpicia-corpus">Alison Keith’s discussion of distributed authorship</a>.</p>'''
    weighted = np.array(r['equal_poem_weighted_cosine'])
    weighted_text = f'Giving every poem/section equal weight instead yields Sulpicia–Garland {weighted[0,1]:.4f}. Against Tibullus, Propertius, and Ovid respectively: Sulpicia '+', '.join(f'{x:.4f}' for x in weighted[0,2:])+'; Garland '+', '.join(f'{x:.4f}' for x in weighted[1,2:])+'.'
    context = f'''For each of the nine ordered known-author pairings, draw {manifest['trials_per_author_pair']:,} pseudo-collection pairs. One collection has Sulpicia’s six poem lengths (5, 4, 2, 3, 3, 3 couplets), the other the Garland’s five (12, 12, 13, 10, 10). Each length is supplied by a random contiguous excerpt from a distinct eligible poem, sampled without replacement within a trial. Same-author collections cannot share a poem. Choose longer excerpts first. This conditions on poems with enough intact lines and matches line counts, not topics or whole-poem structure. Samples repeat across trials. The observed similarity is at the {100*s['fraction_same_author_at_or_below_observed']:.1f}th percentile of same-author draws and the {100*s['fraction_different_author_at_or_below_observed']:.1f}th percentile of different-author draws. The descriptive AUC distinguishing these known same/different draws is {s['descriptive_same_vs_different_auc']:.3f}; it is not a validation score on independent poems. Neither percentile is an authorship probability or a p-value.'''
    body = f'''<h1>Average embeddings of Sulpicia, the Garland, and the elegists</h1><p class="sub">Frozen LatinBERT · {manifest['seed']} analysis seed · no training</p><p class="lead">{finding}</p>
    {simtable}<p>{interpretation}</p><p><strong>The main question:</strong> do these group averages show a distinctive relationship? Read the raw similarities together with the matched-size comparison below; a high score alone cannot identify an author.</p>
    <img src="similarity_heatmap.png" alt="Pairwise cosine heatmap of five collection centroids">
    <h2>Collections and weighting</h2>{sources}{table}<p>The main Ovid average includes every usable elegiac couplet already in our corpus: Amores, Heroides, Ars Amatoria, Remedia Amoris, Medicamina and Ibis. Tibullus uses Books I–II, Propertius all eligible elegies. We retain prior quality and attribution exclusions (including disputed Amores III.5 and Heroides XV–XXI). Fasti, Tristia and Ex Ponto are present in the archive but remain unusable because of known lineation issues; they are excluded, not silently repaired. Thus this uses all usable assembled elegy, not every surviving elegiac line. Metamorphoses is hexameter and is excluded. Fragmentary Gallus is not a sufficiently intact comparison corpus. No new source texts were added.</p>
    <h2>What averaging does</h2><p>{methods}</p><p>{limitations}</p>
    <h2>Sensitivity to individual poems</h2><img src="leave_one_poem_out.png" alt="Full target centroid and leave-one-poem-out comparisons"><p>The blue dots remove one target poem at a time while leaving the comparator unchanged. They show the influence of individual poems; these are not statistical confidence intervals. Complete omitted-poem values are in results.json.</p><p>{weighted_text}</p>
    <h2>Comparison at the targets’ text lengths</h2><img src="matched_collection_context.png" alt="Same-author and different-author matched collection similarity distributions"><p>{context}</p>
    <h2>Ovid work-by-work sensitivity</h2>{worktable}<p>Averaging these six work centroids with equal work weights gives cosine {ovid['equal_work_centroid']['Sulpicia']:.4f} to Sulpicia and {ovid['equal_work_centroid']['Garland']:.4f} to the Garland. This changes both genre composition and weighting, so it is a supplement to the full usable-corpus comparison. Each row uses all usable couplets of that work with equal couplet weights. The equal-work summary weights each normalized work centroid equally. Within long works, the reported section counts refer to books or whole-work sections, not individual short poems.</p>
    <h2>Reproduce or inspect</h2><p><a href="results.json">Results and poem membership</a> · <a href="cosine.csv">Cosine matrix</a> · <a href="inputs.jsonl">Exact encoded inputs</a> · <a href="manifest.json">Hashes and provenance</a> · <a href="analyze.py">Analysis code</a> · <a href="embeddings.npz">Couplet embeddings</a> · <a href="centroids.npz">Poem and collection embeddings</a> · <a href="matched_samples.npz">Matched sample cosines</a></p>
    <pre>work/venv/bin/python outputs/sulpicia-group-averages/analyze.py --reuse</pre><p>Each figure is also available as SVG. Existing source texts and preprocessing are unchanged.</p>'''
    css = 'body{max-width:1050px;margin:45px auto;padding:0 26px;font:17px/1.6 system-ui;color:#172b3a;background:#fff}h1{font-size:36px;line-height:1.2}h2{margin-top:45px;font-size:25px}.sub{color:#607080}.lead{background:#edf4f7;padding:20px;border-left:4px solid #447b9f}img{width:100%;height:auto;margin:20px 0}table{border-collapse:collapse;width:100%;font-size:16px}td,th{padding:10px 12px;text-align:left;border-bottom:1px solid #d8e0e6}th{background:#edf4f7}a{color:#17658a}pre{overflow:auto;background:#f0f3f6;padding:16px}'
    (OUT/'report.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Sulpicia group averages</title><style>'+css+'</style><main>'+body+'</main></html>')
    (OUT/'README.md').write_text('# Sulpicia group-average embeddings\n\n'+finding+'\n\n'+primary+'\n\n'+interpretation+'\n\n'+methods+'\n\n'+limitations+'\n\n'+weighted_text+'\n\n'+context+'\n\nOpen report.html for figures, exact membership, supplementary Ovid comparisons, sources, and downloadable data.\n\nRun from project root: `work/venv/bin/python outputs/sulpicia-group-averages/analyze.py --reuse`\n')

if __name__ == '__main__':
    main()
