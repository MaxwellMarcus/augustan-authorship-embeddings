"""Additive anonymous comparison corpus; frozen baseline encoder, no training.
Run from any directory with the project's work/venv/bin/python.
Sources/selection are fixed before encoding; --reuse verifies input/encoder/model hashes.
"""
import argparse
import collections
import hashlib
import html
import importlib.util
import json
import re
import unicodedata
from pathlib import Path
import numpy as np
from bs4 import BeautifulSoup

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
BASE = ROOT / 'outputs/sulpicia-group-averages'
CORPUS = ROOT / 'outputs/augustan-poetry-corpus'
SRC = OUT / 'sources'
PRI_URL = 'https://www.tha.de/~harsch/Chronologia/Lspost01/Priapea/pri_corp.html'
METER_URL = 'https://www.faenumpublishing.com/uploads/2/3/9/8/23987979/priapea_-_songs_for_a_phallic_god%E2%80%8B.pdf'
CAT_METER = 'https://www.jstor.org/stable/j.ctv1mcpmgv.9'
CAT_REFS = ['1','3','4','7','8','9','11','14','14a']
# Gau/Hayes/Nimis index p. xi mistakenly includes XV. Its own poem XV heading
# says hendecasyllable (p. 16), confirmed by the seven lines and Augustana layout.
PRI_REFS = [1,3,5,7,9,11,13,16,18,20,21,22,24,27,30,33,38,40,42,43,
            49,53,54,55,60,62,65,67,68,71,72,73,74,80]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p, obj): p.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n')
def jsonl(p, rows): p.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
def readrows(p): return [json.loads(x) for x in p.read_text().splitlines()]
def unit(x):
    x=np.asarray(x,dtype=np.float64)
    return x / np.linalg.norm(x,axis=-1,keepdims=True)
def centroid(x): return unit(np.mean(x,axis=0))
def norm(s):
    s=''.join(c for c in unicodedata.normalize('NFKD',s) if not unicodedata.combining(c))
    words=re.findall('[a-z]+',s.lower().replace('v','u').replace('j','i'))
    return ' '.join('nomen' if re.match(r'^(tibull|properti|horati|uergil|uirgil|nason|gratti|germanic|manili)',w) or w=='naso' else w for w in words)
def roman(s):
    v={'I':1,'V':5,'X':10,'L':50,'C':100}
    return sum(-v[c] if i+1<len(s) and v[c]<v[s[i+1]] else v[c] for i,c in enumerate(s))

def build():
    docs=[]
    for d in readrows(CORPUS/'documents.jsonl'):
        if d['work']=='Catalepton' and d['reference'] in CAT_REFS:
            d=dict(d)
            d.update(collection='Catalepton',meter='elegiac',training_eligible=False,
                source_document_id=d['id'],source_url=CAT_METER,
                modern_reference='15' if d['reference']=='14a' else d['reference'],
                editorial_notes='Existing Perseus/Ellis text. Source 14a is modern 15. Exclude corrupt couplet IX.29-30.',
                source_file=str(CORPUS/d['source_file']) if not Path(d['source_file']).is_absolute() else d['source_file'])
            docs.append(d)
    soup=BeautifulSoup((SRC/'priapea.html').read_bytes(),'html.parser')
    poems={}; number=None
    for h in soup.find_all('h3'):
        if h.select_one('.f_ruber'):
            number=roman(h.select_one('.f_ruber').get_text(strip=True)); poems[number]=[]
        elif number and h.get_text(' ',strip=True):
            poems[number].append((h.get_text(' ',strip=True),h.get('style','')))
    assert len(poems)==80
    indented=[n for n,ll in poems.items() if any('60px' in s for t,s in ll)]
    assert indented==PRI_REFS, (indented,PRI_REFS)
    for n in PRI_REFS:
        ll=poems[n]
        assert len(ll)%2==0 and all(('60px' in sty)==bool(i%2) for i,(t,sty) in enumerate(ll))
        docs.append(dict(id=f'Anonymous:CorpusPriapeorum:{n}',author='Unknown',
            work='Corpus Priapeorum',collection='Priapea',reference=str(n),meter='elegiac',
            partition='anonymous_comparison',cv_group=f'Anonymous:CorpusPriapeorum:{n}',
            source_file=str(SRC/'priapea.html'),source_url=PRI_URL,meter_source=METER_URL,
            training_eligible=False,date_scope='Uncertain; collection commonly dated late first/early second century CE; Augustana labels ca. 90 CE.',
            editorial_notes='Kytzler text via Augustana. Poem III has a tentative Ovid attribution in source; no author assigned. VII Pe-dico joined as pedico for tokenization.',
            lines=[dict(offset=i,source_line=str(i+1),text=t,flags=[]) for i,(t,sty) in enumerate(ll)]))
    # Purposive six-couplet pilot, five CIL entries, multiple unknown authors.
    # These are adopted published verse readings, NOT claims of diplomatic text.
    inscriptions=[
      ('1904','Admiror, paries, te non cecidisse ruina\nqui tot scriptorum taedia sustineas',
       'https://www.openstarts.units.it/server/api/core/bitstreams/db8b4278-986b-4f81-93a4-1d3afb6bae39/content',
       'Graverini, Ovidian Graffiti, p. 10: adopted literary reading. MAPPOLA 1739 has Admiror o pariens and ruinis; repeated witnesses 2461/2487 not added.',True),
      ('4091','Quisquis amat valeat, pereat qui nescit amare\nbis tanto pereat quisquis amare vetat',
       'https://db.mappola.eu/r/Inscriptions/show/1904',
       'Interpretative quisquis adopted for inscribed quis, explicitly marked as an editorial correction in MAPPOLA. Duplicate variants not added.',True),
      ('4957','Miximus in lecto. Fateor, peccauimus, hospes\nsi dices quare nulla matella fuit',
       'https://www.mqdq.it/ce/testo/ordinata/pf2280786',
       'MQDQ/CLE 932 reading dices retained (other editions dicis). Search-index text available; live MQDQ was a service notice.',False),
      ('7698b','Lasciuos uultus et blandos aufer ocellos\nconiuge ab alterius, sit tibi in ore pudor',
       'https://open.unive.it/mqdq/ce/testo/ordinata/pf2322771',
       'CLE 2054 lines 3-4, one complete wall couplet. Separate unit from the linens couplet, not an independent author claim. Damaged first wall couplet omitted.',False),
      ('7698c','Abluat unda pedes, puer et detergeat udos\nmappa torum uelet, lintea nostra caue',
       'https://open.unive.it/mqdq/ce/testo/ordinata/pf2322771',
       'CLE 2054 lines 5-6, one complete wall couplet. Two units share the same House of the Moralist context.',False),
      ('10241','Vellem essem gemma hora non amplius una\nut tibi signanti oscula pressa darem',
       'https://open.unive.it/mqdq/ce/testo/ordinata/pf2364226',
       'MQDQ adopted reading (h)ora expanded, prose salutation omitted. Graverini discusses metrical irregularity and fragmentary superior variant 1698, excluded. MAPPOLA gives missa instead of pressa; do not conflate witnesses/readings.',True),
    ]
    for ref,text,url,note,sensitive in inscriptions:
        ident='Anonymous:Pompeii:CIL_IV_'+ref
        docs.append(dict(id=ident,author='Unknown',work='Pompeian elegiac inscriptions',
            collection='Inscriptions',reference='CIL IV '+ref,meter='elegiac',
            cv_group=ident,partition='anonymous_comparison',training_eligible=False,
            source_url=url,editorial_notes=note,editorially_sensitive=sensitive,
            date_scope='Inscribed before 79 CE; database ranges 1-79 CE, not securely Augustan composition.',
            lines=[dict(offset=i,source_line=str(i+1),text=t,flags=[]) for i,t in enumerate(text.split('\n'))]))
    pairs=[]; excluded=[]
    for d in docs:
        assert len(d['lines'])%2==0
        for start in range(0,len(d['lines']),2):
            ll=d['lines'][start:start+2]
            flags=sorted(set(f for l in ll for f in l['flags']))
            text='\n'.join(l['text'] for l in ll)
            model='\n'.join(norm(l['text'].replace('Pe-dico','Pedico')) for l in ll)
            row=dict(id=f'{d["id"]}:{start+1}-{start+2}',document_id=d['id'],cv_group=d['cv_group'],
              author='Unknown',work=d['work'],collection=d['collection'],reference=d['reference'],
              meter='elegiac',partition='anonymous_comparison',training_eligible=False,
              line_offsets=[start,start+1],source_lines=[l['source_line'] for l in ll],
              text=text,model_text=model,quality_flags=flags,
              comparison_eligible=not flags,normalized_sha256=hashlib.sha256(model.encode()).hexdigest())
            pairs.append(row)
            if flags: excluded.append(dict(id=row['id'],reason=flags,text=text))
    jsonl(OUT/'documents.jsonl',docs);jsonl(OUT/'line_pairs.jsonl',pairs)
    rows=[r for r in pairs if r['comparison_eligible']]
    jsonl(OUT/'inputs.jsonl',rows)
    dump(OUT/'selection.json',dict(catalepton_refs=CAT_REFS,priapea_refs=PRI_REFS,
        catalepton_numbering='14a -> modern 15; 13a (late extra epitaph) excluded',
        priapea_index_correction='XV is incorrectly in the elegiac index of Gau/Hayes/Nimis, but its poem heading p.16 correctly says hendecasyllable. Excluded, leaving 34 poems.',
        exclusions=excluded,inscriptions='Purposive six-couplet pilot from five CIL entries; not random, exhaustive, or a single author. Adopted edited readings with provenance.',
        other_exclusions={'CIL IV 1520 and 9847':'Canonical Propertius/Ovid adaptations; hexameters rather than elegiac couplets',
          'CIL IV 1824':'Second pair not securely elegiac in inscribed form; avoid using an excerpt as a complete poem',
          'CIL IV 5296':'Uncertain reconstruction/meter', 'CIL IV 6635':'Damaged',
          'CIL IV 1928':'Damaged opening of pentameter', 'CIL IV 7698 first couplet':'Conjectural opening',
          'Repeated graffiti':'Only one version of each selected text'}))
    return docs,rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--reuse',action='store_true');args=ap.parse_args()
    docs,rows=build()
    spec=importlib.util.spec_from_file_location('baseline_encoder',BASE/'analyze.py')
    encoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(encoder)
    manifest=dict(inputs_sha256=sha(OUT/'inputs.jsonl'),encoder_sha256=sha(BASE/'analyze.py'),
      model_sha256=sha(ROOT/'work/model/model.safetensors'),tokenizer_sha256=sha(ROOT/'work/model/tokenizer.json'),
      base_embeddings_sha256=sha(BASE/'embeddings.npz'),base_inputs_sha256=sha(BASE/'inputs.jsonl'),
      script_sha256=sha(__file__),source_files={str(p.relative_to(OUT)):sha(p) for p in SRC.iterdir() if p.is_file()},
      base_corpus_documents_sha256=sha(CORPUS/'documents.jsonl'),date='2026-11-19')
    if args.reuse:
        old=json.loads((OUT/'manifest.json').read_text())
        for k in ['inputs_sha256','encoder_sha256','model_sha256','tokenizer_sha256']:
            assert old[k]==manifest[k],k
        z=np.load(OUT/'embeddings.npz');assert list(z['ids'])==[r['id'] for r in rows]
        vectors=z['embeddings'];runtime=old['runtime']
    else:
        vectors,runtime=encoder.encode(rows)
        np.savez_compressed(OUT/'embeddings.npz',ids=np.array([r['id'] for r in rows]),embeddings=vectors)
    manifest['runtime']=runtime
    assert vectors.shape==(len(rows),768) and np.isfinite(vectors).all()
    assert np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-5)
    oldrows=readrows(BASE/'inputs.jsonl');old=np.load(BASE/'embeddings.npz')
    assert list(old['ids'])==[r['id'] for r in oldrows]
    ov=old['embeddings'];bydoc=collections.defaultdict(list)
    for i,r in enumerate(rows):bydoc[r['document_id']].append(i)
    pv={p:centroid(vectors[ix]) for p,ix in bydoc.items()}
    groups={g:[d['id'] for d in docs if d['collection']==g] for g in ['Catalepton','Inscriptions','Priapea']}
    for g in ['Catalepton','Priapea']:
        groups[g+' (4–10 lines)']=[d['id'] for d in docs if d['collection']==g and 4<=len(d['lines'])<=10]
    groups['Inscriptions (less edited)']=[d['id'] for d in docs if d['collection']=='Inscriptions' and not d['editorially_sensitive']]
    groups['Catalepton (without epilogue)']=[p for p in groups['Catalepton'] if not p.endswith(':14a')]
    groups['Priapea (without III)']=[p for p in groups['Priapea'] if not p.endswith(':3')]
    labels=['Sulpicia','Sulpicia (gender-swapped)','Garland','Tibullus','Propertius','Ovid']
    refs={};pe_refs={};counts={}
    for g in ['Sulpicia','Garland','Tibullus','Propertius','Ovid']:
        dd=encoder.TARGET_MAP
        ix=[i for i,r in enumerate(oldrows) if dd.get(r['document_id'],r['author'])==g]
        pids=sorted(set(oldrows[i]['cv_group'] for i in ix))
        refs[g]=centroid(ov[ix]);pe_refs[g]=centroid([centroid(ov[[i for i in ix if oldrows[i]['cv_group']==p]]) for p in pids])
        counts[g]=dict(poems=len(pids),couplets=len(ix),lines=2*len(ix))
    swap=ROOT/'outputs/sulpicia-masculine-speaker'
    sr=readrows(swap/'paired_inputs.jsonl');sz=np.load(swap/'paired_embeddings.npz')
    assert list(sz['ids'])==[r['id'] for r in sr]
    edited=[i for i,r in enumerate(sr) if r.get('variant')=='synthetic masculine speaker']
    assert len(edited)==20
    sv=sz['embeddings'][edited];srows=[sr[i] for i in edited]
    sg='Sulpicia (gender-swapped)';refs[sg]=centroid(sv)
    pe_refs[sg]=centroid([centroid(sv[[i for i,r in enumerate(srows) if r['document_id']==p]]) for p in sorted(set(r['document_id'] for r in srows))])
    counts[sg]=counts['Sulpicia'];manifest['gender_swap_embeddings_sha256']=sha(swap/'paired_embeddings.npz')
    for g,pp in groups.items():
        labels.append(g);ix=[i for p in pp for i in bydoc[p]]
        refs[g]=centroid(vectors[ix]);pe_refs[g]=centroid([pv[p] for p in pp])
        counts[g]=dict(poems=len(pp),couplets=len(ix),lines=2*len(ix))
    c=np.stack([refs[g] for g in labels]);pc=np.stack([pe_refs[g] for g in labels])
    sim=c@c.T;psim=pc@pc.T
    loo={g:[dict(removed=p,similarity_to_sulpicia=float(centroid(vectors[[i for q in pp if q!=p for i in bydoc[q]]])@refs['Sulpicia'])) for p in pp] for g,pp in groups.items()}
    perpoem=[dict(id=d['id'],collection=d['collection'],reference=d['reference'],lines=len(d['lines']),
        used_couplets=len(bydoc[d['id']]),similarities={g:float(pv[d['id']]@refs[g]) for g in labels[:6]}) for d in docs]
    # Exact line overlaps with known-author input and within supplement; no assumption
    # that absence of exact overlap rules out quotation, allusion, or pretraining exposure.
    known=collections.defaultdict(list)
    for r in oldrows:
        for line in r['model_text'].split('\n'):known[line].append(r['id'])
    overlap=[dict(id=r['id'],line=l,matches=known[l]) for r in rows for l in r['model_text'].split('\n') if l in known]
    repeats=[h for h,n in collections.Counter(r['normalized_sha256'] for r in rows).items() if n>1]
    assert not repeats
    result=dict(labels=labels,counts=counts,cosine=sim.tolist(),equal_poem_cosine=psim.tolist(),groups=groups,
      per_poem=perpoem,leave_one_poem_out=loo,known_reference_exact_line_overlaps=overlap,
      method='Frozen LatinBERT, equal-word pooling of each two-line pair, unit couplets, normalized group means. Secondary: normalize each poem mean then average poems equally. No new training or fitted projection.',
      limitations=['Collection centroids are not author labels; unknown numbers of authors.',
       'Averaging does not remove topic. Genre, editorial practice, dates and sample size remain confounded.',
       'Short subsets restrict poem length but do not exactly match the six-poem Sulpicia profile.',
       'Raw cosines are compressed near one and are not probabilities or significance tests.',
       'Inscriptions are a six-couplet purposive pilot, much smaller than Sulpicia; two share a house.',
       'Frozen model may have encountered these works in pretraining; no claim of held-out generalization.'])
    dump(OUT/'results.json',result);dump(OUT/'manifest.json',manifest)
    np.savez_compressed(OUT/'centroids.npz',labels=np.array(labels),centroids=c,equal_poem_centroids=pc,
        poem_ids=np.array(list(pv)),poem_embeddings=np.stack(list(pv.values())))
    dump(OUT/'validation.json',dict(documents=len(docs),used_pairs=len(rows),dimension=768,
      finite_unit_vectors=True,unique_ids=len(set(r['id'] for r in rows))==len(rows),
      duplicate_normalized_pairs=repeats,exact_known_reference_line_overlaps=overlap,
      all_training_ineligible=all(not r['training_eligible'] for r in rows),
      priapea_all_80_poems_parsed=True,priapea_elegiac_count=34,source_lineation_preserved=True))
    render(result)
    for g in groups:
        i=labels.index(g);print(g,counts[g],{h:round(float(sim[i,labels.index(h)]),6) for h in labels[:3]},flush=True)

def render(r):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=r['labels'];a=np.array(r['cosine']);b=np.array(r['equal_poem_cosine'])
    plotgroups=['Catalepton','Catalepton (4–10 lines)','Inscriptions','Priapea','Priapea (4–10 lines)','Garland','Tibullus','Propertius','Ovid']
    ix=[labels.index(g) for g in plotgroups]
    fig,axs=plt.subplots(1,2,figsize=(12,5.8),sharey=True)
    y=np.arange(len(ix))
    for ax,mat,title in zip(axs,[a,b],['Equal weight per couplet','Equal weight per poem']):
        ax.plot(mat[ix,0],y,'o',label='Original Sulpicia',color='#2855ac',markersize=7)
        ax.plot(mat[ix,1],y,'D',label='Gender-swapped Sulpicia',color='#cc6537',markersize=5)
        for j,i in enumerate(ix): ax.plot([mat[i,0],mat[i,1]],[j,j],color='#aaaaaa',zorder=0)
        ax.set_title(title);ax.set_xlabel('Cosine similarity (zoomed scale; not a probability)');ax.grid(axis='x',alpha=.2)
        ax.legend(loc='lower left',fontsize=8)
    axs[0].set_yticks(y,plotgroups);axs[0].invert_yaxis()
    fig.suptitle('Anonymous collections compared with Sulpicia',fontsize=16)
    fig.tight_layout();fig.savefig(OUT/'sulpicia_comparison.png',dpi=170);fig.savefig(OUT/'sulpicia_comparison.svg');plt.close(fig)
    hl=labels[:9];hh=a[:9,:9]
    fig,ax=plt.subplots(figsize=(10,9));im=ax.imshow(hh,vmin=min(hh.min(),.95),vmax=1,cmap='viridis')
    ax.set_xticks(range(9),hl,rotation=42,ha='right');ax.set_yticks(range(9),hl)
    for i in range(9):
        for j in range(9):ax.text(j,i,f'{hh[i,j]:.4f}',ha='center',va='center',fontsize=8,color='black' if hh[i,j]>.986 else 'white')
    fig.colorbar(im,ax=ax,shrink=.7,label='Cosine similarity');ax.set_title('Collection averages · equal weight per couplet')
    fig.tight_layout();fig.savefig(OUT/'heatmap.png',dpi=170);fig.savefig(OUT/'heatmap.svg');plt.close(fig)
    def table(names):
        rows=[]
        for g in names:
            i=labels.index(g);c=r['counts'][g]
            rows.append(f'<tr><td>{html.escape(g)}</td><td>{c["poems"]}</td><td>{c["couplets"]}</td>'+''.join(f'<td>{a[i,j]:.6f}</td>' for j in [0,1,2])+f'<td>{b[i,0]:.6f}</td></tr>')
        return '<table><thead><tr><th>Collection</th><th>Poems / units</th><th>Couplets</th><th>Sulpicia</th><th>Gender-swapped</th><th>Garland</th><th>Sulpicia, equal poem</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table>'
    doclist=[]
    for d in readrows(OUT/'documents.jsonl'):
        text='\n'.join(l['text'] for l in d['lines'])
        doclist.append(f'<details><summary>{html.escape(d["work"]+" · "+d["reference"])}</summary><p>{html.escape(d["editorial_notes"])}</p><p><a href="{html.escape(d["source_url"])}">Source</a></p><pre>{html.escape(text)}</pre></details>')
    h='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Anonymous elegiac collections and Sulpicia</title><style>body{font:16px/1.55 system-ui,sans-serif;max-width:1180px;margin:45px auto;padding:0 25px;color:#192838;background:#f9fafc}h1{font-size:34px}h2{margin-top:2em}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:9px;border-bottom:1px solid #d4dce5;text-align:right}td:first-child,th:first-child{text-align:left}img{width:100%;background:white;border:1px solid #dce4ec}pre{white-space:pre-wrap}details{padding:10px;border-bottom:1px solid #ddd}.note{background:#e8eef7;padding:18px;border-radius:8px}a{color:#2855ac}</style>'''
    h+='<h1>Anonymous elegiac collections and Sulpicia</h1><p>19 November 2026 · Frozen LatinBERT · Additive comparison corpus</p>'
    h+='<div class="note"><b>Read these as collection similarities, not authorship probabilities.</b> The collections can contain multiple authors. Averaging reduces some sampling variation but does not eliminate topic, genre, or textual-editing effects.</div>'
    h+='<h2>Collection averages</h2>'+table(labels[6:9]+labels[2:6])
    h+='<p><b>Interpretation:</b> With equal couplet weights, Priapea is closer to Sulpicia (0.9808) than Catalepton is (0.9773). Equal poem weights reverse that order: Catalepton 0.9795, Priapea 0.9768. Neither collection is closer to Sulpicia than Propertius or Ovid under either weighting. Both full collections are closer to each of the three known elegists than to Sulpicia. These are descriptive comparisons, not evidence assigning an author.</p>'
    h+='<p>The short Catalepton subset is a useful natural size comparison: six poems and 38 lines, versus Sulpicia’s six poems and 40 lines. Its similarity to Sulpicia is 0.9769 with equal couplet weights and 0.9771 with equal poem weights. Similar collection size does not create an unusually close match here, although differences of topic, style and possible authorship remain.</p>'
    h+='<img src="sulpicia_comparison.png" alt="Cosine similarity to original and gender-swapped Sulpicia under two weighting rules">'
    h+='<h2>Length and editorial sensitivity</h2>'+table(labels[9:])
    h+='<p>The short subsets include all eligible poems of 4–10 lines, selected before embeddings. They are not exact matches to Sulpicia’s six-poem profile. Catalepton short includes the four-line epilogue (source 14a = modern 15). The less-edited inscription subset omits 1904, 4091 and 10241; it is only three couplets. Two of those come from the same house.</p>'
    h+='<img src="heatmap.png" alt="Pairwise cosine heatmap of collection centroids">'
    h+='<h2>What was added</h2><ul><li><b>Catalepton:</b> nine elegiac poems, using the existing Perseus/Ellis source. One corrupt couplet (IX.29–30) is excluded; 62 usable couplets remain. The six iambic poems and extra epitaph 13a are outside this comparison.</li><li><b>Corpus Priapeorum:</b> 34 elegiac poems from the 80-poem collection, distinct from the three Appendix Vergiliana Priapea. The metrical index in Gau/Hayes/Nimis mistakenly includes XV: its own heading correctly calls it hendecasyllabic. XV is excluded.</li><li><b>Inscriptions:</b> six independent wall-couplet units from five CIL entries, a purposive pilot rather than an exhaustive corpus. Adopted published readings are documented below. Repeated versions and recognizable canonical quotations are not multiplied.</li></ul>'
    h+='<h2>Dating and method</h2><p>Catalepton’s composition and compilation dates are uncertain; a first-century CE collection is proposed in scholarship. The Priapea source labels the collection approximately 90 CE. Pompeian inscriptions predate the destruction in 79 CE, which does not establish Augustan composition. These are nearby-period comparisons, not secure contemporary controls.</p>'
    h+='<p>'+html.escape(r['method'])+'</p><p>Original Sulpicia, Garland and known elegists reuse the earlier verified embedding cache. Gender-swapped Sulpicia uses the existing full speaker/lover/rival reversal. Known authors retain all usable elegy from the existing corpus. No fitting was performed. Cache provenance, document membership, individual poem similarities and leave-one-poem-out values are supplied in JSON.</p>'
    h+='<ul>'+''.join('<li>'+html.escape(x)+'</li>' for x in r['limitations'])+'</ul>'
    h+='<h2>Data and reproducibility</h2><p><a href="documents.jsonl">Documents</a> · <a href="line_pairs.jsonl">Couplets</a> · <a href="results.json">Results and individual poems</a> · <a href="selection.json">Selection and exclusions</a> · <a href="manifest.json">Provenance</a> · <a href="validation.json">Validation</a> · <a href="build_and_compare.py">Analysis script</a></p>'
    h+='<h2>Texts and editorial decisions</h2>'+''.join(doclist)
    h+='<h2>Sources</h2><ul>'+''.join(f'<li><a href="{html.escape(url)}">{html.escape(name)}</a></li>' for name,url in [('Catalepton metrical inventory: Franklinos',CAT_METER),('Priapea Latin text: Bibliotheca Augustana / Kytzler',PRI_URL),('Priapea metrical reference: Gau, Hayes and Nimis',METER_URL),('Catalepton date discussion: Farrell','https://academic.oup.com/book/40538/chapter-abstract/347864227'),('Graverini: Ovidian Graffiti','https://www.openstarts.units.it/server/api/core/bitstreams/db8b4278-986b-4f81-93a4-1d3afb6bae39/content')])+'</ul></html>'
    (OUT/'report.html').write_text(h)
    (OUT/'README.md').write_text('''# Anonymous elegiac comparison supplement

Open report.html for graphs, counts, editorial decisions, and links.
This directory is an additive corpus supplement. The parent corpus and training
pool are untouched. Catalepton was already archived: these nine records enrich
its metrical metadata, not nine new discoveries. Use source_document_id to avoid
duplicating it if merging with the base corpus. Priapea and inscriptions are new.
All records are comparison-only, never supervised author-training labels.

Reproduce from the project root:
`work/venv/bin/python outputs/anonymous-elegy-comparison/build_and_compare.py --reuse`
Omit --reuse to re-encode using the frozen baseline. Sources are archived locally;
MQDQ text was available through indexed search results while its live site served
a service notice. Those manually transcribed adopted readings and the exact URLs
are in documents.jsonl and the script. No reconstructed Latin was generated.

Primary: unit-normalized mean of unit couplet embeddings. Secondary: equal poem
weights. Short subsets use complete poems of 4–10 lines. They do not exactly match
Sulpicia's distribution of lengths or collection size. Results are descriptive.
''')

if __name__=='__main__': main()
