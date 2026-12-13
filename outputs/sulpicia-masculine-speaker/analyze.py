"""Controlled speaker-gender edits, using frozen LatinBERT and archived references.
Run from project root with work/venv/bin/python; --reuse avoids re-encoding.
"""
import argparse, copy, hashlib, html, importlib.util, json, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent/'sulpicia-group-averages'
SOURCES = {n:f'https://dcc.dickinson.edu/sulpicia/{n}' for n in range(13,19)}
# Changes are keyed by poem, one-based line, exact token; never global gender replacement.
EDITS = [
 ('XIII',10,'digna','dignus','Nominative adjective referring to the speaker.'),
 ('XIV',3,'puellae','puero','Dative singular after apta: girl → boy/young man.'),
 ('XIV',7,'abducta','abductus','Nominative participle referring to the speaker.'),
 ('XV',1,'puellae','pueri','Genitive singular with animo: the girl’s → the boy’s.'),
 ('XVI',2,'inepta','ineptus','Nominative adjective referring to the speaker.'),
 ('XVI',4,'filia','filius','Daughter → son; Servius remains the father.'),
 ('XVI',4,'Sulpicia','Sulpicius','Masculine form of the speaker’s name.'),
 ('XVII',1,'tuae','tui','Genitive masculine agreement with pueri.'),
 ('XVII',1,'puellae','pueri','Objective genitive with cura: your girl → your boy/young man.'),
 ('XVIII',3,'stulta','stultus','Nominative adjective referring to the speaker; not agreement with iuventa.'),
 ('XIII',3,'illum','illam','Use the beloved-person reading of this ambiguous pronoun, now referring to a woman. The alternative reading refers to masculine amor and would retain illum.'),
 ('XIII',8,'meus','mea','Substantival possessive referring to the beloved: my man → my woman.'),
 ('XIII',10,'digno','digna','Ablative after cum, referring to the now female beloved.'),
 ('XIV',2,'Cerintho','Cerintha','Ablative of synthetic feminine name Cerintha, after sine.'),
 ('XVI',1,'securus','secura','Nominative adjective describing the female addressee.'),
 ('XVI',5,'illa','ille','Adopt the rival-person reading of this ambiguous pronoun and make the rival male; an alternative neuter-plural reading exists.'),
 ('XVII',1,'Cerinthe','Cerintha','Vocative of synthetic feminine name Cerintha.'),
 ('XVIII',5,'solum','solam','Accusative adjective agreeing with te, the now female beloved.'),
]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def center(v):
 m=np.asarray(v,dtype=np.float64).mean(0)
 return m/np.linalg.norm(m)
def aggregate(rows,vec,mode):
 if mode=='equal_couplet':return center(vec)
 poems=list(dict.fromkeys(r['cv_group'] for r in rows))
 return center([center(vec[[i for i,r in enumerate(rows) if r['cv_group']==p]]) for p in poems])

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--reuse',action='store_true');args=ap.parse_args()
 allrows=[json.loads(l) for l in (SOURCE/'inputs.jsonl').read_text().splitlines()]
 old=np.load(SOURCE/'embeddings.npz');assert list(old['ids'])==[r['id'] for r in allrows]
 previous=json.loads((SOURCE/'results.json').read_text())
 targetids=previous['groups']['Sulpicia']
 targetix=[i for i,r in enumerate(allrows) if r['cv_group'] in targetids]
 original=[copy.deepcopy(allrows[i]) for i in targetix]
 edited=copy.deepcopy(original)
 audit=[]
 for roman,line,before,after,reason in EDITS:
  matches=[r for r in edited if r['document_id']=='Target:'+roman and str(line) in r['source_lines']]
  assert len(matches)==1
  row=matches[0];pos=row['source_lines'].index(str(line))
  for field in ['text','model_text']:
   lines=row[field].split('\n');a,b=(before,after) if field=='text' else (before.lower(),after.lower())
   lines[pos],n=re.subn(r'\b'+a+r'\b',b,lines[pos]);assert n==1,(roman,line,field)
   row[field]='\n'.join(lines)
  audit.append({'poem':'III.'+str(13+['XIII','XIV','XV','XVI','XVII','XVIII'].index(roman)),
    'line':line,'before':before,'after':after,'reason':reason,'source':SOURCES[13+['XIII','XIV','XV','XVI','XVII','XVIII'].index(roman)]})
 for row in edited:
  row['id']+=':masculine-speaker';row['variant']='synthetic masculine speaker'
  row['original_normalized_sha256']=row['normalized_sha256']
  row['normalized_sha256']=hashlib.sha256(row['model_text'].encode()).hexdigest()
  row['training_eligible']=False
 assert len(original)==len(edited)==20
 changed=[i for i,(a,b) in enumerate(zip(original,edited)) if a['model_text']!=b['model_text']]
 assert len(changed)==13
 paired=[r for pair in zip(original,edited) for r in pair]
 (OUT/'paired_inputs.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in paired))
 (OUT/'edits.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
 spec=importlib.util.spec_from_file_location('group_analysis',SOURCE/'analyze.py')
 encoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(encoder)
 provenance={'source_embedding_sha256':sha(SOURCE/'embeddings.npz'),'encoder_script_sha256':sha(SOURCE/'analyze.py'),
  'source_model_manifest':json.loads((SOURCE/'manifest.json').read_text()),'paired_input_sha256':sha(OUT/'paired_inputs.jsonl'),
  'analysis_script_sha256':sha(__file__),'control':'Original and edited versions are adjacent within the same batch (batch size 24); each pair has identical padding length and encoder settings. Reference vectors remain unchanged.'}
 if args.reuse:
  prior=json.loads((OUT/'manifest.json').read_text())
  for k in ['source_embedding_sha256','encoder_script_sha256','paired_input_sha256']:assert prior[k]==provenance[k]
  cache=np.load(OUT/'paired_embeddings.npz');assert list(cache['ids'])==[r['id'] for r in paired]
  v=cache['embeddings'];runtime=prior['runtime']
 else:
  v,runtime=encoder.encode(paired)
  np.savez_compressed(OUT/'paired_embeddings.npz',ids=np.array([r['id'] for r in paired]),embeddings=v)
 provenance['runtime']=runtime
 (OUT/'manifest.json').write_text(json.dumps(provenance,indent=2))
 vo,ve=v[::2].astype(np.float64),v[1::2].astype(np.float64)
 unchanged=[i for i in range(20) if i not in changed]
 unchanged_error=float(np.abs(vo[unchanged]-ve[unchanged]).max())
 assert unchanged_error<1e-6,unchanged_error
 referencegroups={k:previous['groups'][k] for k in ['Garland','Tibullus','Propertius','Ovid']}
 referencegroups['Short Propertius']=['Propertius:Elegies:1.21','Propertius:Elegies:1.22','Propertius:Elegies:2.11']
 results={}
 for mode in ['equal_couplet','equal_poem']:
  co=aggregate(original,vo,mode);ce=aggregate(edited,ve,mode)
  archived=aggregate(original,old['embeddings'][targetix],mode)
  comparisons={}
  for label,pp in referencegroups.items():
   ix=[i for i,r in enumerate(allrows) if r['cv_group'] in pp]
   ref=aggregate([allrows[i] for i in ix],old['embeddings'][ix],mode)
   comparisons[label]={'original':float(co@ref),'masculine':float(ce@ref),'change':float((ce-co)@ref),
     'archived_original':float(archived@ref),'original_rerun_shift':float((co-archived)@ref)}
  results[mode]={'original_vs_masculine':float(co@ce),'comparisons':comparisons,
   'original_rerun_vs_archived_cosine':float(co@archived),
   'change_vector_norm':float(np.linalg.norm(ce-co)),
   'angular_change_degrees':float(np.degrees(np.arccos(np.clip(co@ce,-1,1))))}
 perpoem={}
 for pp in targetids:
  ix=[i for i,r in enumerate(original) if r['cv_group']==pp]
  perpoem[pp]={'couplets':len(ix),'original_vs_masculine':float(center(vo[ix])@center(ve[ix]))}
 result={'metrics':results,'per_poem':perpoem,'edits':audit,'counts':{'poems':6,'lines':40,'couplets':20,'edited_couplets':len(changed),'edited_words':len(audit)},
   'unchanged_pair_max_absolute_error':unchanged_error,'reference_groups':referencegroups}
 (OUT/'results.json').write_text(json.dumps(result,indent=2))
 draw(results)
 render(result,original,edited)
 print(json.dumps(results,indent=2));print('Unchanged-pair maximum error:',unchanged_error)

def draw(results):
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
 fig,axes=plt.subplots(1,2,figsize=(12,4.8))
 colors=['#3b6b91','#bd522d']
 for ax,(mode,title) in zip(axes, [('equal_couplet','Equal couplet weights'),('equal_poem','Equal poem weights')]):
  cc=results[mode]['comparisons']
  for i,(g,x) in enumerate(cc.items()):
   ax.plot([x['original'],x['masculine']],[i,i],color='#8a9aa7',lw=3)
   ax.scatter(x['original'],i,s=65,color=colors[0],label='Original' if i==0 else None,zorder=3)
   ax.scatter(x['masculine'],i,s=65,color=colors[1],marker='D',label='Masculine speaker' if i==0 else None,zorder=3)
  ax.set(yticks=range(len(cc)),yticklabels=list(cc),xlabel='Cosine similarity to reference average',title=title)
  ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.legend(fontsize=9,loc='lower right')
 fig.suptitle('Male speaker, female beloved, male rival',fontsize=17,fontweight='bold',x=.04,ha='left')
 fig.text(.04,.02,'Same frozen LatinBERT; eighteen word substitutions across six poems. Cosine is not an authorship probability.',fontsize=10,color='#475569')
 fig.tight_layout(rect=[0,.06,1,.94])
 for ext in ['png','svg']:fig.savefig(OUT/f'comparison.{ext}',dpi=180,bbox_inches='tight')
 plt.close(fig)

def render(result,original,edited):
 metrics=result['metrics'];main=metrics['equal_couplet'];comp=main['comparisons']
 tab='<table><tr><th>Reference average</th><th>Original</th><th>Masculine speaker</th><th>Change</th></tr>'+''.join(f'<tr><td>{g}</td><td>{x["original"]:.6f}</td><td>{x["masculine"]:.6f}</td><td>{x["change"]:+.6f}</td></tr>' for g,x in comp.items())+'</table>'
 edits='<table><tr><th>Poem / line</th><th>Before</th><th>After</th><th>Reason</th></tr>'+''.join(f'<tr><td>{e["poem"]}.{e["line"]}</td><td>{e["before"]}</td><td>{e["after"]}</td><td>{e["reason"]}</td></tr>' for e in result['edits'])+'</table>'
 policy='''This is a synthetic reversal of the erotic roles: Sulpicia becomes Sulpicius, Cerinthus becomes Cerintha, and the female rival becomes male. Deities and relatives retain their identities. Actions, images, word order, and line breaks are preserved, including the rival’s toga and wool basket. The counterfactual necessarily changes gender content and the cultural implications of those images; it does not recreate the social experience of a historical male poet. Puer is the masculine lexical counterpart used for puella, with its own associations of youth and erotic status. No claim is made that the revised verses preserve metre; no metrical repair or stylistic rewriting was attempted.'''
 retained='''Fervida cura and maxima causa remain feminine because of their grammatical nouns, not the speaker’s sex. Pia agrees with cura; tota with iuventa; exorata with Cytherea. Scortum and its adjective pressum remain neuter even with a male rival. We interpret illum in III.13 as the beloved (changed to illam), rather than masculine amor, and illa in III.16 as the rival (changed to ille), rather than neuter plural. These are explicit choices between possible readings, not corrections to the original. The corpus’s tuo in III.15.2 is retained despite alternative readings in other editions. Changes include necessary adjectives, participles, and pronouns as well as nouns.'''
 method='''We reuse the original frozen LatinBERT encoder: equal-word pooling of the last hidden layer, unit couplet vectors, no fine-tuning or trained head. Original and edited couplets are interleaved in the same batches so each pair has the same padding length. Reference vectors come unchanged from the previous corpus analysis. The primary average gives every couplet equal weight; the secondary average gives every normalized poem vector equal weight. Reported before/after differences use the matched rerun of the original. Archived-original similarities and numerical rerun shifts are recorded in results.json.'''
 caveat='''A movement toward an elegist’s average would show sensitivity to these particular substitutions, not that the remaining distance is stylistic or that gender explains authorship. The intervention changes vocabulary, grammatical endings, tokenization, and possibly metre together. An unchanged or small effect cannot rule out broader gendered perspective encoded in situations, syntax, or relationships.'''
 full=[]
 for pp in dict.fromkeys(r['document_id'] for r in original):
  a='\n'.join(r['text'] for r in original if r['document_id']==pp)
  b='\n'.join(r['text'] for r in edited if r['document_id']==pp)
  full.append(f'<h3>{pp}</h3><div class="parallel"><section><h4>Original</h4><pre>{html.escape(a)}</pre></section><section><h4>Synthetic masculine speaker</h4><pre>{html.escape(b)}</pre></section></div>')
 (OUT/'edited_poems.txt').write_text('\n\n'.join(pp+' — SYNTHETIC MASCULINE SPEAKER\n'+'\n'.join(r['text'] for r in edited if r['document_id']==pp) for pp in dict.fromkeys(r['document_id'] for r in edited))+'\n')
 source_links=' · '.join(f'<a href="{u}">III.{n}</a>' for n,u in SOURCES.items())
 body=f'''<h1>Sulpicius, Cerintha, and a male rival</h1><p><strong>Result:</strong> reversing the three erotic roles slightly lowers similarity to the Garland and every known-author reference. This direction holds under equal-couplet and equal-poem weighting. The edited average remains very close to the original; this particular manipulation does not explain away its separation from the reference averages.</p><p>Eighteen word substitutions; six poems; 40 lines. Frozen LatinBERT, without new training.</p><p><strong>Cosine between original and edited group averages: {main['original_vs_masculine']:.6f}</strong> (equal-poem weighting: {metrics['equal_poem']['original_vs_masculine']:.6f}).</p>{tab}<img src="comparison.png" alt="Original versus masculine-speaker similarities"><h2>Edit policy</h2><p>{policy}</p><p>{retained}</p>{edits}<p>Grammar cross-checks: Dickinson College Commentaries, notes by William Turpin and Ashley Roman Francese: {source_links}. The archived project text, rather than a different edition, remains the base text.</p><h2>Method and limits</h2><p>{method}</p><p>{caveat}</p><p>Unedited couplets have maximum original/edit coordinate discrepancy {result['unchanged_pair_max_absolute_error']:.3g}. References include all previously usable elegy: Tibullus I–II, Propertius, six Ovid works, the Garland, and the three short Propertius poems. Previous exclusions remain unchanged.</p><h2>Every original and edited line</h2>{''.join(full)}<h2>Inspect and reproduce</h2><p><a href="results.json">Full results</a> · <a href="edits.json">Edit audit</a> · <a href="edited_poems.txt">Edited Latin</a> · <a href="paired_inputs.jsonl">Exact inputs</a> · <a href="paired_embeddings.npz">Vectors</a> · <a href="manifest.json">Provenance</a> · <a href="analyze.py">Code</a></p><pre>work/venv/bin/python outputs/sulpicia-masculine-speaker/analyze.py --reuse</pre>'''
 css='body{max-width:1150px;margin:40px auto;padding:0 22px;font:16px/1.6 system-ui;color:#172b3a}h1{font-size:34px}h2{margin-top:35px}table{width:100%;border-collapse:collapse}td,th{padding:9px;text-align:left;border-bottom:1px solid #ddd}th{background:#edf4f7}img{width:100%}.parallel{display:grid;grid-template-columns:1fr 1fr;gap:24px}pre{font-size:13px;white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f8;padding:14px}a{color:#17658a}@media(max-width:800px){.parallel{grid-template-columns:1fr}}'
 (OUT/'report.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Sulpicia masculine-speaker experiment</title><style>'+css+'</style><main>'+body+'</main></html>')
 (OUT/'README.md').write_text('# Sulpicia masculine-speaker experiment\n\n'+policy+'\n\n'+method+'\n\n'+caveat+'\n\nOpen report.html for all results, all changes, parallel original/edited Latin and citations.\n')

if __name__=='__main__':main()
