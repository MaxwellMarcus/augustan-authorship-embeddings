"""Validate provenance, pair construction, exclusions and split isolation."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json
P=Path(__file__).resolve().parent
def read(name):return [json.loads(x) for x in (P/name).read_text().splitlines()]
docs=read('documents.jsonl');pairs=read('line_pairs.jsonl');train=read('training_pool.jsonl');bydoc={x['id']:x for x in docs}
assert len(bydoc)==len(docs)
manifest=json.loads((P/'source_manifest.json').read_text())
for s in manifest:assert hashlib.sha256((P/s['file']).read_bytes()).hexdigest()==s['sha256'],s['file']
assert {p['id'] for p in train}=={p['id'] for p in pairs if p['training_eligible']}
assert len({p['normalized_sha256'] for p in train})==len(train)
assert len({p['id'] for p in pairs})==len(pairs)
for p in pairs:
 d=bydoc[p['document_id']];i,j=p['line_offsets'];assert j==i+1
 assert p['text']=='\n'.join(d['lines'][k]['text'] for k in [i,j])
 assert p['source_lines']==[d['lines'][k]['source_line'] for k in [i,j]]
 assert len(p['model_text'].split('\n'))==2
 assert int(p['source_lines'][1])==int(p['source_lines'][0])+1
 assert p['cv_group']==d['cv_group']
 if p['training_eligible']:
  assert p['partition']=='training_pool' and not p['quality_flags']
  assert p['author'] in ['Tibullus','Propertius','Ovid','Virgil','Horace']
  assert p['meter'] in ['elegiac','hexameter']
  assert p['work'] not in ['Fasti','Tristia','Ex Ponto']
  assert int(p['source_lines'][0])%2==1
assert sum(d['author']=='Tibullus' for d in docs)==16
assert sum(d['partition']=='target_only' for d in docs)==21
assert not any('Tibullus:Elegies:3.' in d['id'] for d in docs)
assert all(p['partition']!='training_pool' for p in pairs if p['author'] in ['Grattius','Gallus','Unknown'])
source_targets=json.loads((P/'sources/target_poems.json').read_text())
for t in source_targets:assert [x['text'] for x in bydoc['Target:'+t['id']]['lines']]==t['lines']
for a in ['Tibullus','Propertius','Ovid']:
 fold=read(f'fold_without_{a.lower()}.jsonl');assert {x['pair_id'] for x in fold}=={x['id'] for x in train}
 gs=defaultdict(set)
 for x in fold:
  gs[x['cv_group']].add(x['split'])
  if x['author']==a:assert x['split']=='unknown_author_test'
  else:assert x['split']!='unknown_author_test'
 assert all(len(v)==1 for v in gs.values())
report=dict(status='passed',source_hashes_verified=len(manifest),documents=len(docs),pairs=len(pairs),training_pairs=len(train),checks=['Unique document and pair identifiers','Source SHA-256 matches','Every pair reconstructs from adjacent source records','No gaps crossed in numeric pair labels','Odd/even phase for eligible pairs','No duplicate normalized training pairs','No target or disputed author labels in training','Entire held-out authors absent from training and validation','Whole poem groups remain in one split','21 original target texts preserved','Source files with demonstrated lineation defects withheld'],limits=['Not a complete philological collation','No model training/evaluation yet','Some archive-only lines and fragment attributions remain provisional'])
(P/'validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
