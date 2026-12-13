"""Prepare deterministic, document-grouped evaluation folds. Does not train a model."""
from pathlib import Path
from collections import defaultdict,Counter
import hashlib,json
P=Path(__file__).resolve().parent
rows=[json.loads(x) for x in (P/'training_pool.jsonl').read_text().splitlines()]
by_author=defaultdict(set)
for r in rows:by_author[r['author']].add(r['cv_group'])
def rank(s):return hashlib.sha256(('augustan-v1-20261117:'+s).encode()).hexdigest()
folds={}
for held in ['Tibullus','Propertius','Ovid']:
 assignments={};summary=Counter()
 for a,groups in by_author.items():
  groups=sorted(groups,key=rank);n=len(groups);nv=max(1,round(n*.15));nt=max(1,round(n*.15))
  for i,g in enumerate(groups):
   assignments[g]='unknown_author_test' if a==held else 'validation' if i<nv else 'known_author_test' if i<nv+nt else 'train'
 data=[]
 for r in rows:
  split=assignments[r['cv_group']];summary[split]+=1;data.append(dict(pair_id=r['id'],cv_group=r['cv_group'],author=r['author'],meter=r['meter'],split=split))
 (P/f'fold_without_{held.lower()}.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in data))
 assert not any(x['author']==held and x['split'] in ['train','validation'] for x in data)
 assert all(len(set(x['split'] for x in data if x['cv_group']==g))==1 for g in assignments)
 folds[held]=dict(summary)
(P/'evaluation_plan.json').write_text(json.dumps(dict(folds=folds,status='splits prepared; no fine-tuning or evaluation run',primary_metric='same-author ranking/verification on elegiac pairs from different poems, compared with same-meter different-author pairs',primary_targets=['Tibullus','Propertius','Ovid'],permanent_unseen_control='Grattius; evaluate only against hexameter references; one-work/topic confound remains',threshold_policy='No rejection threshold yet. Do not calibrate on outer held-out author or anonymous/target outcomes. With only three substantial elegists, fully independent same-meter unknown-author threshold validation is limited.',training_sampling='Uniform author sampling within meter; positives from different poem groups; negatives within same meter and similar token count. Group-balanced evaluation, not pair-weighted accuracy.',unknown_clustering='Score whether different poems of the unseen author cluster together and apart from known authors; no forced known-author assignment.',pretraining_caveat='Unseen means withheld from supervised fine-tuning, not proven absent from LatinBERT pretraining.'),indent=2)+'\n')
print(json.dumps(folds,indent=2))
