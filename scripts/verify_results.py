"""Validate the published numerical evidence without downloading or running a model."""
from pathlib import Path
import ast,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def read(folder,name='results.json'):
    return json.loads((ROOT/'outputs'/folder/name).read_text())
for p in ROOT.rglob('*.py'):
    if not any(x in p.parts for x in ['.venv','work','.git']):ast.parse(p.read_text(),filename=str(p.relative_to(ROOT)))
base=read('sulpicia-group-averages');p=ROOT/'outputs/sulpicia-group-averages'
rows=[json.loads(l) for l in (p/'inputs.jsonl').read_text().splitlines()]
z=np.load(p/'embeddings.npz',allow_pickle=False)
assert list(z['ids'])==[r['id'] for r in rows]
assert np.isfinite(z['embeddings']).all()
def center(x):
    v=np.asarray(x,dtype=float).mean(0);return v/np.linalg.norm(v)
c=[]
for label in base['labels']:
    ids=set(base['groups'][label]);ix=[i for i,r in enumerate(rows) if r['cv_group'] in ids]
    c.append(center(z['embeddings'][ix]))
c=np.stack(c);delta=float(np.abs(c@c.T-np.array(base['cosine'])).max());assert delta<2e-6
for folder in ['anonymous-elegy-comparison','sulpicia-short-propertius','sulpicia-masculine-speaker','sulpicia-synthetic-short-poems']:
    assert read(folder)
transfer=read('latinbert-topic-transfer','test_results.json')['macro'];classifier=read('latinbert-author-classifier','test_results.json')['macro']
assert round(transfer['base_auc'],3)==.530
assert round(transfer['topic_controlled']['mean'],3)==.543
assert round(classifier['known_accuracy']*100,1)==81.4
assert round(classifier['novelty_auc'],3)==.562
assert (ROOT/'reports/averaging-tests.pdf').read_bytes().startswith(b'%PDF')
assert len(list((ROOT/'outputs/sulpicia-averaging-summary/figures').glob('*.png')))==8
print(f'PASS: Python syntax; embedding IDs and finite values; centroid agreement (max delta {delta:.2g}); README result values; eight charts and PDF.')
