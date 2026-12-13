"""Compare complete short Propertius poems with Sulpicia; reuse frozen embeddings."""
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / 'sulpicia-group-averages'
rows = [json.loads(l) for l in (SOURCE/'inputs.jsonl').read_text().splitlines()]
cache = np.load(SOURCE/'embeddings.npz')
assert list(cache['ids']) == [r['id'] for r in rows]
vectors = cache['embeddings'].astype(np.float64)
short = ['Propertius:Elegies:1.21', 'Propertius:Elegies:1.22', 'Propertius:Elegies:2.11']
previous = json.loads((SOURCE/'results.json').read_text())
groups = {
    'Sulpicia': previous['groups']['Sulpicia'],
    'Short Propertius': short,
    'Remaining Propertius': [p for p in previous['groups']['Propertius'] if p not in short],
    'Garland': previous['groups']['Garland'],
}
assert not set(short) & set(groups['Remaining Propertius'])
by_poem = {p: [i for i,r in enumerate(rows) if r['cv_group']==p] for pp in groups.values() for p in pp}
assert [len(by_poem[p]) for p in short] == [5,5,3]

def center(v):
    m = np.mean(v, axis=0)
    return m / np.linalg.norm(m)

labels = list(groups)
matrices = {}
for weighting in ['equal_couplet', 'equal_poem']:
    centroids = []
    for pp in groups.values():
        if weighting == 'equal_couplet':
            centroids.append(center(vectors[[i for p in pp for i in by_poem[p]]]))
        else:
            centroids.append(center([center(vectors[by_poem[p]]) for p in pp]))
    c = np.stack(centroids)
    similarity = c @ c.T
    assert np.isfinite(similarity).all() and np.allclose(np.diag(similarity),1)
    matrices[weighting] = similarity.tolist()

result = {
    'labels': labels, 'groups': groups,
    'counts': {g:{'poems':len(pp),'usable_couplets':sum(len(by_poem[p]) for p in pp)} for g,pp in groups.items()},
    'cosine':matrices,
    'source_embedding_sha256': hashlib.sha256((SOURCE/'embeddings.npz').read_bytes()).hexdigest(),
    'encoder_manifest': json.loads((SOURCE/'manifest.json').read_text()),
    'method':'Reuse frozen LatinBERT unit couplet embeddings. Equal-couplet: normalize their group mean. Equal-poem: normalize each poem mean, then normalize the mean of these unit poem vectors. Float64 aggregation. No training or new encoding.',
    'limitations':'The short Propertius group has only three poems (26 lines), versus six Sulpicia poems (40 lines). Topics and text quantity remain unmatched. Cosine is not an authorship probability. The remaining Propertius reference excludes the three short poems.'
}
(OUT/'results.json').write_text(json.dumps(result,indent=2))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
fig, ax = plt.subplots(figsize=(8.2,6.8))
matrix = np.array(matrices['equal_couplet'])
names = ['Sulpicia\nIII.13–18','Short Propertius\nI.21, I.22, II.11','Remaining\nPropertius','Garland\nIII.8–12']
lower = np.floor(matrix.min()*100)/100
im = ax.imshow(matrix,cmap='YlGnBu',vmin=lower,vmax=1)
ax.set(xticks=range(4),yticks=range(4),xticklabels=names,yticklabels=names)
for i in range(4):
    for j in range(4):
        ax.text(j,i,f'{matrix[i,j]:.4f}',ha='center',va='center',fontsize=13,
            color='white' if matrix[i,j] > lower+.65*(1-lower) else '#172b3a')
ax.set_title('Sulpicia and complete short Propertius poems',fontsize=16,fontweight='bold',pad=22,loc='left')
fig.colorbar(im,ax=ax,shrink=.7,label='Cosine similarity · expanded color scale')
fig.text(.12,.02,'Frozen LatinBERT • equal couplet weights\nThe remaining Propertius average excludes all three short poems.',fontsize=10,color='#475569')
fig.tight_layout(rect=[0,.07,1,1])
fig.savefig(OUT/'comparison.png',dpi=180,bbox_inches='tight')
fig.savefig(OUT/'comparison.svg',bbox_inches='tight')
plt.close(fig)
lines = ['# Sulpicia and short Propertius poems','',result['method'],'',result['limitations'],'',
    '| Comparison | Equal couplet | Equal poem |','|---|---:|---:|']
for a,b in [(0,1),(0,2),(1,2),(0,3),(1,3)]:
    lines.append(f'| {labels[a]} vs {labels[b]} | {matrices["equal_couplet"][a][b]:.6f} | {matrices["equal_poem"][a][b]:.6f} |')
lines += ['', '![Cosine comparison](comparison.png)', '', 'Exact inputs and vectors are in ../sulpicia-group-averages/. Group membership, counts, and provenance are in results.json.']
(OUT/'README.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({'counts':result['counts'],'cosine':matrices},indent=2))
