"""Retrieve concrete passages; similarity is descriptive, not an authorship probability."""
from pathlib import Path
from collections import defaultdict
import csv,json
import numpy as np
from sklearn.preprocessing import normalize
from benchmark import Model,build_samples,make_sample

OUT=Path(__file__).resolve().parent

def main():
    docs=json.loads((OUT/'annotated_corpus.json').read_text())
    blocks=json.loads((OUT/'blocks.json').read_text())
    zz=np.load(OUT/'block_embeddings.npz');z={k:zz[k] for k in zz.files}
    results=[]
    for length in [4,8,16]:
        samples=build_samples(docs,blocks,z,length)
        main=[r for r in samples if r['split']=='main']
        model=Model('bert_function_centroid').fit(main)
        vectors=normalize(np.stack([r['emb']['function'] for r in samples])-model.mean)
        for di,d in enumerate(docs):
            if d['split']!='target':continue
            chosen=max(l for l in [4,8,16] if l<=d['source_total_verses'])
            if length!=chosen:continue
            bi=[i for i,b in enumerate(blocks) if b['doc']==di]
            tt=[t for s in d['segments'] for t in s['tokens']]
            query=make_sample(d,di,tt,bi,z,d['id'],d['source_total_verses'])
            q=normalize((query['emb']['function']-model.mean).reshape(1,-1))[0]
            similarity=vectors@q
            for pool in ['same_meter_main','all_five_main','ovid_tristia_transfer']:
                indices=[i for i,r in enumerate(samples) if
                    (r['split']=='transfer' if pool=='ovid_tristia_transfer' else
                     r['split']=='main' and (pool=='all_five_main' or r['meter']==d['meter']))]
                if pool=='ovid_tristia_transfer' and d['meter']!='elegiac':continue
                # Top three different source poems per author, not repeated windows of one poem.
                counts=defaultdict(int);seen=set()
                for ix in sorted(indices,key=lambda i:-similarity[i]):
                    r=samples[ix]
                    if r['group'] in seen or counts[r['author']]>=3:continue
                    seen.add(r['group']);counts[r['author']]+=1
                    db=docs[r['doc']];bb=[blocks[i] for i in r['blocks']]
                    text=[line for b in bb for line in db['segments'][b['segment']]['lines'][b['start']:b['end']]]
                    numbers=[n for b in bb for n in b['source_lines']]
                    results.append({'poem':d['reference'],'pool':pool,'author':r['author'],
                        'rank_within_author':counts[r['author']],'reference_length':length,
                        'reference_poem':db['id'],'line_start':numbers[0],'line_end':numbers[-1],
                        'cosine':float(similarity[ix]),'source_url':db['source_url'],'lines':text})
    (OUT/'nearest_passages.json').write_text(json.dumps(results,indent=2,ensure_ascii=False))
    with (OUT/'nearest_passages.csv').open('w') as f:
        keys=[k for k in results[0] if k!='lines']+['excerpt']
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        w.writerows({**{k:v for k,v in r.items() if k!='lines'},'excerpt':' / '.join(r['lines'])} for r in results)
    print('Retrieved',len(results),'passages')

if __name__=='__main__':main()
