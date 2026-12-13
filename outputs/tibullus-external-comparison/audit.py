"""Check corpus exclusions, grouping, finite arrays, labels and stored metrics."""
from pathlib import Path
from collections import defaultdict
import json,hashlib
import numpy as np
from benchmark import build_samples,make_folds,sample_weights

OUT=Path(__file__).resolve().parent

def main():
    docs=json.loads((OUT/'annotated_corpus.json').read_text())
    blocks=json.loads((OUT/'blocks.json').read_text())
    zz=np.load(OUT/'block_embeddings.npz');z={k:zz[k] for k in zz.files}
    assert len(docs)==324 and len([d for d in docs if d['split']=='target'])==21
    assert all(d['book'] in ['1','2'] for d in docs if d['author']=='Tibullus')
    assert not any(d['work']=='Amores' and d['reference']=='3.5' for d in docs)
    assert all(d['split']=='transfer' for d in docs if d['work']=='Tristia')
    assert all(np.isfinite(v).all() and len(v)==len(blocks) for v in z.values())
    assert all(len({t['source_line'] for t in b['tokens']})==b['end']-b['start'] for b in blocks)
    duplicates=[];counts=[]
    for length in [4,8,16,32]:
        rows=[r for r in build_samples(docs,blocks,z,length) if r['split']=='main']
        folds=make_folds(rows);w=sample_weights(rows)
        totals=[sum(v for r,v in zip(rows,w) if r['author']==a) for a in sorted({r['author'] for r in rows})]
        assert np.allclose(totals,totals[0])
        texts=defaultdict(list)
        for r in rows:texts[r['text']].append(r)
        for rs in texts.values():
            if len({folds[r['group']] for r in rs})>1:duplicates.append({'length':length,'samples':[r['id'] for r in rs]})
        for fold in range(5):
            train={r['group'] for r in rows if folds[r['group']]!=fold}
            test={r['group'] for r in rows if folds[r['group']]==fold}
            assert not train&test
        counts.append({'length':length,'passages':len(rows),'groups':len(folds)})
    assert not duplicates,duplicates
    bench=json.loads((OUT/'benchmark_results.json').read_text())
    assert len(bench)==144
    predictions=json.loads((OUT/'target_predictions.json').read_text())
    for p in predictions:
        assert p['closest'] in p['scores'] and p['runner_up'] in p['scores']
        assert np.isclose(p['scores'][p['closest']],max(p['scores'].values()))
    assert len(json.loads((OUT/'book_work_holdout.json').read_text()))==36
    assert len(json.loads((OUT/'verification_results.json').read_text()))==54
    checks={'source_sections':len(docs),'reference_main_groups':237,'target_poems':21,'benchmarks':len(bench),
        'target_comparisons':len(predictions),'group_weight_balance':True,'train_test_group_overlap':False,
        'exact_cross_fold_duplicate_passages':duplicates,'all_arrays_finite':True,'exclusions_passed':True,
        'main_sample_counts':counts}
    checks['sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.suffix in ['.py','.npz']}
    (OUT/'validation.json').write_text(json.dumps(checks,indent=2))
    print(json.dumps({k:v for k,v in checks.items() if k!='sha256'},indent=2))

if __name__=='__main__':main()
