"""One locked outer evaluation; no adapters or training decisions modified here."""
from model_utils import *
from prepare import fold_rows,eligible_love,WORK
from peft import PeftModel
from embed import encode_rows

def score(z,blocks,anchor,tolerance):
    sim=z@z.T;poems=collections.defaultdict(list);skipped=0
    for i,a in enumerate(blocks):
        if a['author']!=anchor:continue
        candidates=[j for j,b in enumerate(blocks) if b['cv_group']!=a['cv_group'] and b['meter']==a['meter'] and abs(b['words']-a['words'])<=tolerance]
        y=[int(blocks[j]['author']==anchor) for j in candidates]
        if len(set(y))!=2:skipped+=1;continue
        counts=collections.Counter((label,blocks[j]['cv_group']) for label,j in zip(y,candidates))
        weights=[1/counts[(label,blocks[j]['cv_group'])] for label,j in zip(y,candidates)]
        poems[a['cv_group']].append(float(roc_auc_score(y,sim[i,candidates],sample_weight=weights)))
    per={g:{'auc':float(np.mean(v)),'queries':len(v)} for g,v in poems.items()}
    return {'auc':float(np.mean([v['auc'] for v in per.values()])) if per else None,'poems':per,'anchor_poems':len(per),'anchor_queries':sum(len(v) for v in poems.values()),'skipped_queries':skipped}

def make_block(rs):
    assert len({r['cv_group'] for r in rs})==1 and len({r['document_id'] for r in rs})==1
    return {'ids':[r['id'] for r in rs],'cv_group':rs[0]['cv_group'],'author':rs[0]['author'],'meter':rs[0]['meter'],
            'work':rs[0]['work'],'words':sum(len(r['model_text'].split()) for r in rs)}

def build_design(held):
    _,splits=fold_rows(held)
    eligible=[r for s in ['known_author_test','unknown_author_test'] for r in splits[s] if eligible_love(r)]
    groups=collections.defaultdict(list)
    for r in eligible:groups[r['cv_group']].append(r)
    rng=random.Random(60119);primary=[];lengths={str(k):[] for k in [1,2,3]}
    for group in sorted(groups):
        rows=sorted(groups[group],key=lambda r:r['id'])
        primary +=[make_block([r]) for r in rng.sample(rows,min(4,len(rows)))]
        # Construct non-overlapping three-couplet blocks in contiguous source text.
        docs=collections.defaultdict(list)
        for r in rows:docs[r['document_id']].append(r)
        chunks=[]
        for doc,rr in sorted(docs.items()):
            rr=sorted(rr,key=lambda r:r['line_offsets'][0]);run=[]
            for r in rr:
                if run and (r['line_offsets'][0]!=run[-1]['line_offsets'][-1]+1 or int(r['source_lines'][0])!=int(run[-1]['source_lines'][-1])+1):
                    chunks +=[run[i:i+3] for i in range(0,len(run)-2,3)];run=[]
                run.append(r)
            chunks +=[run[i:i+3] for i in range(0,len(run)-2,3)]
        selected=rng.sample(chunks,min(4,len(chunks)))
        for chunk in selected:
            for k in [1,2,3]:lengths[str(k)].append(make_block(chunk[:k]))
    ids=sorted({i for b in primary+sum(lengths.values(),[]) for i in b['ids']})
    return {'held_author':held,'primary_single_couplet':primary,'matched_length_blocks':lengths,'embedding_ids':ids,
        'length_note':'Same source starts and eligible poems for 1, 2, 3 couplets; larger blocks are non-overlapping, shorter blocks are prefixes. Excludes poems without three consecutive eligible couplets.',
        'counts':{'primary_blocks':len(primary),'primary_poems_by_author':dict(collections.Counter(b['author'] for b in {b['cv_group']:b for b in primary}.values())),
                  'length_blocks_each':len(lengths['3']),'length_poems_by_author':dict(collections.Counter(b['author'] for b in {b['cv_group']:b for b in lengths['3']}.values()))}}

def aggregate(z,ids,blocks):
    lookup={x:i for i,x in enumerate(ids)}
    result=np.stack([z[[lookup[x] for x in b['ids']]].mean(0) for b in blocks])
    return result/np.maximum(np.linalg.norm(result,axis=1,keepdims=True),1e-12)

def measure(z,ids,design):
    held=design['held_author'];b=design['primary_single_couplet'];zz=aggregate(z,ids,b)
    primary=score(zz,b,held,2)
    negative={}
    for author in sorted({r['author'] for r in b}-{held}):
        idx=[i for i,r in enumerate(b) if r['author'] in (held,author)]
        negative[author]=score(zz[idx],[b[i] for i in idx],held,2)
    lengths={}
    for k,b in design['matched_length_blocks'].items():lengths[k]=score(aggregate(z,ids,b),b,held,2*int(k))
    return {'primary':primary,'by_negative_author':negative,'matched_length':lengths}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--design-only',action='store_true');args=ap.parse_args()
    plan=json.loads((P/'experiment_plan.json').read_text());torch.set_num_threads(2)
    if args.design_only:
        designs={h:build_design(h) for h in plan['folds']}
        assert not (P/'test_design.json').exists()
        dump(P/'test_design.json',designs)
        print('DESIGNS',json.dumps({h:d['counts'] for h,d in designs.items()}));return
    assert (P/'selection_locked.json').exists(),'Finish all training before outer evaluation'
    assert not (P/'test_results.json').exists(),'Refusing to overwrite outer evaluation'
    lock=json.loads((P/'selection_locked.json').read_text());assert len(lock['runs'])==18
    manifests={name:json.loads((P/'runs'/name/'manifest.json').read_text()) for name in lock['runs']}
    for name,m in manifests.items():
        assert m['status']=='complete' and m['completed_updates']==900 and m['base_unchanged']
        assert digest(P/'runs'/name/'adapter/adapter_model.safetensors')==lock['runs'][name]
    for held in plan['folds']:
        for seed in plan['seeds']:
            assert manifests[f'{held.lower()}_control_{seed}']['initial_adapter_sha256']==manifests[f'{held.lower()}_topic_controlled_{seed}']['initial_adapter_sha256']
    designs=json.loads((P/'test_design.json').read_text());corpus={r['id']:r for r in loadrows(C/'training_pool.jsonl')}
    ids=sorted({x for d in designs.values() for x in d['embedding_ids']});rows=[corpus[x] for x in ids];lookup={x:i for i,x in enumerate(ids)}
    e=Encoder('intermediate')
    with e.model.disable_adapter():base=e.embeddings(rows)
    base_scores={h:measure(base,ids,d) for h,d in designs.items()};np.savez_compressed(P/'base_test_embeddings.npz',ids=np.array(ids),vectors=base)
    results={};verification={};start=time.time()
    for name,m in manifests.items():
        held=m['held_author'];d=designs[held];test=[corpus[x] for x in d['embedding_ids']]
        base_model=e.model.unload();e.model=PeftModel.from_pretrained(base_model,str(P/'runs'/name/'adapter'),is_trainable=False).to(e.device).eval()
        z=e.embeddings(test)
        assert np.isfinite(z).all() and np.max(abs(np.linalg.norm(z,axis=1)-1))<1e-5
        results[name]=measure(z,d['embedding_ids'],d)
        np.savez_compressed(P/'runs'/name/'test_embeddings.npz',ids=np.array(d['embedding_ids']),vectors=z)
        independent=encode_rows(test[:24],e.tok,e.model,e.device,batch_size=24)
        error=float(np.max(abs(independent-z[:24])));assert error<1e-6
        # Reload must reproduce the recorded development score; excludes held-out author.
        probeids=json.loads((P/'probe_designs.json').read_text())[held]['validation_probe_ids']
        vr=[corpus[x] for x in probeids];newdev=query_score(e.embeddings(vr),vr,list(range(len(vr))))['auc']
        saved=json.loads((P/'runs'/name/'development_history.json').read_text())[-1]['validation']['auc']
        dev_error=abs(newdev-saved);assert dev_error<1e-6
        verification[name]={'inference_max_abs_error':error,'development_reload_auc_error':dev_error}
        dump(P/'evaluation_progress.json',{'completed':len(results),'total':18,'last_run':name,'seconds':time.time()-start})
        print('EVALUATED',name,results[name]['primary']['auc'],flush=True)
    summary={}
    for held in plan['folds']:
        vals={method:[results[f'{held.lower()}_{method}_{seed}']['primary']['auc'] for seed in plan['seeds']] for method in plan['samplers']}
        summary[held]={'base_auc':base_scores[held]['primary']['auc'],
            **{method:{'mean':float(np.mean(v)),'seed_scores':v,'min':min(v),'max':max(v)} for method,v in vals.items()},
            'paired_deltas':[b-a for a,b in zip(vals['control'],vals['topic_controlled'])]}
    macro={'base_auc':float(np.mean([v['base_auc'] for v in summary.values()]))}
    for method in plan['samplers']:
        seed_scores=[float(np.mean([summary[h][method]['seed_scores'][i] for h in plan['folds']])) for i in range(3)]
        macro[method]={'mean':float(np.mean(seed_scores)),'seed_scores':seed_scores}
    macro['paired_delta']=macro['topic_controlled']['mean']-macro['control']['mean']
    dump(P/'test_results.json',{'base':base_scores,'runs':results,'summary':summary,'macro':macro,
        'caveat':'Exploratory; three correlated author folds, three optimization seeds, fixed shared reference poems. No independent confidence claim; no attribution probability.'})
    dump(P/'verification.json',{'all_runs':verification,'paired_initializations_identical':True,'all_base_weights_unchanged':True,
        'same_budget_all_runs':900,'test_evaluation_after_global_lock':True,'finite_unit_vectors':True,'book_III_excluded':True})
    print('SUMMARY',json.dumps({'folds':summary,'macro':macro}),flush=True)

if __name__=='__main__':main()
