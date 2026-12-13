"""Frozen-feature author transfer experiment. Execute prepare, cache, train, evaluate in order."""
import sys,os
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'support'))
os.environ['HF_HUB_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
import argparse,collections,json,random,time,math,gc,hashlib
import numpy as np
import torch
from safetensors.torch import save_file,load_file
from transformers import AutoModel,PreTrainedTokenizerFast
from model_utils import dump,digest,loadrows,query_score,loss_fn,C,BASE,ROOT
from prepare import fold_rows
from evaluate import measure
from embed import encode_rows
from head import AuthorshipHead,transform
WORK=ROOT/'work/latinbert-frozen-head';OLD=ROOT/'outputs/latinbert-topic-transfer'
FOLDS=['Propertius','Tibullus','Ovid'];SEEDS=[20261120,20261121,20261122]

def prepare():
    assert not (P/'experiment_plan.json').exists()
    plan={'folds':FOLDS,'seeds':SEEDS,'runs':9,
      'architecture':'normalize(x + Linear256to768(Dropout0.2(GELU(Linear768to256(LayerNorm(x)))))); no LayerNorm affine parameters; final Linear zero initialized',
      'base':'Unmodified LatinBERT, eval mode, all requires_grad False; equal-word mean of last hidden states, exclude special tokens; L2 normalized',
      'trainable_parameters':sum(p.numel() for p in AuthorshipHead().parameters()),
      'optimizer':'AdamW','lr':.0003,'weight_decay':.05,'warmup_updates':100,'max_updates':3000,
      'validation_interval':100,'patience_checks':5,'min_auc_improvement':.002,
      'checkpoint_rule':'Start with identity (step 0); replace on known-author validation macro AUC improvement > .002; stop after 5 consecutive nonimproving checks; maximum 3000. No outer-author scores used.',
      'loss':'Supervised contrastive temperature .1; exclude all same-poem comparisons; average one elegiac and one hexameter microbatch',
      'sampler':'Random author pairs on fixed cycle within meter; 4 different poems per author and 3 couplets per poem; target word count 10..17, prefer +/-2; documented fallback',
      'microbatch':24,'microbatches_per_update':2,'input_masking':False,
      'regularization':'Head dropout .2, weight decay .05, development early stopping, identity initialization',
      'comparison':'Direct paired comparison with original embeddings on identical historical samples; prior LoRA figures contextual, not an isolated architecture ablation (masking, optimization, stopping also differ)',
      'evaluation':'Reuse previous fixed author-held-out test samples and metric, single couplets plus matched 2/4/6 lines; outer evaluation only after all 9 heads locked',
      'limitations':'Exploratory reused test authors; base pretraining may contain authors; pooled vectors can lose authorship information; head can still overfit; only two elegiac training authors per fold',
      'book_III_used':False,'Grattius_used':False,
      'base_sha256':digest(BASE/'model.safetensors'),'corpus_sha256':digest(C/'training_pool.jsonl'),
      'fold_sha256':{h:digest(C/f'fold_without_{h.lower()}.jsonl') for h in FOLDS},
      'test_design_sha256':digest(P/'test_design.json'),'probe_design_sha256':digest(P/'probe_designs.json'),
      'code_sha256':{f:digest(P/f) for f in ['experiment.py','head.py']},
      'created_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    dump(P/'experiment_plan.json',plan);print('PLAN',json.dumps(plan),flush=True)

def cache():
    plan=json.loads((P/'experiment_plan.json').read_text())
    assert digest(BASE/'model.safetensors')==plan['base_sha256']
    assert digest(C/'training_pool.jsonl')==plan['corpus_sha256']
    union={}
    for h in FOLDS:
        _,splits=fold_rows(h)
        union.update({r['id']:r for s in ['train','validation'] for r in splits[s]})
    rows=[union[k] for k in sorted(union)];device='mps' if torch.backends.mps.is_available() else 'cpu'
    tok=PreTrainedTokenizerFast.from_pretrained(BASE,local_files_only=True)
    model=AutoModel.from_pretrained(BASE,torch_dtype=torch.float16 if device=='mps' else torch.float32,local_files_only=True).to(device).eval()
    model.requires_grad_(False);assert not any(p.requires_grad for p in model.parameters())
    vectors=[];start=time.monotonic();peak=0
    with torch.inference_mode():
        for i in range(0,len(rows),480):
            vectors.append(encode_rows(rows[i:i+480],tok,model,device,batch_size=24))
            if device=='mps':peak=max(peak,torch.mps.driver_allocated_memory()/1e9)
            print('CACHE',min(i+480,len(rows)),len(rows),round(time.monotonic()-start,1),flush=True)
    z=np.concatenate(vectors);assert np.isfinite(z).all()
    assert np.max(abs(np.linalg.norm(z,axis=1)-1))<1e-5
    np.savez_compressed(WORK/'frozen_features.npz',ids=np.array([r['id'] for r in rows]),vectors=z)
    assert digest(BASE/'model.safetensors')==plan['base_sha256']
    dump(P/'cache_manifest.json',{'rows':len(rows),'shape':list(z.shape),'seconds':time.monotonic()-start,
         'base_sha256':plan['base_sha256'],'cache_sha256':digest(WORK/'frozen_features.npz'),
         'base_all_parameters_frozen':True,'base_in_eval_mode':True,'extraction_device':device,'peak_observed_mps_driver_GB':peak,
         'note':'Union cache is label-independent; each run accesses only its own training/development IDs. Outer test embeddings are loaded separately after all checkpoints are locked.'})

class Sampler:
    def __init__(self,rows,seed):
        self.rng=random.Random(seed+2);self.rows=rows;self.counts=collections.Counter();self.fallbacks=0
        self.banks=collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(list)))
        for i,r in enumerate(rows):self.banks[r['meter']][r['author']][r['cv_group']].append(i)
    def sample(self,meter,step):
        bank=self.banks[meter];authors=sorted(bank);pairs=[(a,b) for i,a in enumerate(authors) for b in authors[i+1:]]
        aa=pairs[step%len(pairs)];target=self.rng.randint(10,17);chosen=[];labels=[];groups=[]
        for label,a in enumerate(aa):
            for j,g in enumerate(self.rng.sample(sorted(bank[a]),4)):
                pool=bank[a][g];near=[i for i in pool if abs(len(self.rows[i]['model_text'].split())-target)<=2]
                if not near:self.fallbacks+=1
                candidates=near or pool;ii=self.rng.sample(candidates,min(3,len(candidates)))
                more=[i for i in pool if i not in ii];ii+=self.rng.sample(more,min(3-len(ii),len(more)))
                while len(ii)<3:ii.append(self.rng.choice(pool))
                chosen+=ii;labels +=[label]*3;groups +=[label*4+j]*3
        self.counts.update(self.rows[i]['id'] for i in chosen)
        return chosen,torch.tensor(labels),torch.tensor(groups)

def train():
    plan=json.loads((P/'experiment_plan.json').read_text())
    for name,sha in plan['code_sha256'].items():assert digest(P/name)==sha
    data=np.load(WORK/'frozen_features.npz');assert digest(WORK/'frozen_features.npz')==json.loads((P/'cache_manifest.json').read_text())['cache_sha256']
    lookup={x:i for i,x in enumerate(data['ids'])};vectors=data['vectors'];probes=json.loads((P/'probe_designs.json').read_text())
    for held in FOLDS:
        rows,splits=fold_rows(held);byid={r['id']:r for r in rows};tr=splits['train']
        assert all(r['author']!=held and r['split']=='train' for r in tr)
        X=torch.from_numpy(vectors[[lookup[r['id']] for r in tr]])
        probe_rows={s:[byid[x] for x in probes[held][s+'_probe_ids']] for s in ['training','validation']}
        probe_x={s:vectors[[lookup[r['id']] for r in rs]] for s,rs in probe_rows.items()}
        assert {r['cv_group'] for r in tr}.isdisjoint(r['cv_group'] for r in probe_rows['validation'])
        for seed in SEEDS:
            name=f'{held.lower()}_{seed}';out=P/'runs'/name;out.mkdir(parents=True,exist_ok=True)
            if (out/'manifest.json').exists():
                assert json.loads((out/'manifest.json').read_text())['status']=='complete';continue
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            model=AuthorshipHead();sampler=Sampler(tr,seed)
            identity_error=float(np.max(abs(transform(model,probe_x['validation'])-probe_x['validation'])))
            assert identity_error<1e-6
            def assess(split):
                rs=probe_rows[split];return query_score(transform(model,probe_x[split]),rs,list(range(len(rs))))
            base_train=assess('training');base_val=assess('validation');best=base_val['auc'];best_step=0;stale=0
            save_file(model.state_dict(),out/'head.safetensors');history=[{'step':0,'validation':base_val}]
            opt=torch.optim.AdamW(model.parameters(),lr=plan['lr'],weight_decay=plan['weight_decay']);start=time.monotonic()
            for step in range(1,plan['max_updates']+1):
                model.train();opt.zero_grad(set_to_none=True);loss_value=0
                for pg in opt.param_groups:pg['lr']=plan['lr']*min(1,step/plan['warmup_updates'])
                for meter in ['elegiac','hexameter']:
                    ii,labels,groups=sampler.sample(meter,step-1)
                    loss=loss_fn(model(X[ii]),labels,groups)/2
                    assert torch.isfinite(loss);loss.backward();loss_value+=float(loss.detach())
                assert torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
                opt.step()
                if step%plan['validation_interval']==0:
                    val=assess('validation');improved=val['auc']>best+plan['min_auc_improvement']
                    if improved:
                        best=val['auc'];best_step=step;stale=0;save_file(model.state_dict(),out/'head.safetensors')
                    else:stale+=1
                    item={'step':step,'loss':loss_value,'validation':val,'selected_step':best_step,'seconds':time.monotonic()-start}
                    history.append(item);dump(out/'development_history.json',history)
                    dump(P/'status.json',{'status':'training','run':name,'step':step,'selected_step':best_step})
                    print('TRAIN',name,step,'val',round(val['auc'],4),'best',best_step,'sec',round(time.monotonic()-start,1),flush=True)
                    if stale>=plan['patience_checks']:break
            model.load_state_dict(load_file(out/'head.safetensors'));final_val=assess('validation');final_train=assess('training')
            assert abs(final_val['auc']-best)<1e-10
            manifest={'status':'complete','held_author':held,'seed':seed,'selected_step':best_step,'completed_updates':step,
                'stopping_reason':'patience' if stale>=plan['patience_checks'] else 'maximum_updates',
                'base_training_auc':base_train['auc'],'selected_training_auc':final_train['auc'],
                'base_validation_auc':base_val['auc'],'selected_validation_auc':best,
                'training_seconds':time.monotonic()-start,'trainable_parameters':sum(p.numel() for p in model.parameters()),
                'head_sha256':digest(out/'head.safetensors'),'plan_sha256':digest(P/'experiment_plan.json'),
                'base_unchanged':True,'base_loaded_during_training':False,'training_device':'cpu',
                'identity_max_abs_error':identity_error,'validation_reload_auc_error':abs(final_val['auc']-best),
                'passage_presentations':sum(sampler.counts.values()),'length_fallbacks':sampler.fallbacks,
                'held_author_in_training_or_validation':False}
            dump(out/'manifest.json',manifest);dump(out/'training_exposures.json',dict(sampler.counts));dump(out/'development_history.json',history)
            print('COMPLETE',name,json.dumps(manifest),flush=True)
    hashes={f'{h.lower()}_{s}':digest(P/'runs'/f'{h.lower()}_{s}'/'head.safetensors') for h in FOLDS for s in SEEDS}
    assert digest(BASE/'model.safetensors')==plan['base_sha256']
    dump(P/'selection_locked.json',{'runs':hashes,'locked_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'checkpoint_rule':plan['checkpoint_rule']})

def evaluate():
    assert not (P/'test_results.json').exists()
    lock=json.loads((P/'selection_locked.json').read_text());assert len(lock['runs'])==9
    designs=json.loads((P/'test_design.json').read_text());assert digest(P/'test_design.json')==json.loads((P/'experiment_plan.json').read_text())['test_design_sha256']
    data=np.load(OLD/'base_test_embeddings.npz');ids=data['ids'].tolist();z=data['vectors'];lookup={x:i for i,x in enumerate(ids)}
    previous=json.loads((OLD/'test_results.json').read_text());base={h:measure(z,ids,d) for h,d in designs.items()}
    for h in FOLDS:assert abs(base[h]['primary']['auc']-previous['base'][h]['primary']['auc'])<1e-10
    results={};checks={}
    for name,sha in lock['runs'].items():
        out=P/'runs'/name;assert digest(out/'head.safetensors')==sha
        m=json.loads((out/'manifest.json').read_text());h=m['held_author'];d=designs[h]
        model=AuthorshipHead();model.load_state_dict(load_file(out/'head.safetensors'));zz=transform(model,z)
        assert np.isfinite(zz).all() and np.max(abs(np.linalg.norm(zz,axis=1)-1))<1e-5
        results[name]=measure(zz,ids,d)
        # Independent explicit forward formula verifies exported inference, in eval mode.
        x=torch.from_numpy(z[:24]);state=load_file(out/'head.safetensors')
        norm=torch.nn.functional.layer_norm(x,(768,),eps=1e-5)
        u=torch.nn.functional.gelu(torch.nn.functional.linear(norm,state['down.weight'],state['down.bias']))
        direct=torch.nn.functional.normalize(x+torch.nn.functional.linear(u,state['up.weight'],state['up.bias']),dim=-1).numpy()
        error=float(np.max(abs(direct-zz[:24])));assert error<1e-6
        checks[name]={'independent_forward_max_abs_error':error,'checkpoint_hash_matches_lock':True,'validation_reload_auc_error':m['validation_reload_auc_error']}
        ii=[lookup[x] for x in d['embedding_ids']]
        np.savez_compressed(out/'test_embeddings.npz',ids=np.array(d['embedding_ids']),vectors=zz[ii])
        print('EVALUATED',name,results[name]['primary']['auc'],flush=True)
    summary={h:{'base_auc':base[h]['primary']['auc'],
        'head_mean_auc':float(np.mean([results[f'{h.lower()}_{s}']['primary']['auc'] for s in SEEDS])),
        'head_seed_auc':[results[f'{h.lower()}_{s}']['primary']['auc'] for s in SEEDS],
        'prior_lora_control_mean_auc':previous['summary'][h]['control']['mean'],
        'prior_lora_topic_mean_auc':previous['summary'][h]['topic_controlled']['mean']} for h in FOLDS}
    macro={k:float(np.mean([v[k] for v in summary.values()])) for k in ['base_auc','head_mean_auc','prior_lora_control_mean_auc','prior_lora_topic_mean_auc']}
    lengths={k:{'base':float(np.mean([base[h]['matched_length'][k]['auc'] for h in FOLDS])),
        'head':float(np.mean([results[f'{h.lower()}_{s}']['matched_length'][k]['auc'] for h in FOLDS for s in SEEDS]))} for k in ['1','2','3']}
    dump(P/'test_results.json',{'base':base,'runs':results,'summary':summary,'macro':macro,'matched_length_macro':lengths,
       'base_features_source':str(OLD/'base_test_embeddings.npz'),'base_features_sha256':digest(OLD/'base_test_embeddings.npz')})
    dump(P/'verification.json',{'runs':checks,'base_scores_reproduce_previous':True,'all_checkpoints_locked_before_test':True,
        'base_not_loaded_in_any_training_run':True,'finite_unit_vectors':True,'book_III_used':False})
    dump(P/'status.json',{'status':'complete','completed_runs':9,'evaluation_complete':True})
    print('SUMMARY',json.dumps({'summary':summary,'macro':macro,'lengths':lengths}),flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','cache','train','evaluate']);args=ap.parse_args()
    globals()[args.stage]()
