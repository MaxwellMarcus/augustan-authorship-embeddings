"""Fixed-budget paired sampler trial. No held-out-author data enter optimization."""
from model_utils import *
from prepare import fold_rows,eligible_love,WORK

class Sampler:
    def __init__(self,rows,held,method,seed):
        assert all(r['split']=='train' and r['author']!=held for r in rows)
        self.rows=rows;self.method=method;self.rng=random.Random(seed+2)
        data=np.load(WORK/'content_cache.npz');lookup={x:i for i,x in enumerate(data['ids'])}
        self.vec=data['vectors'][[lookup[r['id']] for r in rows]]
        self.vec-=self.vec.mean(0,keepdims=True)
        self.vec/=np.maximum(np.linalg.norm(self.vec,axis=1,keepdims=True),1e-12)
        self.banks=collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(list)))
        for i,r in enumerate(rows):self.banks[r['meter']][r['author']][r['cv_group']].append(i)
        self.centroids={};self.works={}
        for bank in self.banks.values():
            for groups in bank.values():
                for g,indices in groups.items():
                    z=self.vec[indices].mean(0);self.centroids[g]=z/max(np.linalg.norm(z),1e-12)
                    self.works[g]=rows[indices[0]]['work']
        self.counts=collections.Counter();self.audit=collections.defaultdict(list);self.fallbacks=0
    def pick3(self,pool,target,reference=None,diverse=False):
        near=[i for i in pool if abs(len(self.rows[i]['model_text'].split())-target)<=2]
        if not near:self.fallbacks+=1
        candidate=near or pool
        if reference is None:chosen=self.rng.sample(candidate,min(3,len(candidate)))
        else:
            ranked=sorted(candidate,key=lambda i:float(self.vec[i]@reference),reverse=not diverse)
            top=ranked[:max(3,min(9,len(ranked)))];chosen=self.rng.sample(top,min(3,len(top)))
        if len(chosen)<3:
            more=[i for i in pool if i not in chosen];chosen+=self.rng.sample(more,min(3-len(chosen),len(more)))
        while len(chosen)<3:chosen.append(self.rng.choice(pool))
        return chosen
    def sample(self,kind,iteration):
        rng=self.rng;bank=self.banks[kind];authors=sorted(bank)
        pairs=[(a,b) for i,a in enumerate(authors) for b in authors[i+1:]]
        aa=list(pairs[iteration%len(pairs)]);target=rng.randint(10,17)
        chosen_by_author={a:[] for a in aa}
        if self.method=='control':
            for a in aa:
                for g in rng.sample(sorted(bank[a]),4):chosen_by_author[a].append((g,self.pick3(bank[a][g],target)))
        else:
            seed_author,other=aa if iteration%2==0 else aa[::-1]
            chosen_groups=[];other_used=set();seed_indices=[]
            for j in range(4):
                remaining=[g for g in sorted(bank[seed_author]) if g not in chosen_groups]
                used_works={self.works[g] for g in chosen_groups}
                different=[g for g in remaining if self.works[g] not in used_works]
                pool=different or remaining
                previous=None
                if seed_indices:
                    previous=self.vec[seed_indices].mean(0);previous/=max(np.linalg.norm(previous),1e-12)
                    ranked=sorted(pool,key=lambda g:float(self.centroids[g]@previous))
                    g=rng.choice(ranked[:max(1,math.ceil(len(ranked)/4))])
                else:g=rng.choice(pool)
                chosen_groups.append(g)
                indices=self.pick3(bank[seed_author][g],target,previous,diverse=True)
                seed_indices+=indices
                ref=self.vec[indices].mean(0);ref/=max(np.linalg.norm(ref),1e-12)
                candidates=[h for h in sorted(bank[other]) if h not in other_used]
                ranked=sorted(candidates,key=lambda h:float(self.centroids[h]@ref),reverse=True)
                h=rng.choice(ranked[:4]);other_used.add(h)
                chosen_by_author[seed_author].append((g,indices))
                chosen_by_author[other].append((h,self.pick3(bank[other][h],target,ref)))
        selected=[];labels=[];gs=[]
        for label,a in enumerate(aa):
            for j,(g,indices) in enumerate(chosen_by_author[a]):
                selected+=indices;labels +=[label]*len(indices);gs +=[label*4+j]*len(indices)
        rr=[self.rows[i] for i in selected]
        assert len(rr)==24 and all(r['split']=='train' for r in rr)
        self.counts.update(r['id'] for r in rr)
        # Operational check of topic proxy, sampled identically for both recipes.
        if iteration%10==0:
            sim=self.vec[selected]@self.vec[selected].T
            labs=np.array(labels);groups=np.array(gs);works=np.array([r['work'] for r in rr])
            pos=(labs[:,None]==labs[None,:])&(groups[:,None]!=groups[None,:])
            neg=labs[:,None]!=labs[None,:]
            self.audit[kind+':positive_content_cosine'].append(float(sim[pos].mean()))
            self.audit[kind+':negative_content_cosine'].append(float(sim[neg].mean()))
            matched=neg & ((groups[:,None]%4)==(groups[None,:]%4))
            self.audit[kind+':matched_negative_content_cosine'].append(float(sim[matched].mean()))
            self.audit[kind+':positive_cross_work_fraction'].append(float((works[:,None]!=works[None,:])[pos].mean()))
            lengths=np.array([len(r['model_text'].split()) for r in rr])
            self.audit[kind+':negative_wordcount_difference'].append(float(np.abs(lengths[:,None]-lengths[None,:])[neg].mean()))
        return rr,labels,gs

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--held',required=True);ap.add_argument('--method',required=True,choices=['control','topic_controlled']);ap.add_argument('--seed',type=int,required=True);args=ap.parse_args()
    plan=json.loads((P/'experiment_plan.json').read_text());assert args.held in plan['folds'] and args.seed in plan['seeds']
    out=P/'runs'/f'{args.held.lower()}_{args.method}_{args.seed}';out.mkdir(parents=True,exist_ok=True)
    assert not (out/'manifest.json').exists(),'Refusing to overwrite a run'
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.set_num_threads(2)
    rows,splits=fold_rows(args.held);byid={r['id']:r for r in rows}
    design=json.loads((P/'probe_designs.json').read_text())[args.held]
    probes={s:[byid[x] for x in design[f'{s}_probe_ids']] for s in ['training','validation']}
    assert all(r['author']!=args.held for rs in probes.values() for r in rs)
    sampler=Sampler(splits['train'],args.held,args.method,args.seed);rng=random.Random(args.seed+55)
    e=Encoder('intermediate');frozen=e.frozen_digest()
    h=hashlib.sha256()
    for n,p in e.model.named_parameters():
        if p.requires_grad:h.update(n.encode());h.update(p.detach().cpu().numpy().tobytes())
    manifest={'status':'training','held_author':args.held,'method':args.method,'seed':args.seed,'trainable_parameters':sum(p.numel() for p in e.trainable),
        'initial_adapter_sha256':h.hexdigest(),'held_out_author_in_training':False,'book_III_used':False,'plan_sha256':digest(P/'experiment_plan.json'),'sampling_amendment_sha256':digest(P/'sampling_amendment.json'),'training_code_sha256':digest(P/'train.py')}
    dump(out/'manifest.json',manifest);history=[];start=time.monotonic();peak=0.
    def evaluate(step):
        scores={s:query_score(e.embeddings(rs),rs,list(range(len(rs)))) for s,rs in probes.items()}
        history.append({'step':step,**scores});dump(out/'development_history.json',history)
        print('DEV',args.held,args.method,args.seed,step,{s:v['auc'] for s,v in scores.items()},flush=True)
    evaluate(0)
    opt=torch.optim.AdamW(e.trainable,lr=plan['lr'],weight_decay=plan['weight_decay'])
    for step in range(1,plan['updates']+1):
        assert psutil.virtual_memory().available>.8e9,'Insufficient free memory; incomplete run is not an evaluation candidate'
        e.model.train();e.model.base_model.model.embeddings.eval()
        for layer in e.model.base_model.model.encoder.layer[:4]:layer.eval()
        warmup=plan['warmup'];factor=step/warmup if step<=warmup else .5*(1+math.cos(math.pi*(step-warmup)/(plan['cosine_horizon']-warmup)))
        for pg in opt.param_groups:pg['lr']=plan['lr']*factor
        opt.zero_grad(set_to_none=True);lv=0
        for kind in ['elegiac','hexameter']:
            batch,labels,groups=sampler.sample(kind,step-1)
            loss=loss_fn(e.batch(batch,rng),torch.tensor(labels,device=e.device),torch.tensor(groups,device=e.device))/2
            assert torch.isfinite(loss);loss.backward();lv+=float(loss.detach())
        norm=torch.nn.utils.clip_grad_norm_(e.trainable,1.);assert torch.isfinite(norm);opt.step()
        if step%100==0:
            memory=torch.mps.driver_allocated_memory()/1e9 if e.device=='mps' else 0.;peak=max(peak,memory)
            status={'status':'training','run':out.name,'step':step,'loss':lv,'seconds':time.monotonic()-start,'mps_driver_GB':memory}
            dump(out/'status.json',status);dump(P/'status.json',status)
            with (out/'training_log.jsonl').open('a') as f:f.write(json.dumps(status)+'\n')
            print('TRAIN',json.dumps(status),flush=True)
        if step in [300,600,900]:evaluate(step)
    e.model.save_pretrained(out/'adapter',safe_serialization=True)
    assert e.frozen_digest()==frozen
    manifest.update(status='complete',completed_updates=900,selected_step=900,base_unchanged=True,
        training_seconds=time.monotonic()-start,peak_observed_mps_driver_GB=peak,
        passage_exposures=sum(sampler.counts.values()),unique_training_pairs_seen=len(sampler.counts),
        maximum_pair_repetitions=max(sampler.counts.values()),adapter_sha256=digest(out/'adapter/adapter_model.safetensors'))
    dump(out/'manifest.json',manifest);dump(out/'sampling_audit.json',{'means':{k:float(np.mean(v)) for k,v in sampler.audit.items()},'audit_batches_per_meter':90,'length_pool_fallbacks':sampler.fallbacks})
    dump(out/'training_exposures.json',dict(sampler.counts));dump(out/'status.json',manifest)
    print('COMPLETE',json.dumps(manifest),flush=True)

if __name__=='__main__':main()
