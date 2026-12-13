"""Laptop-sized LatinBERT author-metric LoRA pilot, with Propertius held out.
Run from project root. Uses only the existing local model/corpus, no network.
"""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ.setdefault('PYTORCH_MPS_HIGH_WATERMARK_RATIO','0.35')
os.environ.setdefault('PYTORCH_MPS_LOW_WATERMARK_RATIO','0.25')
import argparse,collections,hashlib,json,math,random,time,platform,importlib.metadata,warnings
from pathlib import Path
import numpy as np
import torch,psutil
from transformers import AutoModel,PreTrainedTokenizerFast
from peft import LoraConfig,get_peft_model,set_peft_model_state_dict
from sklearn.metrics import roc_auc_score
from safetensors.torch import load_file
warnings.filterwarnings('ignore',message='.*encoder_attention_mask.*')
P=Path(__file__).resolve().parent;ROOT=P.parent.parent;C=ROOT/'outputs/augustan-poetry-corpus';BASE=ROOT/'work/model'
SEED=20261118
FUNCTION=set((P/'function_words.txt').read_text().split())
def dump(name,x):
 target=P/name;tmp=target.with_suffix(target.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n');tmp.replace(target)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def loadrows(p):return [json.loads(x) for x in p.read_text().splitlines()]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=600);ap.add_argument('--max-minutes',type=int,default=20);args=ap.parse_args()
 random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.set_num_threads(2)
 device='mps' if torch.backends.mps.is_available() else 'cpu';dtype=torch.float16 if device=='mps' else torch.float32
 if device=='mps':torch.mps.set_per_process_memory_fraction(.35)
 corpus={x['id']:x for x in loadrows(C/'training_pool.jsonl')};fold=loadrows(C/'fold_without_propertius.jsonl')
 split=collections.defaultdict(list)
 for f in fold:
  r=dict(corpus[f['pair_id']]);r['split']=f['split'];split[f['split']].append(r)
 assert all(r['author']!='Propertius' for s in ['train','validation'] for r in split[s])
 assert set(r['cv_group'] for r in split['train']).isdisjoint(r['cv_group'] for r in split['validation'])
 tok=PreTrainedTokenizerFast.from_pretrained(BASE,local_files_only=True)
 cache={}
 def wordids(w):
  if w not in cache:cache[w]=tok.encode(w,add_special_tokens=False)
  return cache[w]
 def encode(r,rng=None):
  ids=[tok.cls_token_id];types=[0];weights=[0.]
  for typ,line in enumerate(r['model_text'].split('\n')):
   for w in line.split():
    sub=[tok.mask_token_id] if rng and w not in FUNCTION and rng.random()<.25 else wordids(w)
    ids+=sub;types += [typ]*len(sub);weights += [1./len(sub)]*len(sub)
   ids.append(tok.sep_token_id);types.append(typ);weights.append(0.)
  assert len(ids)<=96, (r['id'],len(ids))
  return ids,types,weights
 lengths=[len(encode(r)[0]) for r in split['train']+split['validation']]
 model=AutoModel.from_pretrained(BASE,torch_dtype=dtype,local_files_only=True)
 model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=['query','value'],layers_to_transform=[8,9,10,11],bias='none'))
 model.to(device)
 trainable=[p for p in model.parameters() if p.requires_grad];total=sum(p.numel() for p in model.parameters());ntrain=sum(p.numel() for p in trainable)
 assert ntrain==98304
 for n,p in model.named_parameters():
  if p.requires_grad:assert 'lora_' in n and any(f'.layer.{i}.' in n for i in [8,9,10,11]),n
 # Hash all frozen tensors once; later verify they remain unchanged.
 def frozen_digest():
  h=hashlib.sha256()
  for n,p in model.named_parameters():
   if not p.requires_grad:h.update(n.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
  return h.hexdigest()
 frozen_before=frozen_digest()
 manifest=dict(status='running',seed=SEED,device=device,base_weight_dtype=str(dtype),adapter_dtype=str(trainable[0].dtype),base_revision='9059203ef18c6f284ef4524e15e325cfab567472',base_sha256=sha(BASE/'model.safetensors'),corpus_sha256=sha(C/'training_pool.jsonl'),fold_sha256=sha(C/'fold_without_propertius.jsonl'),hardware=dict(platform=platform.platform(),memory_bytes=psutil.virtual_memory().total),versions={x:importlib.metadata.version(x) for x in ['torch','transformers','peft','numpy','scikit-learn','safetensors']},total_parameters=total,trainable_parameters=ntrain,trainable_percent=100*ntrain/total,rank=8,alpha=16,layers=[8,9,10,11],modules=['query','value'],quantization='None; frozen fp16 weights, fp32 adapters/optimizer. Installed bitsandbytes 0.42 lacks GPU support here.',microbatch=8,accumulation=2,steps_max=args.steps,learning_rate=2e-4,warmup_steps=30,weight_decay=.01,gradient_clip=1.,temperature=.1,mask_probability_non_function_words=.25,pooling='Word-balanced mean of final-layer subtoken states; exclude special tokens; L2 normalize',pair_input='[CLS] line 1 [SEP] line 2 [SEP], token types 0/1',max_sequence_tokens=96,observed_train_validation_token_lengths=dict(min=min(lengths),max=max(lengths),median=float(np.median(lengths))),selection='Macro AUC across same-meter author verification strata, validation poems only; earliest checkpoint wins exact ties.',stop='600 updates or time/memory limit; early stopping after 3 validations without improvement after step 300.',held_out_author='Propertius',target_poems_used=False,training_counts=dict(collections.Counter(r['author'] for r in split['train'])),split_counts={k:len(v) for k,v in split.items()},caveat='Held out from supervised adaptation, not guaranteed absent from base pretraining.')
 dump('run_manifest.json',manifest)
 def batch_encode(rows,augment=None):
  es=[encode(r,augment) for r in rows];length=8*math.ceil(max(len(e[0]) for e in es)/8)
  ids=[];types=[];mask=[];weights=[]
  for x,t,w in es:
   n=length-len(x);ids.append(x+[tok.pad_token_id]*n);types.append(t+[0]*n);mask.append([1]*len(x)+[0]*n);weights.append(w+[0.]*n)
  inp={k:torch.tensor(v,device=device) for k,v in [('input_ids',ids),('token_type_ids',types),('attention_mask',mask)]}
  weights=torch.tensor(weights,device=device,dtype=torch.float32)
  h=model(**inp).last_hidden_state.float();pooled=(h*weights[:,:,None]).sum(1)/weights.sum(1,keepdim=True)
  return torch.nn.functional.normalize(pooled,dim=-1)
 @torch.no_grad()
 def embeddings(rows):
  model.eval();result=[]
  for i in range(0,len(rows),8):result.append(batch_encode(rows[i:i+8]).cpu().numpy())
  return np.concatenate(result)
 # Build a small fixed, poem-balanced validation set without ever touching test embeddings.
 def eval_design(rows,seed):
  rng=random.Random(seed);groups=collections.defaultdict(list)
  for r in rows:groups[r['cv_group']].append(r)
  selected=[]
  for g in sorted(groups):selected+=rng.sample(groups[g],min(4,len(groups[g])))
  # Same author positives always cross poem groups. Negatives matched by meter and token count.
  comparisons=[]
  for i,a in enumerate(selected):
   pos=[j for j,b in enumerate(selected) if b['author']==a['author'] and b['cv_group']!=a['cv_group'] and b['meter']==a['meter']]
   neg=[j for j,b in enumerate(selected) if b['author']!=a['author'] and b['meter']==a['meter']]
   if not pos or not neg:continue
   n=len(a['model_text'].split());near=[j for j in neg if abs(len(selected[j]['model_text'].split())-n)<=2];neg=near or neg
   for _ in range(3):
    comparisons.append((i,rng.choice(pos),1,a['meter']+':'+a['author']))
    comparisons.append((i,rng.choice(neg),0,a['meter']+':'+a['author']))
  return selected,comparisons
 def score(vec,comp):
  strata=collections.defaultdict(list)
  for i,j,label,key in comp:strata[key].append((label,float(vec[i]@vec[j])))
  auc={k:float(roc_auc_score([x[0] for x in ls],[x[1] for x in ls])) for k,ls in strata.items()}
  return dict(macro_auc=float(np.mean(list(auc.values()))),stratum_auc=auc,comparisons=len(comp))
 val,vc=eval_design(split['validation'],SEED+1)
 dump('validation_design.json',dict(ids=[r['id'] for r in val],comparisons=vc,policy='Frozen before training. AUC is descriptive; comparisons reuse poems and are not independent observations.'))
 baseline_vec=embeddings(val);baseline=score(baseline_vec,vc);print('BASELINE',json.dumps(baseline),flush=True)
 dump('baseline_validation.json',baseline)
 # Author/meter/poem-balanced sampler: 4 distinct groups from each of 2 authors, matched lengths.
 banks=collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(list)))
 for r in split['train']:banks[r['meter']][r['author']][r['cv_group']].append(r)
 assert all(len(gs)>=4 for bs in banks.values() for gs in bs.values())
 rng=random.Random(SEED+2)
 def sample(meter,iteration):
  authors=sorted(banks[meter]);pairs=[(authors[i],authors[j]) for i in range(len(authors)) for j in range(i+1,len(authors))];aa=pairs[iteration%len(pairs)]
  rows=[];labels=[];targetlen=rng.randint(10,17)
  for label,a in enumerate(aa):
   gs=banks[meter][a]
   for g in rng.sample(sorted(gs),4):
    near=[r for r in gs[g] if abs(len(r['model_text'].split())-targetlen)<=2]
    rows.append(rng.choice(near or gs[g]));labels.append(label)
  assert len(set(r['cv_group'] for r in rows))==8
  return rows,torch.tensor(labels,device=device)
 def loss_fn(z,labels):
  sim=z@z.T/.1;eye=torch.eye(len(z),device=device,dtype=torch.bool);positive=(labels[:,None]==labels[None,:])&~eye
  logits=sim.masked_fill(eye,-1e4);logprob=logits-torch.logsumexp(logits,dim=1,keepdim=True)
  return -(logprob*positive).sum(1).div(positive.sum(1)).mean()
 optim=torch.optim.AdamW(trainable,lr=2e-4,weight_decay=.01)
 start=time.time();best=-1.;beststep=None;stale=0;history=[];unique=set();peak=0;stop='step_limit'
 for step in range(1,args.steps+1):
  if time.time()-start>args.max_minutes*60:stop='time_limit';break
  if psutil.virtual_memory().available<1.0e9:stop='system_available_memory_below_1GB';break
  model.train()
  # Frozen lower layers are deterministic and need no autograd graph.
  model.base_model.model.embeddings.eval()
  for layer in model.base_model.model.encoder.layer[:8]:layer.eval()
  lr=2e-4*(step/30 if step<=30 else .5*(1+math.cos(math.pi*(step-30)/max(1,args.steps-30))))
  for pg in optim.param_groups:pg['lr']=lr
  optim.zero_grad(set_to_none=True);lossvalue=0.
  for meter in ['elegiac','hexameter']:
   rows,labels=sample(meter,step-1);unique.update(r['id'] for r in rows);loss=loss_fn(batch_encode(rows,rng),labels)/2
   assert torch.isfinite(loss),f'Nonfinite loss at {step}'
   loss.backward();lossvalue+=float(loss.detach())
  gn=torch.nn.utils.clip_grad_norm_(trainable,1.);assert torch.isfinite(gn)
  optim.step()
  if step%10==0:
   memory=torch.mps.driver_allocated_memory()/1e9 if device=='mps' else 0.;peak=max(peak,memory)
   row=dict(step=step,loss=lossvalue,lr=lr,seconds=time.time()-start,mps_driver_GB=memory,rss_GB=psutil.Process().memory_info().rss/1e9)
   with (P/'training_log.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
   dump('status.json',dict(status='training',**row,best_validation_step=beststep));print('TRAIN',json.dumps(row),flush=True)
  if step%100==0 or step==args.steps:
   metric=score(embeddings(val),vc);history.append(dict(step=step,**metric));dump('validation_history.json',history)
   if metric['macro_auc']>best+1e-6:
    best=metric['macro_auc'];beststep=step;stale=0;model.save_pretrained(P/'best_adapter',safe_serialization=True)
   else:stale+=1
   model.save_pretrained(P/'last_adapter',safe_serialization=True)
   torch.save(dict(step=step,optimizer=optim.state_dict(),python_rng=rng.getstate(),torch_rng=torch.get_rng_state(),best_validation_auc=best,best_step=beststep),ROOT/'work/latinbert-propertius-heldout/optimizer.pt')
   print('VALIDATION',step,json.dumps(metric),flush=True)
   if stale>=3 and step>=300:stop='early_stopping';break
 model.save_pretrained(P/'last_adapter',safe_serialization=True)
 assert frozen_digest()==frozen_before,'Frozen base parameters changed'
 if beststep is None:
  metric=score(embeddings(val),vc);best=metric['macro_auc'];beststep=max(0,step-1);model.save_pretrained(P/'best_adapter',safe_serialization=True)
 # Selection is now closed. Test results cannot change checkpoints or hyperparameters.
 dump('selection_locked.json',dict(best_step=beststep,validation_auc=best,baseline_validation_auc=baseline['macro_auc'],stop_reason=stop,training_seconds=time.time()-start,unique_training_pairs_seen=len(unique),peak_observed_mps_driver_GB=peak,base_parameters_unchanged=True))
 beststate=load_file(str(P/'best_adapter/adapter_model.safetensors'));set_peft_model_state_dict(model,beststate)
 # Known-author test and unseen-author verification on same-meter, different-poem pairs.
 test_rows=split['known_author_test']+split['unknown_author_test'];tr,tc=eval_design(test_rows,SEED+3)
 dump('test_design.json',dict(ids=[r['id'] for r in tr],comparisons=tc,locked_after_selection=True))
 tuned=embeddings(tr)
 with model.disable_adapter():basevec=embeddings(tr)
 np.savez_compressed(P/'test_embeddings.npz',ids=np.array([r['id'] for r in tr]),authors=np.array([r['author'] for r in tr]),groups=np.array([r['cv_group'] for r in tr]),meters=np.array([r['meter'] for r in tr]),baseline=basevec,adapted=tuned)
 results=dict(baseline=score(basevec,tc),adapted=score(tuned,tc),propertius_baseline=score(basevec,[x for x in tc if x[3]=='elegiac:Propertius']),propertius_adapted=score(tuned,[x for x in tc if x[3]=='elegiac:Propertius']),interpretation='Same-author AUC uses different poem groups and same-meter negatives. Descriptive exploratory scores, not calibrated authorship probabilities. No Book III inference performed.')
 dump('test_results.json',results);manifest['status']='complete';manifest['selected_step']=beststep;manifest['elapsed_training_seconds']=time.time()-start;dump('run_manifest.json',manifest);dump('status.json',dict(status='complete',best_step=beststep,test_results='test_results.json'))
 print('COMPLETE',json.dumps(results),flush=True)
if __name__=='__main__':main()
