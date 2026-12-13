"""Embed corpus model_text with the trained author-style adapter.
python embed.py --input pairs.jsonl --output vectors.npz --adapter runs/RUN_NAME/adapter --base-model /path/to/work/model
Inputs require id and model_text (two normalized Latin lines, same preprocessing as corpus).
"""
import argparse,os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
import json,math
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel,PreTrainedTokenizerFast
from peft import PeftModel
P=Path(__file__).resolve().parent

def load_encoder(base_model,adapter=None,device=None):
 device=device or ('mps' if torch.backends.mps.is_available() else 'cpu')
 tok=PreTrainedTokenizerFast.from_pretrained(base_model,local_files_only=True)
 base=AutoModel.from_pretrained(base_model,torch_dtype=torch.float16 if device=='mps' else torch.float32,local_files_only=True)
 model=PeftModel.from_pretrained(base,str(adapter or P/'best_adapter'),is_trainable=False).to(device).eval()
 return tok,model,device

@torch.no_grad()
def encode_rows(rows,tok,model,device,batch_size=8):
 allvec=[];cache={}
 for start in range(0,len(rows),batch_size):
  es=[]
  for row in rows[start:start+batch_size]:
   lines=row['model_text'].split('\n')
   if len(lines)!=2:raise ValueError('Each input must contain exactly two lines.')
   ids=[tok.cls_token_id];types=[0];weights=[0.]
   for typ,line in enumerate(lines):
    for word in line.split():
     if word not in cache:cache[word]=tok.encode(word,add_special_tokens=False)
     sub=cache[word];ids+=sub;types +=[typ]*len(sub);weights +=[1./len(sub)]*len(sub)
    ids.append(tok.sep_token_id);types.append(typ);weights.append(0.)
   if len(ids)>96:raise ValueError(f"Input {row['id']} exceeds the trained 96-token limit; no silent truncation.")
   es.append((ids,types,weights))
  length=8*math.ceil(max(len(x[0]) for x in es)/8);ids=[];types=[];masks=[];weights=[]
  for x,t,w in es:
   n=length-len(x);ids.append(x+[tok.pad_token_id]*n);types.append(t+[0]*n);masks.append([1]*len(x)+[0]*n);weights.append(w+[0.]*n)
  inp={k:torch.tensor(v,device=device) for k,v in [('input_ids',ids),('token_type_ids',types),('attention_mask',masks)]}
  weights=torch.tensor(weights,device=device,dtype=torch.float32)
  h=model(**inp).last_hidden_state.float();z=(h*weights[:,:,None]).sum(1)/weights.sum(1,keepdim=True)
  allvec.append(torch.nn.functional.normalize(z,dim=-1).cpu().numpy())
 return np.concatenate(allvec)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True);ap.add_argument('--base-model',default=str(P.parent.parent/'work/model'));ap.add_argument('--adapter',required=True);ap.add_argument('--device',choices=['cpu','mps']);args=ap.parse_args()
 rows=[json.loads(x) for x in Path(args.input).read_text().splitlines() if x.strip()]
 tok,model,device=load_encoder(args.base_model,args.adapter,args.device);v=encode_rows(rows,tok,model,device)
 np.savez_compressed(args.output,ids=np.array([r['id'] for r in rows]),embeddings=v)
 print(f'Saved {len(rows)} x {v.shape[1]} embeddings to {args.output}')
if __name__=='__main__':main()
