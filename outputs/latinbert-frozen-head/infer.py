"""Frozen LatinBERT + one explicitly selected head. Inputs are normalized two-line model_text JSONL."""
import os,sys,argparse,json
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'support'))
os.environ['HF_HUB_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
import torch
from transformers import AutoModel,PreTrainedTokenizerFast
from safetensors.torch import load_file
from embed import encode_rows
from head import AuthorshipHead,transform

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--head',type=Path,required=True);ap.add_argument('--base-model',type=Path,default=P.parents[1]/'work/model')
    ap.add_argument('--device',choices=['cpu','mps']);args=ap.parse_args();torch.set_num_threads(2)
    rows=[json.loads(x) for x in args.input.read_text().splitlines() if x.strip()]
    if not rows:raise ValueError('Input must contain at least one two-line passage.')
    device=args.device or ('mps' if torch.backends.mps.is_available() else 'cpu')
    tok=PreTrainedTokenizerFast.from_pretrained(args.base_model,local_files_only=True)
    base=AutoModel.from_pretrained(args.base_model,local_files_only=True,torch_dtype=torch.float16 if device=='mps' else torch.float32).to(device).eval()
    base.requires_grad_(False)
    vectors=encode_rows(rows,tok,base,device,batch_size=24)
    head=AuthorshipHead();head.load_state_dict(load_file(args.head));z=transform(head,vectors)
    np.savez_compressed(args.output,ids=np.array([r['id'] for r in rows]),vectors=z)
    print(f'Saved {len(rows)} x {z.shape[1]} embeddings. Compare by cosine; scores are not authorship probabilities.')
if __name__=='__main__':main()
