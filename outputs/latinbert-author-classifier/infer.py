"""Author probabilities for normalized Latin couplets; probabilities are closed-set, not P(author exists)."""
import sys,os,json,argparse
from pathlib import Path
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P/'support'))
os.environ['HF_HUB_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
import torch
from transformers import AutoModel,PreTrainedTokenizerFast
from safetensors.torch import load_file
from embed import encode_rows
from classifier import AuthorClassifier,predict,entropy

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--run',type=Path,required=True);ap.add_argument('--base-model',type=Path,default=P.parents[1]/'work/model')
    ap.add_argument('--device',choices=['mps','cpu']);args=ap.parse_args();torch.set_num_threads(2)
    rows=[json.loads(x) for x in args.input.read_text().splitlines() if x.strip()]
    if not rows:raise ValueError('At least one input is required.')
    config=json.loads((args.run/'classifier.json').read_text());authors=config['authors']
    device=args.device or ('mps' if torch.backends.mps.is_available() else 'cpu')
    tok=PreTrainedTokenizerFast.from_pretrained(args.base_model,local_files_only=True)
    base=AutoModel.from_pretrained(args.base_model,local_files_only=True,torch_dtype=torch.float16 if device=='mps' else torch.float32).to(device).eval();base.requires_grad_(False)
    z=encode_rows(rows,tok,base,device,batch_size=24)
    model=AuthorClassifier(len(authors));model.load_state_dict(load_file(args.run/'classifier.safetensors'));p=predict(model,z);h=entropy(p)
    result={'classes':authors,'probabilities_calibrated':False,'excluded_author':config['held_author'],
        'note':'Probabilities compare only these four known authors. Entropy is not a probability of unknown authorship. The recorded threshold was fitted to validation love-elegy couplets.',
        'validation_elegy_entropy_threshold':config['entropy_rejection_threshold'],
        'predictions':[{'id':r['id'],'predicted_known_author':authors[int(v.argmax())],'probabilities':dict(zip(authors,map(float,v))),
          'normalized_entropy':float(e)} for r,v,e in zip(rows,p,h)]}
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print('Saved',len(rows),'predictions to',args.output)
if __name__=='__main__':main()
