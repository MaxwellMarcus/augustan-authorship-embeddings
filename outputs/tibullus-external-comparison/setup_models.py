"""Download the pinned public models, without implicit account credentials."""
from pathlib import Path
import argparse, hashlib, json
import requests

OUT=Path(__file__).resolve().parent
REV='9059203ef18c6f284ef4524e15e325cfab567472'

def fetch(url,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():return
    response=requests.get(url,stream=True,timeout=120);response.raise_for_status()
    tmp=path.with_suffix(path.suffix+'.part')
    with tmp.open('wb') as fp:
        for block in response.iter_content(1024*1024):fp.write(block)
    tmp.replace(path);print(path,flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cache',default='model_cache');args=ap.parse_args()
    cache=Path(args.cache)
    for name in ['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','latin.subword.encoder','LICENSE','README.md','tokenization_latin_bert.py']:
        fetch(f'https://huggingface.co/latincy/latin-bert/resolve/{REV}/{name}',cache/'latinbert'/name)
    fetch('https://raw.githubusercontent.com/stanfordnlp/stanza-resources/main/resources_1.15.0.json',cache/'stanza'/'resources.json')
    expected={'pos/perseus_nocharlm.pt':'6497ba02da65d7dce368260ea73e3a41',
              'pretrain/conll17.pt':'6e1befd1339ffade757db8294fc1803d'}
    for name,md5 in expected.items():
        p=cache/'stanza'/'la'/name
        fetch(f'https://huggingface.co/stanfordnlp/stanza-la/resolve/v1.15.0/models/{name}',p)
        assert hashlib.md5(p.read_bytes()).hexdigest()==md5
    if (OUT/'model_manifest.json').exists():
        for name,sha in json.loads((OUT/'model_manifest.json').read_text())['model_files_sha256'].items():
            p=cache/'latinbert'/name
            if p.exists():assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
    print('Models verified. Downloaded files are model assets, not comparison poems.')

if __name__=='__main__':main()
