"""Extract this PDF only, preserving its readings and displayed verse order."""
from pathlib import Path
import argparse, hashlib, json, re, unicodedata
from pypdf import PdfReader

OUT = Path(__file__).resolve().parent
HEADINGS = {'Panegyricus Messallae', 'Sulpiciae Elegidia', 'Incerti Auctoris',
            'De Sulpici Incerti Auctoris Elegiae'}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('pdf')
    args=ap.parse_args()
    poems=[]; current=None; removed=[]
    for pn,page in enumerate(PdfReader(args.pdf).pages,1):
        for raw in page.extract_text().splitlines():
            line=unicodedata.normalize('NFKC',raw).strip()
            if not line: continue
            if line in HEADINGS or line.startswith(('11/17/26','https://','LIBER TERTIVS','TibullusThe')):
                removed.append({'page':pn,'text':line}); continue
            if re.fullmatch('[IVX]+',line) or line=='Domiti Marsi':
                current={'id': 'Epitaph' if line=='Domiti Marsi' else line, 'lines':[], 'source_pages':[]}
                poems.append(current); continue
            if current:
                current['lines'].append(re.sub(r'\s+\d+[a-z]?$','',line))
                current['source_pages'].append(pn)
    expected=[28,30,38,96,34,64,212,24,24,26,20,20,10,8,4,6,6,6,24,4,4]
    assert [len(p['lines']) for p in poems]==expected
    for p in poems:
        p['tokens']=[]
        for ln,line in enumerate(p['lines']):
            for m in re.finditer(r'[A-Za-z]+',line):
                p['tokens'].append({'text':m.group(),'norm':m.group().lower().replace('v','u').replace('j','i'),
                                    'line':ln,'char_start':m.start()})
        p['word_count']=len(p['tokens'])
        p['verse_form']='hexameter' if p['id']=='VII' else 'elegiac'
    (OUT/'poems.json').write_text(json.dumps(poems,ensure_ascii=False,indent=2))
    (OUT/'cleaned_poems.txt').write_text('\n\n'.join(p['id']+'\n'+'\n'.join(p['lines']) for p in poems))
    (OUT/'extraction_audit.json').write_text(json.dumps({'source_sha256':hashlib.sha256(Path(args.pdf).read_bytes()).hexdigest(),
        'removed':removed,'notes':['Unicode NFKC expands PDF ligatures. No conjectural corrections.',
        'VII retains the verse labeled 112b; 212 verses total.',
        'X preserves the PDF transposition: printed 21–22 precede printed 17–20.',
        'Source readings such as mauultl, conigium, cacruleo, Iononemque are retained.',
        'Embeddings lowercase, normalize v/u and j/i, and omit punctuation. Verse text remains unchanged.']},indent=2))
    print([(p['id'],len(p['lines']),p['word_count']) for p in poems],flush=True)

if __name__=='__main__': main()
