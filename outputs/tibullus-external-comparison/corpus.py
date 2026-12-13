"""Build a pinned, line-addressable external reference corpus."""
from pathlib import Path
from collections import Counter
import argparse,hashlib,json,re,unicodedata
from lxml import etree
import requests

OUT=Path(__file__).resolve().parent
REV='8cef51623130f2412da410858e32c322eb796c0a'
SOURCES=[
 ('phi0660.phi001.perseus-lat2.xml','Tibullus','Elegies','elegiac','main'),
 ('phi0620.phi001.perseus-lat3.xml','Propertius','Elegies','elegiac','main'),
 ('phi0959.phi001.perseus-lat2.xml','Ovid','Amores','elegiac','main'),
 ('phi0959.phi008.perseus-lat2.xml','Ovid','Tristia','elegiac','transfer'),
 ('phi0959.phi006.perseus-lat2.xml','Ovid','Metamorphoses','hexameter','main'),
 ('phi0893.phi004.perseus-lat2.xml','Horace','Satires','hexameter','main'),
 ('phi0893.phi005.perseus-lat2.xml','Horace','Epistles','hexameter','main'),
 ('phi0690.phi001.perseus-lat2.xml','Virgil','Eclogues','hexameter','main'),
 ('phi0690.phi002.perseus-lat2.xml','Virgil','Georgics','hexameter','main'),
 ('phi0690.phi003.perseus-lat2.xml','Virgil','Aeneid','hexameter','main')]
NS={'t':'http://www.tei-c.org/ns/1.0'}

def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKD',s) if not unicodedata.combining(c)).lower().replace('v','u').replace('j','i')

def tokens(lines,numbers):
    out=[]
    for i,line in enumerate(lines):
        for m in re.finditer(r'[A-Za-z]+',norm(line)):
            w=m.group()
            # Neutralize literal author signatures uniformly in reference and target input.
            signature=bool(re.match(r'^(tibull|properti|horati|uergil|uirgil|nason)',w) or w=='naso')
            out.append({'text':w,'norm':'nomen' if signature else w,'signature_neutralized':signature,'line':i,'source_line':numbers[i]})
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',required=True);ap.add_argument('--targets',required=True);args=ap.parse_args()
    src=Path(args.sources);src.mkdir(parents=True,exist_ok=True)
    docs=[];manifest=[];exclusions=[]
    for fn,author,work,meter,split in SOURCES:
        phi,workid=fn.split('.')[:2];url=f'https://raw.githubusercontent.com/PerseusDL/canonical-latinLit/{REV}/data/{phi}/{workid}/{fn}'
        path=src/fn
        if not path.exists():
            rr=requests.get(url,timeout=60);rr.raise_for_status();path.write_bytes(rr.content)
        root=etree.parse(str(path))
        for tag in ['note','head','speaker','label']:
            etree.strip_elements(root,'{'+NS['t']+'}'+tag,with_tail=False)
        groups=root.xpath('//t:div[@subtype="poem"]',namespaces=NS)
        if not groups:groups=root.xpath('//t:div[@subtype="book" and @n]',namespaces=NS)
        manifest.append({'author':author,'work':work,'file':fn,'url':url,'revision':REV,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        for g in groups:
            ancestors=g.xpath('ancestor::t:div[@subtype="book" and @n]',namespaces=NS)
            book=ancestors[-1].get('n') if ancestors else (g.get('n') if g.get('subtype')=='book' else '')
            part=g.get('n');ref='.'.join(x for x in [book,part if g.get('subtype')=='poem' else ''] if x)
            uid=f'{author} {work} {ref}'
            if author=='Tibullus' and book not in ['1','2']:
                exclusions.append({'id':uid,'reason':'Disputed Book III excluded from references'});continue
            if work=='Amores' and part=='ep':
                exclusions.append({'id':uid,'reason':'Prefatory epigram, not a numbered elegy'});continue
            if work=='Amores' and ref=='3.5':
                exclusions.append({'id':uid,'reason':'Authorship disputed; avoid using as known-author ground truth'});continue
            els=g.xpath('.//t:l',namespaces=NS)
            lines=[' '.join(''.join(x.itertext()).split()) for x in els]
            nums=[x.get('n',str(i+1)) for i,x in enumerate(els)]
            keep=[i for i,l in enumerate(lines) if re.search('[A-Za-z]',norm(l))]
            lines=[lines[i] for i in keep];nums=[nums[i] for i in keep]
            if len(lines)<4:
                exclusions.append({'id':uid,'reason':'Fewer than four verses'});continue
            if len(lines)<=96:ranges=[(0,len(lines))]
            else:
                starts=[0,2*((len(lines)-32)//4),2*((len(lines)-32)//2)]
                ranges=[(s,s+32) for s in starts]
                assert all(ranges[i][1]<=ranges[i+1][0] for i in range(2))
            segments=[]
            for a,b in ranges:
                segments.append({'start_offset':a,'end_offset':b,'source_line_numbers':nums[a:b],
                    'lines':lines[a:b],'tokens':tokens(lines[a:b],nums[a:b])})
            groupref=re.sub(r'[a-z]+$','',ref)
            docs.append({'id':uid,'cv_group':f'{author} {work} {groupref}','author':author,'work':work,'book':book,'reference':ref,'meter':meter,
                'split':split,'source_url':url,'source_total_verses':len(lines),'segments':segments})
    for p in json.loads(Path(args.targets).read_text()):
        docs.append({'id':'Disputed '+p['id'],'cv_group':'Disputed '+p['id'],'author':'Unknown','work':'Book III','book':'3','reference':p['id'],
            'meter':p['verse_form'],'split':'target','source_url':'user PDF','source_total_verses':len(p['lines']),
            'segments':[{'start_offset':0,'end_offset':len(p['lines']),'source_line_numbers':list(range(1,len(p['lines'])+1)),
                'lines':p['lines'],'tokens':tokens(p['lines'],list(range(1,len(p['lines'])+1)))}]})
    assert sum(d['author']=='Tibullus' for d in docs)==16
    assert len({d['id'] for d in docs})==len(docs)
    (OUT/'corpus.json').write_text(json.dumps(docs,indent=2,ensure_ascii=False))
    (OUT/'source_manifest.json').write_text(json.dumps({'sources':manifest,'excluded':exclusions,
        'rules':['References: Tibullus I–II only; no Sulpicia or disputed Heroides.',
        'At most 96 verses per source group; long groups sampled in 3 disjoint spans of 32 at beginning, middle and end.',
        'All passages from a poem, or an epic book, remain in one CV group.',
        'All Tristia poems are held out from CV/training for an Ovid work-transfer diagnostic.',
        'v/u, j/i and diacritics normalized; punctuation omitted; literal author-name signatures neutralized.']},indent=2))
    print('Groups:',dict(Counter((d['author'],d['split']) for d in docs)))
    print('Sampled verses:',dict(Counter({a:sum(len(s['lines']) for d in docs if d['author']==a for s in d['segments']) for a in set(d['author'] for d in docs)})))

if __name__=='__main__':main()
