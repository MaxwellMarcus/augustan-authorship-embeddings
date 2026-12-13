"""Rebuild the corpus from the bundled source snapshots. Python 3.11+, lxml.
No network required; author/work metadata never enters model_text.
"""
from pathlib import Path
from collections import Counter,defaultdict
from copy import deepcopy
import json,re,hashlib,unicodedata,shutil
from lxml import etree,html
OUT=Path(__file__).resolve().parent
SRC=OUT/'sources'
NS={'t':'http://www.tei-c.org/ns/1.0'}
REV='8cef51623130f2412da410858e32c322eb796c0a'
CLTK_REV='76229acaf02efd1964ac32009408a90b6f279758'
DOCS=[];MANIFEST=[];AUDIT=[]

def writej(name,x): (OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def jsonl(name,rows): (OUT/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
def norm(s):
 s=''.join(c for c in unicodedata.normalize('NFKD',s) if not unicodedata.combining(c)).lower().replace('v','u').replace('j','i')
 return ' '.join(re.findall('[a-z]+',s))
def modeltext(s):
 return ' '.join('nomen' if re.match(r'^(tibull|properti|horati|uergil|uirgil|nason|gratti|germanic|manili)',w) or w=='naso' else w for w in norm(s).split())
def manifest(fn,url,rights,**kw):
 MANIFEST.append(dict(file='sources/'+fn,url=url,sha256=hashlib.sha256((SRC/fn).read_bytes()).hexdigest(),rights=rights,**kw))
def make_doc(uid,author,work,ref,meter,partition,lines,source,**kw):
 d=dict(id=uid,author=author,work=work,reference=ref,meter=meter,partition=partition,cv_group=re.sub(r'[a-z]+$','',uid),source_file='sources/'+source,lines=lines,**kw)
 DOCS.append(d);return d

def xml_work(fn,author,work,meter,partition='training_pool'):
 root=etree.parse(str(SRC/fn)); phi,wid=fn.split('.')[:2]
 titles=root.xpath('//t:teiHeader//t:sourceDesc//t:title/text()',namespaces=NS)
 avail=[' '.join(x.itertext()) for x in root.xpath('//t:availability',namespaces=NS)]
 manifest(fn,f'https://raw.githubusercontent.com/PerseusDL/canonical-latinLit/{REV}/data/{phi}/{wid}/{fn}', 'Perseus repository CC BY-SA 4.0; see sources/PerseusDL_license.md and README. Original edition and transcription attribution retained in TEI.',revision=REV,edition_titles=titles,source_availability=avail)
 for tag in ['note','head','speaker','label']:
  etree.strip_elements(root,'{'+NS['t']+'}'+tag,with_tail=False)
 # Pick one reading in TEI choice, never concatenate alternatives.
 for choice in root.xpath('//t:choice',namespaces=NS):
  selected=choice.find('t:corr',NS)
  if selected is None:selected=choice.find('t:reg',NS)
  if selected is None:selected=choice[0]
  for child in list(choice):
   if child is not selected:choice.remove(child)
 groups=root.xpath('//t:body//t:div[@subtype="poem"]',namespaces=NS)
 if not groups:groups=root.xpath('//t:body//t:div[@subtype="book" and @type="textpart"]',namespaces=NS)
 if not groups:groups=root.xpath('//t:body',namespaces=NS)
 for g in groups:
  books=g.xpath('ancestor::t:div[@subtype="book" and @type="textpart"]',namespaces=NS)
  book=books[-1].get('n','') if books else (g.get('n','') if g.get('subtype')=='book' else '')
  part=g.get('n','') if g.get('subtype')=='poem' else ''
  ref='.'.join(x for x in [book,part] if x) or 'whole'
  status=partition; notes=[];a=author
  if work in ['Fasti','Ex Ponto','Tristia']:
   status='heldout_work_needs_lineation_review' if work=='Tristia' else 'source_lineation_review'
   notes.append('Source TEI has combined/truncated verse records; entire work withheld until independent lineation validation.')
  if author=='Tibullus' and book=='3':
   AUDIT.append(dict(source=fn,reference=ref,action='exclude alternate edition of target',reason='Use user PDF target text only, including Marsus epitaph.'));continue
  if work=='Amores' and ref=='3.5':status='disputed_challenge';a='Unknown';notes.append('Amores 3.5 disputed; not an Ovid training label.')
  if work=='Heroides' and int(part or 0)>=15:status='disputed_challenge';a='Unknown';notes.append('Conservative quarantine of Heroides 15 and double letters 16–21; authenticity debates differ by poem.')
  lines=[]
  for i,x in enumerate(g.xpath('.//t:l',namespaces=NS)):
   text=' '.join(''.join(x.itertext()).split());n=x.get('n');flags=[]
   if x.xpath('.//t:gap',namespaces=NS) or not norm(text):flags.append('lacuna')
   if x.xpath('.//t:del',namespaces=NS):flags.append('editorially_deleted')
   if x.xpath('.//t:add',namespaces=NS):flags.append('editorially_added')
   if x.get('part'):flags.append('partial_verse_in_source')
   if re.search(r'[\[\]<>†*]',text):flags.append('editorial_or_damage_marker')
   if len(norm(text).split())<4:flags.append('short_or_partial_line')
   if re.search(r'\d',text):flags.append('embedded_nonverse_number')
   if len(norm(text).split())>12:flags.append('long_line_review')
   lines.append(dict(offset=i,source_line=n,text=text,flags=flags))
  # A single combined transmitted work remains one group even when later editors split it.
  make_doc(f'{author}:{work}:{ref}',a,work,ref,meter,status,lines,fn,attributed_author=author,notes=notes,lineation='TEI verse elements',date_scope='Augustan author; Ovid late works can extend to 17/18 CE' if author=='Ovid' else 'Augustan literary period' if author!='Unknown' else 'uncertain')

SPECS=[('phi0660',1,'lat2','Tibullus','Elegies','elegiac'),('phi0620',1,'lat3','Propertius','Elegies','elegiac')]
for i,w,m in [(1,'Eclogues','hexameter'),(2,'Georgics','hexameter'),(3,'Aeneid','hexameter')]:SPECS.append(('phi0690',i,'lat2','Virgil',w,m))
for i,w,m in [(1,'Odes','lyric_mixed'),(2,'Carmen Saeculare','sapphic'),(3,'Epodes','iambic_mixed'),(4,'Satires','hexameter'),(5,'Epistles','hexameter'),(6,'Ars Poetica','hexameter')]:SPECS.append(('phi0893',i,'lat2','Horace',w,m))
for i,w in enumerate(['Amores','Heroides','Medicamina','Ars Amatoria','Remedia Amoris','Metamorphoses','Fasti','Tristia','Ex Ponto','Ibis'],1):SPECS.append(('phi0959',i,'lat2','Ovid',w,'hexameter' if i==6 else 'elegiac'))
for phi,n,ed,a,w,m in SPECS:xml_work(f'{phi}.phi{n:03}.perseus-{ed}.xml',a,w,m,'heldout_work' if w=='Tristia' else 'training_pool')
for n,w,m in [(1,'Dirae','hexameter'),(2,'Lydia','hexameter'),(3,'Culex','hexameter'),(5,'Copa','elegiac'),(6,'Elegiae in Maecenatem','elegiac'),(7,'Ciris','hexameter'),(8,'Priapea (Appendix)','mixed_unverified'),(9,'Catalepton','mixed_unverified'),(11,'Moretum','hexameter'),(12,'Vir Bonus','hexameter'),(13,'De Est et Non','hexameter')]:xml_work(f'phi0692.phi{n:03}.perseus-lat1.xml','Unknown',w,m,'anonymous_challenge')

# CLTK plain text snapshots: keep text and known numeric anchors, repair only
# explicitly enumerated newline wraps. No inferred verse numbers enter training.
STARTS={'grattius.txt':'Dona cano','germanicus.txt':'Ab Iove','manilius1.txt':'Carmine divinas','manilius2.txt':'Maximus Iliacae','manilius3.txt':'In nova','manilius4.txt':'Quid tam','manilius5.txt':'Hic alius'}
for fn,start in STARTS.items():
 a='Grattius' if fn.startswith('gratt') else 'Germanicus' if fn.startswith('german') else 'Manilius'
 w='Cynegetica' if a=='Grattius' else 'Aratea' if a=='Germanicus' else 'Astronomica'
 raw=(SRC/fn).read_text().splitlines();begin=next(i for i,s in enumerate(raw) if s.strip().startswith(start));end=next(i for i,s in enumerate(raw) if i>begin and s.strip() in ['The Miscellany','Manilius'])
 rows=[]
 wraps={'est"'} if a=='Grattius' else {'creentur,','summis','rotundae','aestu.','orbis,','caeli','barbae'} if fn=='manilius1.txt' else set()
 for lineno,s in enumerate(raw[begin:end],begin+1):
  s=s.strip()
  if not s:continue
  if re.fullmatch(r'\d+',s):
   rows[-1]['source_line']=s;continue
  if s in wraps:
   rows[-1]['text']+=' '+s;AUDIT.append(dict(source=fn,raw_line=lineno,action='join source newline wrap',text=s));continue
  if not re.search('[A-Za-z]',s):
   rows.append(dict(offset=len(rows),source_line=None,text=s,flags=['lacuna'],raw_file_line=lineno));continue
  lead=re.match(r'^\[(\d+[ab]?)\]\s*',s);tail=re.search(r'\s+(\d+[ab]?)$',s)
  n=lead.group(1) if lead else tail.group(1) if tail else None
  if tail:s=s[:tail.start()]
  if lead:s=s[lead.end():]
  flags=[]
  if re.search(r'[\[\]<>*†]',s):flags.append('editorial_or_damage_marker')
  if len(norm(s).split())<4:flags.append('short_or_partial_line')
  rows.append(dict(offset=len(rows),source_line=n,text=s,flags=flags,raw_file_line=lineno))
 # Validate and interpolate between numbered anchors only when exactly consecutive.
 for i,row in enumerate(rows):
  if row['source_line'] and row['source_line'].isdigit():
   n=int(row['source_line']);j=i-1
   while j>=0 and rows[j]['source_line'] is None:
    if 'lacuna' in rows[j]['flags']:break
    rows[j]['source_line']=str(n-(i-j));j-=1
 # Final unnumbered run can be extended from the last reliable integer anchor.
 for i,row in enumerate(rows):
  if row['source_line'] is None and i and rows[i-1]['source_line'] and rows[i-1]['source_line'].isdigit() and 'lacuna' not in row['flags']:
   row['source_line']=str(int(rows[i-1]['source_line'])+1)
 status='unseen_author_test' if a=='Grattius' else 'supplemental_date_and_lineation_review'
 if a=='Grattius':
  # Final asterisk separator is not a verse.
  while rows and 'lacuna' in rows[-1]['flags']:rows.pop()
  assert len(rows)==541, len(rows)
  assert [x['source_line'] for x in rows]==[str(i) for i in range(1,542)]
 ref=re.search(r'(\d)',fn).group(1) if a=='Manilius' else 'whole'
 make_doc(f'{a}:{w}:{ref}',a,w,ref,'hexameter',status,rows,fn,lineation='Numbered anchors plus documented wrap repairs' if a=='Grattius' else 'Provisional plain-text verse records; verify before training',date_scope='Augustan' if a=='Grattius' else 'Augustan/Tiberian boundary; not strict Augustan ground truth',notes=['Germanicus prognostic fragments not present in this source.'] if a=='Germanicus' else [])
 manifest(fn,f'https://raw.githubusercontent.com/cltk/latin_text_latin_library/{CLTK_REV}/{fn}','CLTK repository Public Domain Mark 1.0; sources/cltk_LICENSE.md. Source attribution retained.',revision=CLTK_REV)

# Gallus: separate surviving witnesses; never label Virgil Eclogue 10 quotations as Gallus ground truth.
for n in [1,2,3]:manifest(f'gal_fra{n}.html',f'https://www2.hs-augsburg.de/~harsch/Chronologia/Lsante01/Gallus/gal_fra{n}.html','Ancient verse; modern editorial reconstruction retained as source text, no blanket open license asserted.')
line='uno tellures dividit amne duas'
make_doc('Gallus:fragments:1','Gallus','Fragments','1','isolated_pentameter','fragment_challenge',[dict(offset=0,source_line='1',text=line,flags=['fragment'])],'gal_fra1.html',lineation='Quotation extracted from Vibius Sequester witness')
h=html.fromstring((SRC/'gal_fra2.html').read_bytes());hs=h.xpath('//h3');texts=[' '.join((x.text or '').split()) for x in hs]
texts=[s for s in texts if s][:9]
assert len(texts)==9
# Papyrus has an isolated pentameter, then two four-line units; retain that grouping.
for label,inds in [('2a',[0]),('2b',[1,2,3,4]),('2c',[5,6,7,8])]:
 make_doc(f'Gallus:fragments:{label}','Gallus','Fragments',label,'elegiac' if label!='2a' else 'isolated_pentameter','fragment_challenge',[dict(offset=j,source_line=str(i+1),text=texts[i],flags=['fragment']+(['damaged_or_reconstructed'] if re.search(r'[\[\].]',texts[i].rstrip('.')) else [])) for j,i in enumerate(inds)],'gal_fra2.html',lineation='Papyrus group boundaries; not nine lines of one continuous poem')
AUDIT.append(dict(source='gal_fra3.html',action='not a separate Gallus document',reason='Four Virgil Eclogue 10 verses attributed by Servius to Gallus: contested quotation, duplicate of Virgil.'))
# Additional small-author witnesses: quotations alone, never prose or witness-author labels.
for fn in ['phi1014.phi003.perseus-lat1.xml','phi1017.phi015.perseus-lat2.xml']:
 phi,wid=fn.split('.')[:2]
 manifest(fn,f'https://raw.githubusercontent.com/PerseusDL/canonical-latinLit/{REV}/data/{phi}/{wid}/{fn}','Perseus source availability retained in TEI; public-domain ancient quotation.',revision=REV)
manifest('seneca.suasoriae.txt',f'https://raw.githubusercontent.com/cltk/latin_text_latin_library/{CLTK_REV}/seneca.suasoriae.txt','CLTK repository Public Domain Mark 1.0; sources/cltk_LICENSE.md.',revision=CLTK_REV)
def fragment(a,ref,lines,fn,meter='hexameter',notes=None):
 return make_doc(f'{a}:Fragments:{ref}',a,'Fragments',ref,meter,'fragment_challenge',[dict(offset=i,source_line=str(i+1),text=t,flags=['fragment']) for i,t in enumerate(lines)],fn,lineation='Witness quotation; lineation review needed before quantitative use',notes=notes or [])
r=etree.parse(str(SRC/'phi1014.phi003.perseus-lat1.xml'))
etree.strip_elements(r,'{'+NS['t']+'}note',with_tail=False)
q=r.xpath('//t:div[@subtype="chapter" and @n="1"]/t:div[@subtype="section" and @n="15"]//t:quote',namespaces=NS)[0]
# lb tags in this old transcription can include physical wrapping: preserve and flag.
qs=etree.tostring(q,encoding='unicode');chunks=re.split(r'<lb[^>]*/>',qs)
ls=[]
for chunk in chunks:
 text=' '.join(re.sub('<[^>]+>','',chunk).split())
 if text:ls.append(text)
for i in range(len(ls)-1,0,-1):
 if ls[i]=='fata marinis':ls[i-1]+=' '+ls.pop(i)
fragment('Albinovanus Pedo','Seneca Suasoriae 1.15',ls,'phi1014.phi003.perseus-lat1.xml',notes=['Germanicus expedition context: date extends into Tiberian period; not strict Augustan control.'])
t=(SRC/'seneca.suasoriae.txt').read_text();begin=t.index('oraque magnanimum');end=t.index('sub umbras.',begin)+len('sub umbras.')
ls=[x.strip() for x in t[begin:end].splitlines() if x.strip()]
fragment('Cornelius Severus','Seneca Suasoriae 6.26',ls,'seneca.suasoriae.txt',notes=['CLTK witness contains 25 displayed verse lines; alternate Perseus transcription omits Quid favor... line. Retained as fragment challenge only.'])
fragment('Cornelius Severus','Seneca Suasoriae 2.12',['stratique per herbam',"'hic meus est' dixere 'dies'."],'seneca.suasoriae.txt',notes=['Two partial verse quotations.'])
line='Deflendus Cicero est Latiaeque silentia linguae.'
assert line in t
fragment('Sextilius Ena','Seneca Suasoriae 6.27',[line],'seneca.suasoriae.txt')
r=etree.parse(str(SRC/'phi1017.phi015.perseus-lat2.xml'));etree.strip_elements(r,'{'+NS['t']+'}note',with_tail=False)
for letter,section,meter in [('92','35','hexameter'),('101','11','mixed_unverified')]:
 els=r.xpath(f'//t:div[@subtype="letter" and @n="{letter}"]/t:div[@subtype="section" and @n="{section}"]//t:l',namespaces=NS)
 fragment('Maecenas',f'Seneca Epistles {letter}.{section}',[' '.join(''.join(x.itertext()).split()) for x in els],'phi1017.phi015.perseus-lat2.xml',meter)

# Actual target corpus from the user PDF; includes original ordering/line labels.
for p in json.loads((SRC/'target_poems.json').read_text()):
 make_doc('Target:'+p['id'],'Unknown','Corpus Tibullianum III',p['id'],p['verse_form'],'target_only',[dict(offset=i,source_line=str(i+1),text=t,flags=[]) for i,t in enumerate(p['lines'])],'target_poems.json',lineation='Previously extracted user PDF; offsets retained, not independent critical edition',notes=['Never train or tune on this document.'])
manifest('target_poems.json','User-provided Tibullus Book III.pdf; previously extracted in this project','User-provided research input, not asserted redistributable.')

# Detect shared complete verses and exact duplicate pair inputs across authors.
verseowners=defaultdict(set);versegroups=defaultdict(set)
for d in DOCS:
 for row in d['lines']:
  if len(norm(row['text']).split())>=4:
   verseowners[norm(row['text'])].add(d['author'] if d['partition']!='target_only' else 'TARGET')
   versegroups[norm(row['text'])].add(d['cv_group'])
PAIRS=[];invalid=Counter()
for d in DOCS:
 rows=d['lines'];used=set()
 for i in range(len(rows)-1):
  x,y=rows[i:i+2];sx,sy=x['source_line'],y['source_line']
  if i in used or i+1 in used:continue
  # Elegy follows odd/even source numbering, except Gallus's explicitly grouped papyrus.
  regular=sx is not None and sy is not None and sx.isdigit() and sy.isdigit() and int(sy)==int(sx)+1
  phase=(int(sx)%2==1) if regular else False
  if d['author']=='Gallus':phase=i%2==0
  if not regular or not phase:continue
  used.update([i,i+1]);flags=sorted(set(x['flags']+y['flags']))
  shared=[row['source_line'] for row in [x,y] if len(verseowners[norm(row['text'])])>1]
  if shared:flags.append('shared_verse_across_authors_or_target')
  if any(len(versegroups[norm(row['text'])])>1 for row in [x,y]):flags.append('shared_verse_across_documents')
  acceptable_meter=d['meter'] in ['elegiac','hexameter']
  ready=d['partition']=='training_pool' and acceptable_meter and not flags
  txt='\n'.join(row['text'] for row in [x,y]);model='\n'.join(modeltext(row['text']) for row in [x,y])
  PAIRS.append(dict(id=d['id']+':'+sx+'-'+sy,document_id=d['id'],cv_group=d['cv_group'],author=d['author'],work=d['work'],meter=d['meter'],partition=d['partition'],line_offsets=[i,i+1],source_lines=[sx,sy],text=txt,model_text=model,quality_flags=flags,training_eligible=ready,normalized_sha256=hashlib.sha256(model.encode()).hexdigest()))
 bynum=Counter(row['source_line'] for row in rows if row['source_line'] is not None)
 duplicate_nums=[n for n,c in bynum.items() if c>1]
 if duplicate_nums:AUDIT.append(dict(document=d['id'],action='duplicate source line labels',labels=duplicate_nums))
 # Numbering anomalies are retained for review and not silently repaired.
 for i in range(len(rows)-1):
  s,t=rows[i]['source_line'],rows[i+1]['source_line']
  if s and t and s.isdigit() and t.isdigit() and int(t)!=int(s)+1:
   AUDIT.append(dict(document=d['id'],action='numbering discontinuity',from_line=s,to_line=t))
 dupset=set(duplicate_nums)
 if dupset:
  for p in PAIRS:
   if p['document_id']==d['id'] and any(s in dupset for s in p['source_lines']):p['quality_flags'].append('duplicate_line_number');p['training_eligible']=False
hashgroups=defaultdict(list)
for p in PAIRS:hashgroups[p['normalized_sha256']].append(p)
for group in hashgroups.values():
 if len(group)>1:
  for p in group:p['quality_flags'].append('duplicate_pair_input');p['training_eligible']=False
assert len({d['id'] for d in DOCS})==len(DOCS)
assert all(p['partition']=='training_pool' and p['author'] not in ['Unknown','Gallus','Grattius','Manilius','Germanicus'] for p in PAIRS if p['training_eligible'])
# Pair IDs may repeat when source numbering is duplicated. Offsets disambiguate.
for p in PAIRS:p['id']+='@'+str(p['line_offsets'][0])
assert len({p['id'] for p in PAIRS})==len(PAIRS)
jsonl('documents.jsonl',DOCS);jsonl('line_pairs.jsonl',PAIRS);jsonl('training_pool.jsonl',[p for p in PAIRS if p['training_eligible']]);writej('source_manifest.json',MANIFEST);writej('quality_audit.json',AUDIT)
summary=[]
for a in sorted(set(d['author'] for d in DOCS)):
 ds=[d for d in DOCS if d['author']==a];ps=[p for p in PAIRS if p['author']==a]
 summary.append(dict(author=a,documents=len(ds),verse_records=sum(len(d['lines']) for d in ds),pairs=len(ps),training_pairs=sum(p['training_eligible'] for p in ps),partitions=dict(Counter(d['partition'] for d in ds))))
writej('inventory.json',dict(authors=summary,documents=len(DOCS),verse_records=sum(len(d['lines']) for d in DOCS),pairs=len(PAIRS),training_pairs=sum(p['training_eligible'] for p in PAIRS),pair_flags=dict(Counter(f for p in PAIRS for f in p['quality_flags'])),audit_events=len(AUDIT),source_snapshots=len(MANIFEST)))
print(json.dumps(summary,indent=2))
