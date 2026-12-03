"""Local academic document classification. All model outputs are proposals."""
from __future__ import annotations
import hashlib, json, re, sqlite3, os, shutil, uuid, unicodedata
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from datetime import datetime, timezone
import numpy as np

KINDS = ['Assignments','Lectures','Problem Sets','Readings','Notes','Exams and Reviews','Syllabus','Other']
EXTENSIONS = {'.pdf','.docx','.pptx','.xlsx','.txt','.md','.csv','.r','.py','.ipynb','.jpg','.jpeg','.png','.tif','.tiff','.webp'}
KIND_RULES = {
 'Problem Sets': r'\b(?:problem\s*sets?(?:\s*\d+)?|ps\s*\d+)\b',
 'Exams and Reviews': r'\b(?:exams?|midterms?|finals?|reviews?|practice\s*test|quiz(?:zes)?)\b',
 'Syllabus': r'\b(?:syllabus|syllabi)\b', 'Assignments': r'\b(?:assignments?(?:\s*\d+)?|homework(?:\s*\d+)?|hw\s*\d+)\b',
 'Lectures': r'\b(?:lectures?(?:\s*\d+)?|slides?(?:\s*\d+)?|l\s*\d+)\b', 'Readings': r'\b(?:readings?|articles?|chapters?)\b', 'Notes': r'\bnotes?\b'}

def now(): return datetime.now(timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def norm(s):
    s=unicodedata.normalize('NFKC',s).lower()
    return ' '.join(re.findall(r'[^\W_]+',s,flags=re.UNICODE))
def pattern(s):
    s=re.sub(r'\s*\(\d+\)$','',s)
    return re.sub(r'\d+','#',norm(s))
def tokens(s): return set(norm(s).split())
def alias_hit(text, aliases):
    n=' '+norm(text)+' '
    return any(' '+norm(a)+' ' in n for a in aliases if norm(a))
def unit(x):
    x=np.asarray(x,dtype=np.float32); d=np.linalg.norm(x)
    return x/d if d else x

def cosine(a,b):
    if not a or not b or len(a)!=len(b): return 0.
    return float(np.clip(np.dot(unit(a),unit(b)),0,1))
def jac(a,b): return len(a&b)/len(a|b) if a|b else 0.
def clean_component(s):
    s=str(s).strip()
    if not s or s in {'.','..'} or any(c in s for c in '/\\\x00') or any(ord(c)<32 for c in s):
        raise ValueError(f'Unsafe path component: {s!r}')
    return s

@dataclass
class Features:
    digest: str
    filename: str
    title: str
    excerpt: str
    pattern: str
    name_vector: list
    title_vector: list
    content_vector: list
    structural: list
    warnings: list

class Embedder:
    def __init__(self, model='sentence-transformers/all-MiniLM-L6-v2', local_only=False):
        from sentence_transformers import SentenceTransformer
        self.model=SentenceTransformer(model, local_files_only=local_only, trust_remote_code=False)
        self.key=f'{model}:features-v1'
    def encode(self, texts):
        return self.model.encode(texts,normalize_embeddings=True,show_progress_bar=False).tolist()

def extract(path, ocr=False):
    """Return text segments, title, structural features, warnings; no document execution."""
    ext=path.suffix.lower(); segments=[]; title=''; warnings=[]; pages=0; figures=0; recurring=0; layout=[]
    try:
        if ext=='.pdf':
            import fitz
            with fitz.open(path) as doc:
                if doc.needs_pass: raise ValueError('Password-protected PDF')
                title=(doc.metadata or {}).get('title') or ''; pages=len(doc); heads=[]; layout=[]
                for p in doc:
                    t=p.get_text('text',sort=True); figures+=len(p.get_images(full=True))
                    if len(t.strip())<30 and ocr:
                        try: t=p.get_text(textpage=p.get_textpage_ocr(dpi=150,full=True))
                        except Exception as e: warnings.append(f'PDF OCR failed on page {p.number+1}: {e}')
                    segments.append(t)
                    lines=[x.strip() for x in t.splitlines() if x.strip()]
                    if lines: heads.append(norm(lines[0])[:120])
                    blocks=p.get_text('blocks'); layout.append(len(blocks))
                recurring=max(Counter(heads).values(),default=0)/max(pages,1)
        elif ext=='.docx':
            from docx import Document
            d=Document(path); title=d.core_properties.title or ''; segments=[p.text for p in d.paragraphs]; segments += [' '.join(c.text for c in r.cells) for t in d.tables for r in t.rows]; figures=len(d.inline_shapes)
        elif ext=='.pptx':
            from pptx import Presentation
            d=Presentation(path); title=d.core_properties.title or ''; pages=len(d.slides)
            for slide in d.slides:
                segments.append('\n'.join(s.text for s in slide.shapes if s.has_text_frame)); figures+=sum(s.shape_type==13 for s in slide.shapes)
        elif ext=='.xlsx':
            from openpyxl import load_workbook
            d=load_workbook(path,read_only=True,data_only=True)
            try:
                title=d.properties.title or ''; pages=len(d.worksheets)
                for sheet in d.worksheets:
                    segments.append(sheet.title+'\n'+'\n'.join(' '.join(str(c) for c in row if c is not None) for row in sheet.iter_rows(max_row=min(sheet.max_row or 200,200),max_col=min(sheet.max_column or 40,40),values_only=True)))
            finally: d.close()
            warnings.append('Spreadsheet extraction limited to first 200 rows / 40 columns per sheet')
        elif ext in {'.jpg','.jpeg','.png','.tif','.tiff','.webp'}:
            if ocr:
                import pytesseract
                from PIL import Image
                with Image.open(path) as im: segments=[pytesseract.image_to_string(im)]
            else: warnings.append('Image OCR is disabled')
        elif ext=='.ipynb':
            d=json.loads(path.read_text(errors='replace')); segments=[''.join(c.get('source',[])) for c in d.get('cells',[])]
        else:
            with path.open('r',encoding='utf-8',errors='replace') as f: segments=[f.read(1_000_000)]
    except Exception as e: warnings.append(f'Extraction error: {e}')
    text='\n'.join(segments); lines=[l.strip() for l in text.splitlines() if l.strip()]
    if not title and lines: title=lines[0][:180]
    if not text.strip(): warnings.append('No readable content; title/filename evidence only')
    # bounded, normalized structure: length, page count, figures/page, question markers, math, repeated header, text blocks
    words=len(text.split()); questions=len(re.findall(r'(?m)^\s*(?:\d+[.)]|[a-z][.)]|question\s+\d+)',text,re.I)); math=len(re.findall(r'[∑∫√σμχ±=≤≥]',text))
    structure=[min(np.log1p(words)/12,1),min(np.log1p(pages)/6,1),min(figures/max(pages,1)/5,1),min(questions/max(words,1)*30,1),min(math/max(words,1)*20,1),recurring,min(float(np.mean(layout))/20,1) if layout else 0.]
    return text,title,[float(x) for x in structure],warnings

def featurize(path, digest, embedder, ocr=False):
    text,title,structure,warnings=extract(path,ocr)
    words=text.split(); chunks=[' '.join(words[i:i+180]) for i in range(0,len(words),150)]
    # Uniform sample over long documents; retain first and last chunks.
    if len(chunks)>96: chunks=[chunks[i] for i in np.linspace(0,len(chunks)-1,96,dtype=int)]; warnings.append('Long document: sampled 96 text chunks')
    inputs=[norm(path.stem) or path.stem,title or '']+chunks
    # Avoid embedding empty title as evidence; one model call for throughput.
    vecs=embedder.encode(inputs)
    content=unit(np.mean(np.asarray(vecs[2:]),axis=0)).tolist() if chunks else []
    return Features(digest,path.name,title,text[:1200],pattern(path.stem),vecs[0],vecs[1] if title else [],content,structure,warnings)

class Store:
    def __init__(self, path):
        self.path=Path(path).expanduser(); self.path.parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.path); self.db.row_factory=sqlite3.Row
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS courses(id INTEGER PRIMARY KEY, name TEXT NOT NULL, abbreviation TEXT NOT NULL, aliases TEXT NOT NULL, year TEXT NOT NULL DEFAULT '', term TEXT NOT NULL DEFAULT '', UNIQUE(name,year,term));
        CREATE TABLE IF NOT EXISTS features(cachekey TEXT PRIMARY KEY, data TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS examples(digest TEXT NOT NULL, model TEXT NOT NULL, course INTEGER NOT NULL, kind TEXT NOT NULL, data TEXT NOT NULL, updated TEXT NOT NULL, PRIMARY KEY(digest,model));
        CREATE TABLE IF NOT EXISTS feedback(id INTEGER PRIMARY KEY, digest TEXT, model TEXT, action TEXT, course INTEGER, kind TEXT, updated TEXT);
        CREATE TABLE IF NOT EXISTS moves(id INTEGER PRIMARY KEY, batch TEXT, src TEXT, dst TEXT, digest TEXT, state TEXT, updated TEXT);
        '''); self.db.commit()
    def add_course(self,name,abbr,aliases,year='',term=''):
        name=clean_component(name); abbr=clean_component(abbr); year=clean_component(year) if year else ''; term=clean_component(term) if term else ''
        if bool(year)!=bool(term): raise ValueError('Supply both academic year and term, or neither.')
        self.db.execute('INSERT INTO courses(name,abbreviation,aliases,year,term) VALUES(?,?,?,?,?) ON CONFLICT(name,year,term) DO UPDATE SET abbreviation=excluded.abbreviation,aliases=excluded.aliases',(name,abbr,json.dumps(list(dict.fromkeys([name,abbr]+list(aliases)))),year,term)); self.db.commit()
    def courses(self):
        return [dict(r)|{'aliases':json.loads(r['aliases'])} for r in self.db.execute('SELECT * FROM courses ORDER BY name,term')]
    def features(self,path,embedder,ocr=False):
        digest=sha(path); k=json.dumps([digest,path.name,embedder.key,bool(ocr)])
        row=self.db.execute('SELECT data FROM features WHERE cachekey=?',(k,)).fetchone()
        if row: return Features(**json.loads(row[0]))
        f=featurize(path,digest,embedder,ocr)
        if sha(path)!=digest: raise ValueError('File changed during analysis')
        self.db.execute('INSERT OR REPLACE INTO features VALUES(?,?)',(k,json.dumps(asdict(f)))); self.db.commit(); return f
    def examples(self,model):
        return [(r['course'],r['kind'],Features(**json.loads(r['data']))) for r in self.db.execute('SELECT * FROM examples WHERE model=?',(model,))]
    def confirm(self,f,model,course,kind):
        if course not in {c['id'] for c in self.courses()} or kind not in KINDS: raise ValueError('Invalid confirmed label')
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO examples VALUES(?,?,?,?,?,?)',(f.digest,model,course,kind,json.dumps(asdict(f)),now()))
            self.db.execute('INSERT INTO feedback(digest,model,action,course,kind,updated) VALUES(?,?,?,?,?,?)',(f.digest,model,'confirm',course,kind,now()))
    def reject(self,f,model,course,kind):
        with self.db:
            self.db.execute('DELETE FROM examples WHERE digest=? AND model=? AND course=? AND kind=?',(f.digest,model,course,kind))
            self.db.execute('INSERT INTO feedback(digest,model,action,course,kind,updated) VALUES(?,?,?,?,?,?)',(f.digest,model,'reject',course,kind,now()))
    def rejected(self,digest,model):
        rows=self.db.execute('SELECT action,course,kind FROM feedback WHERE digest=? AND model=? ORDER BY id',(digest,model)); result=set()
        for r in rows:
            pair=(r['course'],r['kind']); result.add(pair) if r['action']=='reject' else result.discard(pair)
        return result
    def close(self): self.db.close()

def similarity(a,b):
    parts={'filename embedding':cosine(a.name_vector,b.name_vector),'filename pattern':max(float(a.pattern==b.pattern),jac(tokens(a.pattern),tokens(b.pattern))),'title':cosine(a.title_vector,b.title_vector),'content':cosine(a.content_vector,b.content_vector),'structure':max(0.,1-float(np.mean(np.abs(np.asarray(a.structural)-np.asarray(b.structural)))))}
    weights={'filename embedding':.17,'filename pattern':.23,'title':.12,'content':.40,'structure':.08}
    if not a.content_vector or not b.content_vector: weights['content']=0
    if not a.title_vector or not b.title_vector: weights['title']=0
    # Don't renormalize missing evidence to avoid overconfidence.
    return sum(parts[k]*weights[k] for k in parts),parts

def kind_guess(f, matches):
    # Filename/internal heading first; then confirmed document type neighbors.
    for k,r in KIND_RULES.items():
        if re.search(r,norm(Path(f.filename).stem)): return k
    for k,r in KIND_RULES.items():
        if re.search(r,norm(f.title)): return k
    votes=Counter()
    for s,k,_ in matches[:5]: votes[k]+=s**3
    return votes.most_common(1)[0][0] if votes and matches[0][0]>=.42 else 'Other'

def classify(f,courses,examples,rejected=()):
    exact=[(c,k) for c,k,x in examples if x.digest==f.digest]
    if exact:
        c,k=exact[0]; return {'course':c,'kind':k,'score':1.,'reason':'Previously confirmed identical content','review':False}
    ranks=[]
    for c in courses:
        matches=[]
        for cid,k,x in examples:
            if cid==c['id']:
                s,parts=similarity(f,x); matches.append((s,k,x.filename))
        matches.sort(reverse=True); nearest=matches[:3]
        filename=alias_hit(Path(f.filename).stem,c['aliases']); heading=alias_hit(f.title,c['aliases'])
        # Confirmed neighbor similarity, not the whole corpus average; explicit labels are strong but not conclusive.
        learned=(.75*nearest[0][0]+.25*np.mean([x[0] for x in nearest])) if nearest else 0.
        score=max(float(learned),.83 if filename else 0.,.76 if heading else 0.)
        if (filename or heading) and nearest: score=min(.99,score+.08*float(learned))
        # term tokens are supplemental, never infer a date from filesystem metadata.
        m=re.fullmatch(r'(Fall|Spring|Summer|Winter)\s+(\d{4})',c['term'],re.I)
        if m:
            short=m[1][0].lower()+m[2][-2:]; termtokens=tokens(Path(f.filename).stem+' '+f.title)
            if short in termtokens or norm(c['term']) in norm(f.filename+' '+f.title): score=min(.99,score+.06) if score else 0.
        k=kind_guess(f,matches)
        if (c['id'],k) in rejected: continue
        reason=[]
        if filename: reason.append('course alias in filename')
        if heading: reason.append('course alias in internal title')
        if nearest: reason.append(f'confirmed neighbor: {nearest[0][2]} ({nearest[0][0]:.2f} hybrid similarity)')
        content_match=max((cosine(f.content_vector,x.content_vector) for cid,_,x in examples if cid==c['id']),default=0.)
        ranks.append((score,c['id'],k,'; '.join(reason) or 'No matching evidence',filename or heading,float(learned),content_match))
    ranks.sort(reverse=True)
    if not ranks or ranks[0][0]<.42: return {'course':None,'kind':kind_guess(f,[]),'score':ranks[0][0] if ranks else 0.,'reason':'Insufficient evidence','review':True}
    s,c,k,why,explicit,learned,content_match=ranks[0]; margin=s-ranks[1][0] if len(ranks)>1 else s
    conflict=any(x[1]!=c and ((explicit and x[6]>=.70 and x[6]>content_match+.18) or (not explicit and x[4])) for x in ranks[1:])
    review=s<.80 or margin<.12 or conflict or bool(f.warnings) or k=='Other'
    if margin<.12: why+='; competing course scores close'
    if conflict: why+='; filename/content evidence may conflict'
    if f.warnings: why+='; '+'; '.join(f.warnings)
    return {'course':c,'kind':k,'score':float(s),'reason':why,'review':review}

def cluster_unknown(items):
    """Propose related groups, never automatically create a course."""
    if len(items)<2: return {}
    from sklearn.cluster import DBSCAN
    n=len(items); dist=np.zeros((n,n))
    for i in range(n):
        for j in range(i): dist[i,j]=dist[j,i]=1-similarity(items[i][1],items[j][1])[0]
    labels=DBSCAN(eps=.48,min_samples=2,metric='precomputed').fit_predict(dist)
    return {items[i][0]:f'Possible course group {int(label)+1}' for i,label in enumerate(labels) if label>=0}

def scan(root,dest):
    root=Path(root).expanduser().resolve(strict=True); dest=Path(dest).expanduser().resolve()
    if root==dest: raise ValueError('Source and destination must be different folders.')
    if not root.is_dir(): raise ValueError('Source must be a folder.')
    for base,dirs,files in os.walk(root,followlinks=False):
        b=Path(base); dirs[:]=[d for d in dirs if not (b/d).is_symlink() and not d.startswith('.') and (b/d).resolve()!=dest]
        for name in sorted(files):
            p=b/name
            if not name.startswith('.') and not p.is_symlink() and p.is_file() and p.suffix.lower() in EXTENSIONS: yield p

def proposed_name(f,c,kind):
    stem=Path(f.filename).stem; ext=Path(f.filename).suffix
    m=re.search(r'(?i)(?:assignment|lecture|problem[ _-]*set|\bps|\bl|\bhw)[ _-]*(\d+)',stem.replace('_',' '))
    label={'Assignments':'Assignment','Lectures':'Lecture','Problem Sets':'Problem Set','Readings':'Reading','Notes':'Notes','Exams and Reviews':'Exam or Review','Syllabus':'Syllabus','Other':'Document'}[kind]
    return f"{c['abbreviation']} - {label} {int(m[1]):02d}{ext}" if m else f.filename

def destination(root,c,kind,name):
    if kind not in KINDS: raise ValueError('Unknown document type')
    parts=([c['year'],c['term']] if c['year'] and c['term'] else ['Unspecified Term'])+[c['name'],kind,name]
    return Path(root).expanduser().resolve().joinpath(*(clean_component(x) for x in parts))

def within(p,root):
    p=Path(p).absolute(); root=Path(root).resolve()
    if not p.resolve().is_relative_to(root) or not p.is_relative_to(root): raise ValueError(f'Path escapes authorized root: {p}')
    if any(q.is_symlink() for q in [p,*p.parents] if q==root or q.is_relative_to(root)): raise ValueError(f'Symlink path refused: {p}')
    return p

def exclusive_transfer(src,dst,digest):
    """Copy without overwrite, verify, then remove original. A crash can leave two copies, not zero."""
    if not src.is_file() or src.is_symlink() or sha(src)!=digest: raise ValueError('Source missing or changed since preview')
    if dst.exists() or dst.is_symlink(): raise FileExistsError(dst)
    dst.parent.mkdir(parents=True,exist_ok=True)
    created=False
    try:
        with src.open('rb') as inp, dst.open('xb') as out:
            created=True; shutil.copyfileobj(inp,out); out.flush(); os.fsync(out.fileno())
        shutil.copystat(src,dst)
        if sha(dst)!=digest or sha(src)!=digest: raise ValueError('Transfer verification failed')
    except Exception:
        if created: dst.unlink(missing_ok=True)
        raise
    # If unlink fails, retain both copies. Transaction is recoverable manually.
    src.unlink()

def apply_plan(store,plan,source_root,dest_root,model):
    batch=uuid.uuid4().hex; results=[]
    for item in plan:
        src=Path(item['source']); dst=Path(item['destination']); f=item['features']; mid=None
        try:
            src=within(src,source_root); dst=within(dst,dest_root)
            if src==dst or src.suffix!=dst.suffix: raise ValueError('Same path or changed extension')
            with store.db:
                cur=store.db.execute('INSERT INTO moves(batch,src,dst,digest,state,updated) VALUES(?,?,?,?,?,?)',(batch,str(src),str(dst),f.digest,'pending',now())); mid=cur.lastrowid
            exclusive_transfer(src,dst,f.digest)
            with store.db: store.db.execute('UPDATE moves SET state=?,updated=? WHERE id=?',('applied',now(),mid))
            store.confirm(f,model,item['course'],item['kind']); results.append((str(src),'Moved and learned'))
        except Exception as e:
            if mid is not None:
                row=store.db.execute('SELECT state FROM moves WHERE id=?',(mid,)).fetchone()
                if row[0]=='pending':
                    with store.db: store.db.execute('UPDATE moves SET state=?,updated=? WHERE id=?',('needs_check',now(),mid))
            results.append((str(src),f'Not completed: {e}'))
    return batch,results

def undo_batch(store,batch,source_root,dest_root):
    results=[]
    for r in store.db.execute("SELECT * FROM moves WHERE batch=? AND state='applied' ORDER BY id DESC",(batch,)).fetchall():
        try:
            src=within(r['dst'],dest_root); dst=within(r['src'],source_root)
            exclusive_transfer(src,dst,r['digest'])
            with store.db: store.db.execute('UPDATE moves SET state=?,updated=? WHERE id=?',('undone',now(),r['id']))
            results.append((r['src'],'Restored'))
        except Exception as e: results.append((r['src'],f'Not restored: {e}'))
    return results
