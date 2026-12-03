import hashlib
from pathlib import Path
import numpy as np
import pytest
from organizer import *

class FakeEmbedder:
    key='test-encoder:v1'
    def encode(self,texts):
        result=[]
        for t in texts:
            v=np.zeros(64)
            for token in norm(t).split(): v[int(hashlib.sha256(token.encode()).hexdigest(),16)%64]+=1
            result.append(unit(v).tolist())
        return result

@pytest.fixture
def setup(tmp_path):
    src=tmp_path/'source'; src.mkdir(); dst=tmp_path/'School'; store=Store(tmp_path/'db.sqlite')
    store.add_course('Economics for Public Policy','EPP',['epp']); store.add_course('Statistics','STATS',['stats']); return src,dst,store,FakeEmbedder()

def pdf(path,text):
    import fitz
    d=fitz.open(); p=d.new_page(); p.insert_text((50,50),text); d.save(path); d.close(); return path

def test_title_and_pdf_content_learning(setup):
    src,dst,s,e=setup; p=pdf(src/'epp_assignment09.pdf','Assignment 09\nTax incidence externalities economic efficiency public policy'); f=s.features(p,e)
    assert 'Tax incidence' in f.excerpt and f.content_vector
    c=classify(f,s.courses(),s.examples(e.key)); assert c['course']==s.courses()[0]['id']; assert c['kind']=='Assignments'
    assert not s.examples(e.key); s.confirm(f,e.key,c['course'],c['kind']); s.close(); s=Store(src.parent/'db.sqlite')
    p2=pdf(src/'mystery.pdf','Assignment 10\nTax incidence externalities economic efficiency public policy'); f2=s.features(p2,e)
    pred=classify(f2,s.courses(),s.examples(e.key)); assert pred['course']==c['course']; assert pred['kind']=='Assignments'; assert 'confirmed neighbor' in pred['reason']; s.close()

def test_moves_and_undo(setup):
    src,dst,s,e=setup; p=src/'epp_assignment09.txt'; p.write_text('tax and policy'); f=s.features(p,e); c=s.courses()[0]; target=destination(dst,c,'Assignments',proposed_name(f,c,'Assignments'))
    assert not dst.exists(); plan=[{'source':str(p),'destination':str(target),'features':f,'course':c['id'],'kind':'Assignments'}]
    batch,result=apply_plan(s,plan,src,dst,e.key); assert 'Moved' in result[0][1]; assert not p.exists() and target.read_text()=='tax and policy'; assert len(s.examples(e.key))==1
    undo=undo_batch(s,batch,src,dst); assert undo[0][1]=='Restored' and p.exists() and not target.exists()

def test_collision_and_modified_source(setup):
    src,dst,s,e=setup; p=src/'epp.txt'; p.write_text('old'); f=s.features(p,e); c=s.courses()[0]; target=destination(dst,c,'Other',p.name); target.parent.mkdir(parents=True); target.write_text('existing')
    plan=[{'source':str(p),'destination':str(target),'features':f,'course':c['id'],'kind':'Other'}]
    _,r=apply_plan(s,plan,src,dst,e.key); assert 'Not completed' in r[0][1] and target.read_text()=='existing' and p.read_text()=='old'; assert not s.examples(e.key)
    target.unlink(); p.write_text('changed'); _,r=apply_plan(s,plan,src,dst,e.key); assert 'changed' in r[0][1] and not target.exists()

def test_symlink_and_escape(setup):
    src,dst,s,e=setup; outside=src.parent/'outside'; outside.mkdir(); dst.mkdir(); (dst/'link').symlink_to(outside,target_is_directory=True)
    with pytest.raises(ValueError): within(dst/'link'/'a.pdf',dst)
    with pytest.raises(ValueError): destination(dst,s.courses()[0],'Other','../bad.pdf')
    (src/'hidden.pdf').symlink_to(outside/'a.pdf'); assert not list(scan(src,dst))

def test_feedback_and_unknown(setup):
    src,dst,s,e=setup; p=src/'epp_assignment1.txt'; p.write_text('tax'); f=s.features(p,e); c=s.courses()[0]; s.confirm(f,e.key,c['id'],'Assignments'); s.reject(f,e.key,c['id'],'Assignments')
    assert not s.examples(e.key); assert classify(f,s.courses(),s.examples(e.key),s.rejected(f.digest,e.key))['course'] is None

def test_scan_excludes_destination(setup):
    src,dst,s,e=setup; dest=src/'School'; dest.mkdir(); (dest/'epp.txt').write_text('x'); (src/'stats.txt').write_text('y'); assert [p.name for p in scan(src,dest)]==['stats.txt']

def test_undo_refuses_changed_destination(setup):
    src,dst,s,e=setup; p=src/'epp.txt'; p.write_text('tax'); f=s.features(p,e); c=s.courses()[0]; target=destination(dst,c,'Other',p.name)
    batch,_=apply_plan(s,[{'source':str(p),'destination':str(target),'features':f,'course':c['id'],'kind':'Other'}],src,dst,e.key)
    target.write_text('modified'); assert 'Not restored' in undo_batch(s,batch,src,dst)[0][1]; assert target.read_text()=='modified' and not p.exists()
