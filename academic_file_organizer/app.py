"""Run with: streamlit run app.py. Local review interface."""
from pathlib import Path
from collections import Counter
import pandas as pd
import streamlit as st
from organizer import (Store, Embedder, KINDS, scan, classify, cluster_unknown,
                       proposed_name, destination, apply_plan, undo_batch, within, sha)

st.set_page_config(page_title='Academic File Organizer',layout='wide')
st.title('Academic File Organizer')
st.caption('Local semantic classification · persistent learning · review before moving')
DB=Path.home()/'.academic-file-organizer'/'knowledge.sqlite3'
store=Store(DB)
@st.cache_resource(show_spinner=False)
def load_model(model,local_only): return Embedder(model,local_only)

with st.sidebar:
    st.header('Directories')
    source=st.text_input('Source folder',str(Path.home()/'Downloads'))
    dest=st.text_input('Organized school folder',str(Path.home()/'Documents'/'School'))
    rename=st.checkbox('Propose standardized filenames',False)
    ocr=st.checkbox('Enable OCR for scanned PDFs and images',False)
    st.header('Embedding model')
    model=st.text_input('Model ID or local model path','sentence-transformers/all-MiniLM-L6-v2')
    local_only=st.checkbox('Offline model loading (model must already be cached)',False)
    st.caption(f'Local database: {DB}')

courses_tab,review_tab,history_tab=st.tabs(['Course profiles','Scan and review','History and undo'])
with courses_tab:
    st.subheader('Confirmed course profiles')
    st.write('Add courses to seed the classifier. The system learns title patterns, content and document types from approved examples. Leave both term fields blank if you are unsure.')
    if st.button('Add EPP and Statistics starter profiles'):
        existing={c['name'] for c in store.courses()}
        if 'Economics for Public Policy' not in existing: store.add_course('Economics for Public Policy','EPP',['epp'])
        if 'Statistics' not in existing: store.add_course('Statistics','STATS',['stats','ECON-UA 18'])
        st.success('Starter profiles available. No semester assumed.')
    with st.form('course_form',clear_on_submit=True):
        name=st.text_input('Course name'); abbr=st.text_input('Abbreviation'); aliases=st.text_input('Other aliases or course codes (comma separated)')
        a,b=st.columns(2); year=a.text_input('Academic year (e.g. 2026-2027)'); term=b.text_input('Semester (e.g. Fall 2026)')
        if st.form_submit_button('Save course'):
            try: store.add_course(name,abbr,[x.strip() for x in aliases.split(',') if x.strip()],year,term); st.success('Course saved. Rescan to incorporate it into predictions.')
            except Exception as e: st.error(str(e))
    courses=store.courses(); byid={c['id']:c for c in courses}
    counts=Counter(r['course'] for r in store.db.execute('SELECT course FROM examples'))
    if courses: st.dataframe([{'Course':c['name'],'Abbreviation':c['abbreviation'],'Aliases':', '.join(c['aliases']),'Term':c['term'] or 'Unspecified','Confirmed examples (all models)':counts[c['id']]} for c in courses],hide_index=True)
    else: st.info('Add your courses or use the starter profiles. A scan can also suggest clusters of unknown files.')

with review_tab:
    st.subheader('Scan files — no file moves')
    if st.button('Analyze source folder',type='primary'):
        st.session_state.pop('plan',None); st.session_state.pop('scan_data',None)
        try:
            src=Path(source).expanduser().resolve(strict=True); dst=Path(dest).expanduser().resolve()
            if dst==src or src.is_relative_to(dst): raise ValueError('Choose a separate destination, or a destination inside the source (excluded from scan).')
            emb=load_model(model,local_only); examples=store.examples(emb.key); paths=list(scan(src,dst)); records=[]; errors=[]; hashes=Counter(); progress=st.progress(0)
            for i,p in enumerate(paths):
                try:
                    f=store.features(p,emb,ocr); hashes[f.digest]+=1
                    pred=classify(f,courses,examples,store.rejected(f.digest,emb.key)); records.append({'id':str(i),'path':str(p),'f':f,'pred':pred})
                except Exception as e: errors.append(f'{p}: {e}')
                progress.progress((i+1)/max(len(paths),1))
            unknown=[(r['id'],r['f']) for r in records if r['pred']['course'] is None or r['pred']['review']]
            groups=cluster_unknown(unknown)
            st.session_state['scan_data']={'records':records,'errors':errors,'hashes':hashes,'groups':groups,'source':str(src),'dest':str(dst),'model':emb.key,'rename':rename}
            st.session_state['scan_number']=st.session_state.get('scan_number',0)+1
        except Exception as e: st.error(f'Scan failed: {e}')
    data=st.session_state.get('scan_data')
    if data:
        records=data['records']; lookup={r['id']:r for r in records}
        # Labels contain IDs to distinguish repeat courses across terms.
        labels={c['id']:f"{c['name']} | {c['term'] or 'Unspecified term'} [#{c['id']}]" for c in courses}; ids={v:k for k,v in labels.items()}; unknown='Unclassified — leave in source'
        st.caption(f"Scanned source: {data['source']} · Destination: {data['dest']}")
        cols=st.columns(4); cols[0].metric('Files analyzed',len(records)); cols[1].metric('Needs review',sum(r['pred']['review'] for r in records)); cols[2].metric('Duplicate-content files',sum(n for n in data['hashes'].values() if n>1)); cols[3].metric('Errors',len(data['errors']))
        if data['errors']:
            with st.expander('Scan errors'): st.write(data['errors'])
        if not records: st.info('No supported files found.')
        else:
            rows=[]
            for r in records:
                f=r['f']; p=r['pred']; c=byid.get(p['course']); new=proposed_name(f,c,p['kind']) if c and data['rename'] else f.filename
                rows.append({'ID':r['id'],'Approve':False,'File':r['path'],'Course':labels.get(p['course'],unknown),'Type':p['kind'],'Proposed filename':new,'Match score':round(p['score'],2),'Review':p['review'],'Duplicate':data['hashes'][f.digest]>1,'Possible group':data['groups'].get(r['id'],''),'Evidence':p['reason'],'Internal title':f.title})
            st.write('Edit the course, document type or filename, then check Approve for the rows you want. Scores are heuristic match scores, not probabilities. Unchecked and unclassified files stay in place.')
            edited=st.data_editor(pd.DataFrame(rows),key=f"editor_{st.session_state['scan_number']}",hide_index=True,use_container_width=True,disabled=['ID','File','Match score','Review','Duplicate','Possible group','Evidence','Internal title'],column_config={'ID':None,'Approve':st.column_config.CheckboxColumn('Approve',default=False),'Course':st.column_config.SelectboxColumn('Course',options=[unknown]+list(labels.values()),required=True),'Type':st.column_config.SelectboxColumn('Type',options=KINDS,required=True),'Match score':st.column_config.NumberColumn(format='%.2f')})
            with st.expander('Inspect extracted document evidence'):
                chosen=st.selectbox('Document',list(lookup),format_func=lambda x:lookup[x]['f'].filename+' — '+lookup[x]['path']); f=lookup[chosen]['f']; st.write('Title:',f.title or '(none)'); st.text(f.excerpt or '(no readable text)'); st.write('Filename pattern:',f.pattern); st.write('Extraction warnings:',f.warnings or 'None')
            action1,action2,action3=st.columns(3)
            selected=edited[edited['Approve']==True].to_dict('records')
            if action1.button('Prepare exact move preview',disabled=not selected):
                st.session_state.pop('plan',None)
                try:
                    plan=[]; seen=set()
                    for row in selected:
                        if row['Course']==unknown: continue
                        r=lookup[row['ID']]; c=byid[ids[row['Course']]]; f=r['f']; target=destination(data['dest'],c,row['Type'],row['Proposed filename'])
                        within(target,data['dest']); within(r['path'],data['source'])
                        if target.suffix!=Path(f.filename).suffix: raise ValueError(f'Extension changed for {f.filename}')
                        # Casefold for common case-insensitive macOS filesystems.
                        key=str(target).casefold()
                        if key in seen or target.exists() or target.is_symlink(): raise ValueError(f'Destination collision: {target}. Edit the proposed filename or exclude the row.')
                        seen.add(key); plan.append({'source':r['path'],'destination':str(target),'features':f,'course':c['id'],'kind':row['Type']})
                    if not plan: raise ValueError('No approved, classified rows.')
                    st.session_state['plan']=plan
                except Exception as e: st.error(str(e))
            if action2.button('Learn selected labels only (no moves)',disabled=not selected):
                n=0
                for row in selected:
                    if row['Course']!=unknown:
                        r=lookup[row['ID']]
                        try:
                            if sha(r['path'])!=r['f'].digest: raise ValueError('File changed since scan')
                            store.confirm(r['f'],data['model'],ids[row['Course']],row['Type']); n+=1
                        except Exception as e: st.error(f"{r['path']}: {e}")
                st.success(f'Learned {n} confirmed labels. Rescan to refresh predictions.')
            if action3.button('Reject selected original predictions',disabled=not selected):
                n=0
                for row in selected:
                    r=lookup[row['ID']]; p=r['pred']
                    if p['course'] is not None: store.reject(r['f'],data['model'],p['course'],p['kind']); n+=1
                st.session_state.pop('plan',None); st.success(f'Recorded {n} rejected predictions. Rescan to refresh.')
            plan=st.session_state.get('plan')
            if plan:
                st.subheader('Exact file move preview')
                st.write('Only this frozen plan will be executed. Later edits to the table do not affect it; prepare a new preview to change it.')
                st.dataframe([{'Original path':p['source'],'Destination path':p['destination']} for p in plan],hide_index=True,use_container_width=True)
                folders=sorted({str(Path(p['destination']).parent) for p in plan if not Path(p['destination']).parent.exists()}); st.write(f'{len(plan)} moves · {len(folders)} new leaf folders')
                if folders:
                    with st.expander('New destination folders'): st.write(folders)
                yes,no=st.columns(2)
                if yes.button(f'Approve and execute these {len(plan)} moves',type='primary'):
                    batch,results=apply_plan(store,plan,data['source'],data['dest'],data['model']); st.session_state.pop('plan',None); st.session_state.pop('scan_data',None); st.session_state['last_result']=(batch,results); st.rerun()
                if no.button('Discard move preview'): st.session_state.pop('plan',None); st.rerun()
    if st.session_state.get('last_result'):
        batch,results=st.session_state['last_result']; st.write(f'Last transaction: {batch}'); st.dataframe([{'Original path':p,'Outcome':r} for p,r in results],hide_index=True)

with history_tab:
    st.subheader('Transaction history')
    history=[dict(r) for r in store.db.execute('SELECT * FROM moves ORDER BY id DESC')]
    if history:
        st.dataframe(history,hide_index=True,use_container_width=True)
        batches=list(dict.fromkeys(r['batch'] for r in history if r['state']=='applied'))
        if batches:
            st.write('Undo checks the stored hashes and will not overwrite existing files. Enter the same source and destination roots used for the selected transaction in the sidebar.')
            batch=st.selectbox('Transaction to undo',batches)
            if st.button('Undo selected transaction'):
                st.session_state['undo_result']=undo_batch(store,batch,source,dest); st.rerun()
        if st.session_state.get('undo_result'): st.write(st.session_state['undo_result'])
        if any(r['state'] in ('pending','needs_check') for r in history): st.warning('Some moves require manual reconciliation. Check both recorded paths and their hashes before changing anything. A failed transfer may leave two copies; never delete blindly.')
    else: st.info('No moves have been recorded.')
    st.caption('Undo restores file paths, but retains confirmed learning. The database stores extracted snippets and embeddings locally.')
store.close()
