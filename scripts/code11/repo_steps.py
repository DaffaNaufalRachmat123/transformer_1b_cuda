"""Observe search, read and excerpt replacement in a temporary source fixture of a ticket.

One preimage hunk per source file; these are excerpt workspaces, not full repo checkouts.
Never fabricate a local test result. Test IDs below are upstream F2P evidence.
"""
from pathlib import Path
from collections import Counter
import hashlib,json,re,subprocess,tempfile
import pyarrow.parquet as pq
from tickets import BAD,BLOCK,CACHE,OUT,LANG,REV,V21,native,sections,safe,eval_repo

def main():
    n=native();num=Counter();seen=set();traces=set()
    with (OUT/'sft/steps_train.jsonl').open('x') as stream:
        for f in sorted(CACHE.glob('v21*parquet')):
            for batch in pq.ParquetFile(f).iter_batches(batch_size=60,columns=['repo','license','instance_id','base_commit','problem_statement','patch','test_patch','FAIL_TO_PASS','PASS_TO_PASS','quality_flags']):
                for r in batch.to_pylist():
                    if eval_repo(r['repo']) or not safe(r) or r['quality_flags']:continue
                    issue=r['problem_statement'][:560];ticket=r['instance_id'];fs=sections(r['patch']);
                    if not 1<=len(fs)<=4:continue
                    with tempfile.TemporaryDirectory() as tmp:
                        w=Path(tmp);candidates=[]
                        for path,body in fs:
                            lang=LANG.get(path.split('.')[-1]);p=Path(path)
                            if not lang or p.is_absolute() or '..' in p.parts or p.parts[0].startswith('.') or not re.fullmatch(r'[\w@./()\[\]-]+',path) or 'file mode' in body[:100]:continue
                            hunks=re.split(r'^@@ [^\n]* @@[^\n]*\n',body,flags=re.M)[1:];
                            if not hunks:continue
                            lines=[l for l in hunks[0].splitlines() if l and l[0] in ' +-'];before='\n'.join(l[1:] for l in lines if l[0]!='+')+'\n';after='\n'.join(l[1:] for l in lines if l[0]!='-')+'\n'
                            if before==after or not 50<=len(before)<=1950 or not 40<=len(after)<=1950:continue
                            symbols=set(re.findall(r'\b[A-Za-z_][A-Za-z_0-9]{4,}\b',before));shared=[s for s in symbols if s in issue and s.lower() not in {'false','true','value','return','function','string','error','const','class','import','default','undefined','number','object','range','list'}];
                            (w/p).parent.mkdir(exist_ok=True,parents=True);(w/p).write_text(before)
                            if shared:candidates.append((path,lang,before,after,max(shared,key=lambda s:(len(s),s))))
                        for path,lang,before,after,sym in candidates[:1]:
                            g=subprocess.run(['grep','-rlF','--',sym,'.'],cwd=w,capture_output=True,text=True);hits=sorted(s.removeprefix('./') for s in g.stdout.splitlines());
                            if path not in hits:continue
                            issue0=f'Repository: {r["repo"]}\nTicket: {issue}\nWorkspace: source excerpts.\n';search=json.dumps({'tool':'search','query':sym});read=json.dumps({'tool':'read','path':path});edit=json.dumps({'tool':'edit','path':path,'old':before.strip('\n'),'new':after.strip('\n')},ensure_ascii=False);data=(w/path).read_text();
                            if data!=before:continue
                            (w/path).write_text(data.replace(before,after,1));assert (w/path).read_text()==after
                            steps=[('search',issue0,search),('read',issue0+'Search '+sym+' returned: '+', '.join(hits),read),('edit',issue0+'Read '+path+':\n'+before,edit),('test_selection',issue0+'Applied excerpt edit to '+path+'. Known failing test: '+r['FAIL_TO_PASS'][0],json.dumps({'tool':'run_test','test':r['FAIL_TO_PASS'][0]}))]
                            for typ,q,a in steps:
                                text='<|system|>Choose the next repository tool call as JSON.<|user|>'+q+'<|assistant|>'+a+'<|end|>';key=hashlib.sha256(text.encode()).digest()
                                if key in seen or n(text.encode())>1024 or num[lang]>=10000:continue
                                seen.add(key);num[lang]+=1;traces.add(ticket);stream.write(json.dumps(dict(text=text,task=ticket,family='coding',lang='en',code_lang=lang,source=V21,repo=r['repo'],commit=r['base_commit'],revision=REV,license=r['license'],objective='excerpt_'+typ),ensure_ascii=False)+'\n')
    print(dict(num),'rows from',len(traces),'tickets')
if __name__=='__main__':main()
