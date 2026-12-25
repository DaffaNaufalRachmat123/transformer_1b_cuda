"""Make compact patch/decision rows and portable, upstream-tested repo tasks from train splits."""
import collections, functools, hashlib, json, re, sys
from pathlib import Path
import pyarrow.parquet as pq
from corpus import BAD, SKIP, LICENSE, CACHE, native, eval_repo

OUT=Path('data/code11_post'); REV='26c0145ded93168b0d5d095420155901ad2d5a2f';PRREV='fbf0ecf50f268d5344149e2f0097db6bede83737'; sys.path.insert(0,str(CACHE/'rebench/lib'))
from harbor_tasks.task_files import verifier_files,grader_source
BLOCK=re.compile(r'(?i)security|vulnerab|exploit|\bxss\b|csrf|bypass|authentication|authoriz|\bauth\b|\bjwt\b|\bssh\b|inject|smuggl|traversal|denial.of.service|overflow attack|red.team|path poisoning|credential|malicious|threat|advisory|race attack|\bpanic attack|permissions|cookie|spoof|password|\bssrf\b|bioweapon|pathogen|virolog|weapon|\battack\b|secret key')
LANG={'ts':'typescript','tsx':'tsx','go':'go','py':'python'};LIMIT={'sft':[40000,34000,26000],'dpo':[6000,5100,3900],'rl':[2000,1700,1300],'eval':[100]*3};SOURCE='nebius/SWE-rebench-V2-PRs';V21='ibragim-bad/SWE-rebench-V2.1'; MARK='code11-repo-v1'
def compact(issue):
    t=re.sub(r'(?im)^#+\s*(?:title|problem statement|description)\s*$', '',issue).strip();return t if len(t)<1400 else t[:1350].rsplit(' ',1)[0]+' …'
def sections(p):return re.findall(r'(?ms)^diff --git a/([^\n ]+) b/\1\n(.*?)(?=^diff --git |\Z)',p)
def safe(r):return bool(r['FAIL_TO_PASS'] and r['PASS_TO_PASS'] and r['license'] in LICENSE and len(r['patch'])<120000 and r['test_patch'] and not BLOCK.search(r['repo']+r['problem_statement']+r['patch']+r['test_patch']) and not BAD.search(r['problem_statement']+r['patch']+r['test_patch']) and len(r['problem_statement'].strip())>25)
def main():
    n=native();lens=lambda s:n(s.encode());out=OUT;out.mkdir(exist_ok=True);streams={};counts=collections.Counter();reserved=set();seen=set();used=set();hashes=set();caps=collections.Counter();evidence=out/'harness';evidence.mkdir(exist_ok=True);(evidence/'graders').mkdir(exist_ok=True);(evidence/'tasks').mkdir(exist_ok=True);grade=functools.lru_cache(None)(grader_source)
    supplemental='--supplement' in sys.argv
    shard=next((v.split('=',1)[1] for v in sys.argv if v.startswith('--shard=')),None)
    if shard is not None and not re.fullmatch(r'0000[0-2]',shard):raise ValueError('Invalid PR shard')
    if supplemental:
        for stage in ('sft','dpo','rl','eval'):
            for old in (out/stage).glob('*.jsonl'):
                for r in map(json.loads,old.open()):
                    idx={'typescript':0,'tsx':0,'go':1,'python':2}[r['code_lang']];caps[stage,idx]+=1
                    if stage=='sft':prefix=r['text'].split('<|assistant|>')[0].removeprefix('<|system|>').replace('<|user|>','',1)
                    else:prefix=r['system']+r['prompt']
                    hashes.add((stage,hashlib.sha256(prefix.encode()).digest()))
        for f in CACHE.glob('v21-*.parquet'):used.update(pq.read_table(f,columns=['instance_id']).column(0).to_pylist())
    def emit(stage,lang,r,obj,system,prompt,ans=None,neg=None,source=V21):
        idx={'typescript':0,'tsx':0,'go':1,'python':2}[lang];cap=(stage,idx);k=(stage,hashlib.sha256((system+prompt).encode()).digest());prefix=f'<|system|>{system}<|user|>{prompt}<|assistant|>'
        if caps[cap]>=LIMIT[stage][idx] or k in hashes:return False
        if stage in ('rl','eval'):
            if lens(prefix)>383 or lens(ans)>378:return False
        elif len(prefix)>6500 or max(lens(prefix+v+'<|end|>') for v in [ans,neg] if v is not None)>1024:return False
        if stage=='sft':obj.update(text=prefix+ans+'<|end|>',family='coding')
        else:obj.update(system=system,prompt=prompt)
        if stage=='dpo':obj.update(chosen=ans,rejected=neg)
        obj.update(task=r['instance_id'],lang='en',code_lang=lang,source=source,revision=REV if source==V21 else PRREV,repo=r['repo'],commit=r['base_commit'],license=r['license']);hashes.add(k);caps[cap]+=1;counts[stage+':'+lang]+=1
        if stage not in streams:
            d=out/stage;d.mkdir(exist_ok=True);streams[stage]=(d/(f'prs_{shard or "all"}_train.jsonl.pending' if supplemental else 'eval.jsonl' if stage=='eval' else 'train.jsonl')).open('x')
        streams[stage].write(json.dumps(obj,ensure_ascii=False)+'\n');return True
    def process(r,upstream):
        if not safe(r):return
        iid=r['instance_id'];repo=r['repo'];source=V21 if upstream else SOURCE;patch=r['patch'];files=sections(patch);paths=[p for p,b in files];kind=lambda path:LANG.get(path.split('.')[-1]);langs={kind(p) for p in paths};langs.discard(None)
        if not langs or (len(langs)>1 and not langs<={'tsx','typescript'}) or any(SKIP.search(p) for p in paths):return
        lang='tsx' if 'tsx' in langs else sorted(langs)[0];issue=compact(r['problem_statement']);split='eval' if eval_repo(repo) else 'rl';sysmsg='Return a unified git diff fixing the issue in the checkout. No prose.';ask=f"Repository: {repo}\nIssue: {issue}";meta={'objective':'repo_patch','label_evidence':'upstream fail-to-pass and pass-to-pass'}
        if upstream and not r['quality_flags'] and len(paths)<=3 and re.fullmatch(r'docker\.io/swerebenchv2/[a-z0-9.\-]+:[^\s@]+@sha256:[a-f0-9]{64}',r['image_name']) and re.fullmatch(r'[\w.\-]+__[\w.\-]+-\d+',iid):
            if emit(split,lang,r,dict(kind='repo_patch',setup=MARK,tests=iid,expected_output='',mock_input='',**meta),sysmsg,ask,patch):
                import harbor_tasks.task_files as hf
                hf.grader_source=grade
                fs=verifier_files(r);parser=r['install_config']['log_parser'];assert re.fullmatch(r'\w+',parser);gp=evidence/'graders'/(parser+'.py');
                if not gp.exists():gp.write_text(fs['tests/grade.py'])
                (evidence/'tasks'/(iid+'.json')).write_text(json.dumps(dict(image=r['image_name'],workdir=r['workdir'],env=r['env'],files=paths,parser=parser,script=fs['tests/test.sh'],test_patch=r['test_patch'],config=json.loads(fs['tests/config.json'])),ensure_ascii=False));
        if eval_repo(repo):return
        for path,body in files:
            lang=kind(path)
            if not lang or 'file mode' in body[:100]:continue
            for part in re.split(r'^@@ [^\n]* @@[^\n]*\n',body,flags=re.M)[1:][:4]:
                lines=[l for l in part.splitlines() if l and l[0] in ' +-'];before='\n'.join(l[1:] for l in lines if l[0]!='+');after='\n'.join(l[1:] for l in lines if l[0]!='-');
                if not 28<min(len(before),len(after)) or max(len(before),len(after))>2700 or before.split()==after.split():continue
                system='Return the revised source excerpt only.';p=f'{issue}\nFile: {path}\nBefore:\n{before}';emit('sft',lang,r,dict(objective='ticket_edit'),system,p,after,source=source)
                # Only a single source hunk: extending either candidate with the unchanged
                # base makes the upstream tested patch or the known failing baseline.
                if len(files)==1 and len(re.findall(r'^@@ ',body,re.M))==1:emit('dpo',lang,r,dict(objective='patch_vs_failing_base'),system,p,after,before,source=source)
        if len(paths)==1 and kind(paths[0]):
            coverage=list(r['FAIL_TO_PASS'])[:3];p=f'{issue}\nFailing tests: '+', '.join(coverage);system='Which source path should be inspected first? Return a single path.'
            emit('sft',kind(paths[0]),r,dict(objective='localize_from_failure'),system,p,paths[0],source=source)
            tests=[x for x,_ in sections(r['test_patch']) if x not in paths];
            if tests:emit('dpo',kind(paths[0]),r,dict(objective='implementation_vs_test_path'),system,p,paths[0],tests[0],source=source)
    for pat,upstream in [('v21-*.parquet',True),('prs-*.parquet',False)]:
        for f in sorted(CACHE.glob(pat)):
            if upstream==supplemental:continue
            if shard and f'-{shard}-of-' not in f.name:continue
            cols=['instance_id','repo','base_commit','patch','test_patch','problem_statement','license','FAIL_TO_PASS','PASS_TO_PASS']+(['quality_flags','image_name','env','workdir','test_env','test_files','install_config'] if upstream else [])
            for batch in pq.ParquetFile(f).iter_batches(batch_size=64,columns=cols):
                for r in batch.to_pylist():
                    if r['instance_id'] in used:continue
                    used.add(r['instance_id']);process(r,upstream)
            print(f.name,dict(counts),flush=True)
    for f in streams.values():
        f.close()
        if supplemental:Path(f.name).replace(Path(f.name).with_suffix(''))
    (out/('supplement_counts.json' if supplemental else 'ticket_counts.json')).write_text(json.dumps(counts,indent=2)+'\n');(out/'ATTRIBUTION.txt').write_text(f'{V21}@{REV} and {SOURCE}@{PRREV}, CC BY 4.0. Adapted issues, patches and test outcomes. Per-repo license and base commit on every row. https://creativecommons.org/licenses/by/4.0/\nVerifier templates: SWE-rebench/SWE-rebench-V2@5792b7851d20bb30b60bf5841834cacd6ce07582 (MIT).\nRecorded tool transitions: SWE-Gym/OpenHands-SFT-Trajectories@4aaa5a4a4b5861f4799d2336908760c190ac3b17, MIT.\n');(evidence/'LICENSE').write_bytes((CACHE/'rebench/LICENSE').read_bytes())
if __name__=='__main__':main()
