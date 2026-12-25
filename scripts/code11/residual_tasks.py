"""Fill remaining RL slots with *distinct* upstream-tested tickets, withholding one real edit.
Other hunks of the PR are supplied by the environment. Model sees only issue + old excerpt.
"""
import json,re,functools
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq
from tickets import CACHE,OUT,LANG,REV,V21,safe,eval_repo,native,MARK,sections
import harbor_tasks.task_files as hf

def main():
    n=native();used=set();cap=Counter();streams={};base={'ts':2000,'go':1700,'python':1300};hf.grader_source=functools.lru_cache(None)(hf.grader_source);evidence=OUT/'harness'
    for split in ('rl','eval'):
        for f in (OUT/split).glob('*.jsonl'):
            for r in map(json.loads,f.open()):used.add(r['task']);cap[(split,'ts' if r['code_lang'] in ('typescript','tsx') else r['code_lang'])]+=1
    for f in sorted(CACHE.glob('v21-*.parquet')):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=32):
            for r in batch.to_pylist():
                iid=r['instance_id'];group=r['language'];split='eval' if eval_repo(r['repo']) else 'rl';
                if group not in base or iid in used or cap[split,group]>=(100 if split=='eval' else base[group]) or r['quality_flags'] or not safe(r) or not re.fullmatch(r'docker\.io/swerebenchv2/[a-z0-9.\-]+:[^\s@]+@sha256:[a-f0-9]{64}',r['image_name']) or not re.fullmatch(r'[\w.\-]+__[\w.\-]+-\d+',iid):continue
                patch=r['patch'];paths=[p for p,_ in sections(patch)];
                if not paths or len(paths)>5 or any(Path(p).is_absolute() or '..' in Path(p).parts for p in paths):continue
                for m in re.finditer(r'(?m)^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@[^\n]*\n',patch):
                    path=patch[:m.start()].rsplit('diff --git ',1)[-1].partition('\n')[0].partition(' b/')[2];lang=LANG.get(path.split('.')[-1]);
                    if not lang or ('ts' if lang in ('typescript','tsx') else lang)!=group:continue
                    tail=patch[m.end():];end=re.search(r'(?m)^(?:@@ |diff --git )',tail);hunk=tail[:end.start()] if end else tail
                    if not hunk.endswith('\n') or any(not l or l[0] not in ' +-' for l in hunk.splitlines()):continue
                    before=''.join(x[1:] for x in hunk.splitlines(True) if x[0]!='+');after=''.join(x[1:] for x in hunk.splitlines(True) if x[0]!='-');
                    if before.split()==after.split() or not 24<len(before)<1200 or not 24<len(after)<1300 or n(after.encode())>378:continue
                    issue=r['problem_statement'].strip();title=next((l.strip('#* ') for l in issue.splitlines() if len(l.strip('#* '))>16),'');desc=(title+'\n'+issue[:330] if title else issue[:400]);system='Repair the shown source excerpt. Other edits in this ticket will be applied by the environment. Return only the complete revised excerpt.';q=f'{desc}\nFile: {path}\nBefore:\n{before}';
                    if n(f'<|system|>{system}<|user|>{q}<|assistant|>'.encode())>383:continue
                    data=dict(system=system,prompt=q,task=iid,lang='en',code_lang=lang,source=V21,revision=REV,repo=r['repo'],commit=r['base_commit'],license=r['license'],kind='repo_residual',objective='complete_one_hunk',label_evidence='upstream fail-to-pass and pass-to-pass',setup=MARK,tests=iid,expected_output='',mock_input='');fs=hf.verifier_files(r);parser=r['install_config']['log_parser'];assert re.fullmatch(r'\w+',parser);gp=evidence/'graders'/(parser+'.py');
                    if not gp.exists():gp.write_text(fs['tests/grade.py'])
                    (evidence/'tasks'/(iid+'.json')).write_text(json.dumps(dict(image=r['image_name'],workdir=r['workdir'],env=r['env'],files=paths,parser=parser,script=fs['tests/test.sh'],test_patch=r['test_patch'],config=json.loads(fs['tests/config.json']),residual=dict(before=before,old_start=int(m[1]),new_start=int(m[2]),prefix=patch[:m.start()],suffix=tail[len(hunk):])),ensure_ascii=False));
                    if split not in streams:streams[split]=(OUT/split/('residual_'+('eval' if split=='eval' else 'train')+'.jsonl')).open('x')
                    streams[split].write(json.dumps(data,ensure_ascii=False)+'\n');cap[split,group]+=1;used.add(iid);break
    for stream in streams.values():stream.close()
    print(cap)
if __name__=='__main__':main()
