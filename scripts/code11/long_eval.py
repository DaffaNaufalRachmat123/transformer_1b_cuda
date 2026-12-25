"""Fill the independent 100/language evaluation with full-repo tasks (no 384-token output cap).
These are offline agent evaluations; never feed long benchmark prompts into Stage 5.
"""
import json,functools,re
from collections import Counter
import pyarrow.parquet as pq
from tickets import OUT,CACHE,REV,V21,safe,eval_repo,sections
import harbor_tasks.task_files as hf

def main():
    hf.grader_source=functools.lru_cache(None)(hf.grader_source);cnt=Counter();used=set();rows=[];root=OUT/'harness'
    for f in (OUT/'eval').glob('*.jsonl'):
        for r in map(json.loads,f.open()):used.add(r['task']);cnt['ts' if r['code_lang'] in ('typescript','tsx') else r['code_lang']]+=1;rows.append(r)
    for f in sorted(CACHE.glob('v21*parquet')):
        for b in pq.ParquetFile(f).iter_batches(batch_size=32):
            for r in b.to_pylist():
                g=r['language'];i=r['instance_id'];
                if g not in cnt or cnt[g]>=100 or i in used or not eval_repo(r['repo']) or not safe(r) or r['quality_flags'] or not re.fullmatch(r'[\w.\-]+__[\w.\-]+-\d+',i) or not re.fullmatch(r'docker\.io/swerebenchv2/[a-z0-9.\-]+:[^\s@]+@sha256:[a-f0-9]{64}',r['image_name']):continue
                paths=[p for p,_ in sections(r['patch'])];
                if not paths or not any(p.endswith(('.ts','.tsx')) for p in paths):continue
                used.add(i);cnt[g]+=1;fs=hf.verifier_files(r);parser=r['install_config']['log_parser'];assert re.fullmatch(r'\w+',parser);gp=root/'graders'/(parser+'.py');
                if not gp.exists():gp.write_text(fs['tests/grade.py'])
                (root/'tasks'/(i+'.json')).write_text(json.dumps(dict(image=r['image_name'],workdir=r['workdir'],env=r['env'],files=paths,parser=parser,script=fs['tests/test.sh'],test_patch=r['test_patch'],config=json.loads(fs['tests/config.json']))));rows.append(dict(task=i,prompt=r['problem_statement'],system='Repair this checkout. Return a git diff.',kind='repo_patch',code_lang='tsx' if any(p.endswith('.tsx') for p in paths) else 'typescript',source=V21,revision=REV,commit=r['base_commit'],repo=r['repo'],license=r['license']))
    target=OUT/'offline_eval.jsonl';assert not target.exists();target.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows));print(cnt)
if __name__=='__main__':main()
