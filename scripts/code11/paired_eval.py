"""Publish paired full-checkout evaluation prompts and private grader metadata.

Both arms use the original ticket, even if the shorter Stage 5 exercise was
a residual hunk. Do not expose grader files, tests or repository history to the model.
"""
import json,shutil
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq
from tickets import CACHE,OUT

def main():
    release=Path('rl_train_data/benchmark');harness=release/'harness';(harness/'tasks').mkdir(parents=True,exist_ok=True);shutil.copytree(OUT/'harness/graders',harness/'graders',dirs_exist_ok=True);shutil.copy2(OUT/'harness/LICENSE',harness/'LICENSE')
    candidates={r['task']:r for r in map(json.loads,(OUT/'offline_eval.jsonl').open())};training=set()
    for stage in ('sft','dpo','rl'):
        for r in map(json.loads,Path(stage+'_train_data/train.jsonl').open()):
            name=(r.get('repo') or r.get('source') or '').lower().split('@')[0];training.add(name)
    counts=Counter();seen=set()
    tmp=release/'paired_eval.partial'
    with tmp.open('w') as out:
        groups=[pq.read_table(f,columns=['instance_id','problem_statement']).to_pylist() for f in sorted(CACHE.glob('v21-*.parquet'))];groups.append([dict(instance_id=c['task'],problem_statement=c['prompt']) for c in candidates.values() if c['source'] in ('nebius/SWE-rebench-V2','nebius/SWE-rebench-V2-PRs')])
        for group in groups:
            for r in group:
                iid=r['instance_id'];c=candidates.get(iid)
                if not c or iid in seen:continue
                assert iid not in seen and c['repo'].lower() not in training;seen.add(iid);name=iid+'.json';spec=json.loads((OUT/'harness/tasks'/name).read_text());spec.pop('residual',None);(harness/'tasks'/name).write_text(json.dumps(spec));counts[c['code_lang']]+=1
                for arm in ('discover','file_given'):
                    prompt=r['problem_statement'].strip()
                    if arm=='file_given':prompt+='\nFiles to inspect: '+', '.join(spec['files'])
                    row={k:c[k] for k in ('task','repo','commit','code_lang','source','revision','license')};row.update(arm=arm,prompt=prompt);out.write(json.dumps(row,ensure_ascii=False)+'\n')
    assert len(seen)==len(candidates);tmp.replace(release/'paired_eval.jsonl');print('Unique eval tickets:',dict(counts),'paired arms:',2*len(seen))
if __name__=='__main__':main()
