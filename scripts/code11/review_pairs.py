"""Ticket-level review pairs: compare a real edit with leaving that same hunk unchanged.

For multi-hunk PRs these labels express reviewer preference, not isolated test outcomes.
"""
from collections import Counter
import json
from pathlib import Path
from tickets import OUT,native

def main():
    n=native();quota={'go':5100,'ts':6000};base={'sft':961140,'dpo':42275};counts=Counter();claimed=set();seen=set()
    for stage in ('dpo','sft'):
        with Path(stage+'_train_data/train.jsonl').open() as f:
            for idx,l in enumerate(f):
                if idx<base[stage]:continue
                r=json.loads(l);lang=r['code_lang'];group='ts' if lang in ('typescript','tsx') else lang
                if stage=='dpo':counts[group]+=1;claimed.add((r['task'],r['chosen']))
                elif lang=='go':seen.add(r['task'])
    extra=0
    with (OUT/'dpo/review_train.jsonl').open('x') as fp,(OUT/'sft/review_train.jsonl').open('x') as sf:
        for source in sorted((OUT/'sft').glob('prs_*train.jsonl')):
            for r in map(json.loads,source.open()):
                group='ts' if r['code_lang'] in ('typescript','tsx') else r['code_lang']
                if group not in quota or r.get('objective')!='ticket_edit':continue
                q,_,a=r['text'].partition('<|user|>')[2].partition('<|assistant|>');a=a.removesuffix('<|end|>');issue,sep,old=q.rpartition('\nBefore:\n');key=(r['task'],a)
                if not sep or key in claimed or not old or old.split()==a.split():continue
                system='Revise the shown excerpt to address the ticket. Return source only.';prompt=issue+'\nCurrent excerpt:\n'+old;prefix=f'<|system|>{system}<|user|>{prompt}<|assistant|>'
                if max(n((prefix+x+'<|end|>').encode()) for x in (a,old))>1024:continue
                if group=='go' and extra<2 and len(old.splitlines())>=3 and r['task'] in seen:
                    question=issue+'\nWhich changed implementation file does the patch review concern?';path=issue.rpartition('\nFile: ')[2];question=question.replace('\nFile: '+path,'')+'\nSource excerpt:\n'+old;text='<|system|>Identify the implementation file. Return its path only.<|user|>'+question+'<|assistant|>'+path+'<|end|>'
                    if path and n(text.encode())<=1024:sf.write(json.dumps(dict(r,text=text,objective='localize_from_excerpt'),ensure_ascii=False)+'\n');extra+=1
                if counts[group]>=quota[group]:continue
                row={k:v for k,v in r.items() if k not in ('text','family','objective')};row.update(system=system,prompt=prompt,chosen=a,rejected=old,objective='review_edit_vs_unchanged',label_evidence='Historical author edit; no isolated test claim');fp.write(json.dumps(row,ensure_ascii=False)+'\n');claimed.add(key);counts[group]+=1
                if all(counts[g]>=v for g,v in quota.items()) and extra>=2:break
    print('Additional review labels prepared; aggregate counts',counts,'localization examples',extra)
if __name__=='__main__':main()
