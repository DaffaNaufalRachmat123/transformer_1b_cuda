"""Emit and grade original bug-repair fixtures. Never add held-out families to train."""
import concurrent.futures
import json
import sys
from pathlib import Path

from collect import BPEReference,write_row
from contracts import CONTRACTS
from verifier import MARKER,run,same


def build(out):
    tok=BPEReference()
    jobs=[]
    for family,(arg,ret,inputs,policies) in CONTRACTS.items():
        for desc,expr,outputs in policies:
            code=f'export function solve(x: {arg}): {ret} {{\n  return {expr};\n}}'
            jobs.append((family,desc,code,inputs,outputs))
    def check(j):
        got=run(j[2],j[3]); assert same(got,j[4]),(j[:2],got,j[4]); return got
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        results=list(pool.map(check,jobs))
    for stage in ['sft','dpo','rl']:
        (out/stage).mkdir(exist_ok=True)
    rows={}
    for i,(family,desc,good,inputs,outputs) in enumerate(jobs):
        split='eval' if family in ('role-check','queue-end','extension') else 'train'
        system='You are a TypeScript engineer. Return only the corrected TypeScript module.'
        others=[j for j in range(len(jobs)) if jobs[j][0]==family and not same(results[j],outputs)]
        assert others, family
        for k,j in enumerate(others):
            bad=jobs[j][2]; prompt=f'Repair the implementation to satisfy this contract: {desc}\n```typescript\n{bad}\n```'
            prefix=f'<|system|>{system}<|user|>{prompt}<|assistant|>'
            chat=prefix+good+'<|end|>'
            assert max(len(tok.encode(prefix+v+'<|end|>',add_bos=True)) for v in (good,bad))<=1024
            attrs=dict(task=family,lang='en',code_lang='typescript',source='original_ts_contracts_v1')
            rows.setdefault(('sft',split),[]).append(dict(text=chat,family='coding',**attrs))
            # Distinct plausible patch, NOT the exact buggy input when a third policy exists.
            neg=jobs[others[(k+1)%len(others)]][2]
            impl=f'Implement this contract: {desc}\nSignature: {good.split(" {"+chr(10))[0]}'
            if k==0:
                rows.setdefault(('dpo',split),[]).append(dict(system='Return only the TypeScript module.',prompt=impl,chosen=good,rejected=neg,**attrs))
                assert len(tok.encode(prefix,add_bos=True))+384<=768
                rows.setdefault(('rl',split),[]).append(dict(system=system,prompt=prompt,kind='ts_contract',setup=MARKER,tests=json.dumps(dict(inputs=inputs,outputs=outputs),separators=(',',':')),mock_input='',expected_output='',**attrs))
    for (stage,split),items in rows.items():
        dest=out/stage/f'contracts_{split}.jsonl'
        with dest.open('x') as f:
            for item in items:write_row(f,**item)
        print(dest,len(items))


if __name__=='__main__':build(Path(sys.argv[1]))
