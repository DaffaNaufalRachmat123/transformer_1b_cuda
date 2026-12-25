"""Mine simple literal Vitest contracts; execute both candidate modules in the TS sandbox."""
import ast
import concurrent.futures
import json
import re
from mine_history import git, OUT, Path, BPEReference, write_row
from verifier import run,same,MARKER


def literal(s):
    try:return json.loads(s)
    except ValueError:pass
    v=ast.literal_eval(s);return json.loads(json.dumps(v,allow_nan=False))


def main():
    repo=Path('data/ts_post_cache/toss_es-toolkit.git');ref=git(repo,'rev-parse','HEAD').strip();tok=BPEReference();jobs=[]
    paths=set(git(repo,'ls-tree','-r','--name-only',ref,'src').splitlines())
    for path in sorted(paths):
        if not path.endswith('.spec.ts') or '/compat/' in path:continue
        source=path.replace('.spec.ts','.ts');name=Path(source).stem
        if source not in paths or not name.isidentifier():continue
        raw=git(repo,'show',ref+':'+source);test=git(repo,'show',ref+':'+path)
        if re.search(r'^import|^export (?:async|class)|setTimeout|Math.random',raw,re.M):continue
        code=re.sub(r'/\*.*?\*/','',raw,flags=re.S).strip()
        if not re.search(r'export function '+name+r'\b',code) or len(code)>1400:continue
        # A fixed tuple of arguments per test, even for single-arg functions.
        good=code+f'\nexport function solve(args: Parameters<typeof {name}>) {{ return {name}(...args); }}';cases={}
        for m in re.finditer(r'\bexpect\('+re.escape(name)+r'\(([^\n]*?)\)\)\.(?:toBe|toEqual|toStrictEqual)\(([^\n]*?)\);',test):
            try:
                args=literal('['+m[1]+']');y=literal(m[2]);cases[json.dumps(args,sort_keys=True)]=(args,y)
            except (ValueError,TypeError,SyntaxError):continue
        if len(cases)<3 or len(tok.encode(good))>300:continue
        x,y=map(list,zip(*cases.values()));doc=re.search(r'/\*\*\s*\n\s*\* ([^\n]+)',raw);jobs.append((name,source,good,x,y,doc[1] if doc else name))
    ops={'Math.min':'Math.max','Math.max':'Math.min','Math.floor':'Math.ceil','Math.ceil':'Math.floor','Math.round':'Math.floor','===':'!==','!==':'===',' < ':' <= ',' > ':' >= ',' <= ':' < ',' >= ':' > ',' + ':' - ',' - ':' + ',' * ':' / ',' && ':' || ',' || ':' && ','.slice(0,':'.slice(1,','=== 0':'=== 1'}
    def grade(job):
        _,_,good,x,y,_=job
        if not same(run(good,x),y):return []
        pairs=[]
        for m in list(re.finditer('|'.join(map(re.escape,ops)),good))[:6]:
            bad=good[:m.start()]+ops[m[0]]+good[m.end():];out=run(bad,x)
            if isinstance(out,list) and len(out)==len(y) and not same(out,y):
                i=next(i for i,(g,b) in enumerate(zip(y,out)) if not same(g,b));pairs.append((bad,i))
                if len(pairs)>=2:break
        return pairs
    streams={s:(OUT/s/'vitest_train.jsonl').open('x') for s in ['rl','dpo','sft']};n=0
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for job,pairs in zip(jobs,pool.map(grade,jobs)):
            name,path,good,x,y,desc=job
            for bad,i in pairs:
                spec=f'{name}: {desc} For arguments {json.dumps(x[i])}, expected {json.dumps(y[i])}. Preserve the exported function and solve adapter.';prompt='Fix the failing TypeScript implementation. '+spec+'\n'+bad;system='Return only the corrected TypeScript module.';prefix=f'<|system|>{system}<|user|>{prompt}<|assistant|>'
                if len(tok.encode(prefix,add_bos=True))+384>768 or len(tok.encode(prefix+good+'<|end|>',add_bos=True))>1024:continue
                meta=dict(task='vitest_repair_'+name,lang='en',code_lang='typescript',source='toss/es-toolkit',commit=ref,path=path)
                write_row(streams['rl'],system=system,prompt=prompt,setup=MARKER,kind='ts_contract',expected_output='',mock_input='',tests=json.dumps(dict(inputs=x,outputs=y)),**meta)
                write_row(streams['sft'],text=prefix+good+'<|end|>',family='coding',**meta)
                write_row(streams['dpo'],system=system,prompt=spec,chosen=good,rejected=bad,**meta);n+=1
    for f in streams.values():f.close()
    print(len(jobs),'upstream candidate functions;',n,'verified mutation tasks')


if __name__=='__main__':main()
