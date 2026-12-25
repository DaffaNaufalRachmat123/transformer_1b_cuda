"""Type-level TS implementation, preference and verifier-based RL tasks."""
import hashlib,json,os,re,subprocess,tempfile
from mine_history import git,OUT,Path,write_row,BPEReference


def main():
    tok=BPEReference();cache=Path('data/ts_post_cache');a=cache/'regchiu_type-challenges-solutions.git';b=cache/'type-challenges_type-challenges.git';ra=git(a,'rev-parse','HEAD').strip();rb=git(b,'rev-parse','HEAD').strip();utils=git(b,'show',rb+':utils/index.d.ts').replace('export type','type');utils=re.sub('//[^\n]*','',utils);paths=set(git(b,'ls-tree','-r','--name-only',rb).splitlines());jobs=[]
    for p,rev in ((a,ra),(b,rb)):
        license=git(p,'show',rev+':LICENSE');assert 'permission is hereby granted' in license.lower();(OUT/'licenses'/(p.stem+'_LICENSE')).write_text(license)
    for f in git(a,'ls-tree','--name-only',ra).splitlines():
        if not re.match(r'^\d+.*\.ts$',f):continue
        d='questions/'+f[:-3]+'/';test=d+'test-cases.ts'
        if test not in paths:continue
        raw=git(a,'show',ra+':'+f);parts=re.split(r'// =+ Your Code Here =+\s*',raw)
        if len(parts)!=2:continue
        good=re.sub(r'//[^\n]*','',parts[1]).strip()
        if not good or re.search(r'@ts-|///|/\*|\b(?:import|namespace|module|global)\b',good) or len(good)>2000:continue
        tests=re.sub(r"import type\s*\{[^}]*\}\s*from ['\"]@type-challenges/utils['\"];?",'',git(b,'show',rb+':'+test));tests=utils+'\n'+tests
        if 'import ' in tests or 'Expect<' not in tests[len(utils):]:continue
        readme=git(b,'show',rb+':'+d+'README.md').split('<!--info-header-end-->')[-1].split('<!--info-footer-start-->')[0].strip();template=git(b,'show',rb+':'+d+'template.ts').strip();prompt=readme+'\nStarting declaration:\n'+template
        if not readme or len(prompt)>2800:continue
        system='Return TypeScript declarations only, without comments.';prefix=f'<|system|>{system}<|user|>{prompt}<|assistant|>'
        if len(tok.encode(prefix,add_bos=True))>384 or len(tok.encode(good))>370:continue
        variants=[]
        for old,new in [('never','unknown'),('readonly ',''),('keyof T','keyof any'),('false','true'),('true','false'),('unknown','never'),('[0]','[1]'),(' ? ',' extends never ? '),('[]','[never]'),('...R','R'),('string','number')]:
            if old in good:
                bad=good.replace(old,new,1)
                if bad not in variants:variants.append(bad)
        if template!=good and template not in variants:variants.append(template)
        jobs.append((f,system,prompt,good,variants[:6],tests))
    streams={}
    with tempfile.TemporaryDirectory() as tmp:
        w=Path(tmp)
        for i,(_,_,_,good,vs,tests) in enumerate(jobs):
            for k,v in enumerate([good]+vs):
                (w/f'{i}_{k}.ts').write_text('export {};\n'+v+'\n;\n'+tests)
                (w/f'{i}_{k}_alone.ts').write_text('export {};\n'+v)
        env=dict(os.environ,TS_COMPILER=str((cache/'tooling/node_modules/typescript').resolve()));ok=set(json.loads(subprocess.check_output(['node',str(Path(__file__).with_name('check_types.cjs')),tmp],env=env)));n=0
        for i,(f,system,prompt,good,vs,tests) in enumerate(jobs):
            if f'{i}_0.ts' not in ok:continue
            bad=next((v for k,v in enumerate(vs,1) if f'{i}_{k}.ts' not in ok and f'{i}_{k}_alone.ts' in ok),None)
            if bad is None:continue
            split='eval' if int(hashlib.sha256(f.encode()).hexdigest()[:6],16)%8==0 else 'train';n+=1
            meta=dict(task='types_'+f[:-3],source='regchiu/type-challenges-solutions@'+ra,case_source='type-challenges/type-challenges@'+rb,path=f,lang='en',code_lang='typescript')
            for stage,row in [('sft',dict(text=f'<|system|>{system}<|user|>{prompt}<|assistant|>{good}<|end|>',family='coding')),('dpo',dict(system=system,prompt=prompt,chosen=good,rejected=bad)),('rl',dict(system=system,prompt=prompt,setup='typescript-types-v2',kind='ts_typecheck',tests=tests,expected_output='',mock_input=''))]:
                k=(stage,split)
                if k not in streams:streams[k]=(OUT/stage/('types_'+split+'.jsonl')).open('x')
                write_row(streams[k],**meta,**row)
        for f in streams.values():f.close()
        print(n,'verified type challenges of',len(jobs),'candidates')


if __name__=='__main__':main()
