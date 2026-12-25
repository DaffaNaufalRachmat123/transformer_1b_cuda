"""Stream one pinned parquet at a time; publish per-source atomic, restartable shard sets."""
import argparse, ctypes, gzip, hashlib, json, os, re, shutil, subprocess, sys, tempfile
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq
from urllib.request import urlopen
ROOT=Path('data/corpus_pretrain_v8'); META=ROOT/'code11_metadata'; CACHE=Path('data/code11_download')
REV='bb84a259b3031b9f4eb698f58f9e7e647a1601dc'; SOURCE='iNeil77/the-stack-dedup-filtered'
QUOTA={'ts':350_000_000,'tsx':250_000_000,'go':500_000_000,'py':400_000_000}
BUCKET={'ts':'code_ts','tsx':'code_ts','go':'code_go','py':'code_py'}
LICENSE={'MIT','Apache-2.0','BSD-2-Clause','BSD-3-Clause','ISC','0BSD','Unlicense','CC0-1.0'}
SKIP=re.compile(r'(?i)(?:^|/)(?:vendor|node_modules|dist|build|generated|third.party|fixtures|__snapshots__|testdata)(?:/|$)|\.d\.ts$|\.pb\.go$|(?:exploit|pentest|shellcode|payloads|malware|ransomware|weapon|cve-\d|metasploit|red.team|keylogger|phishing|offensive|privilege.escalat|sqlmap|reverse.shell)')
BAD=re.compile(r'(?i)\x00|<\||do not edit|auto.generated|code generated|BEGIN (?:\w+ )?PRIVATE KEY|(?:AKIA|ASIA)[A-Z0-9]{16}|gh[pousr]_[A-Za-z0-9]{30,}|(?:reverse shell|shellcode|exploit payload|meterpreter|ransomware|malware|CVE-\d{4}-|sql injection|remote code execution|privilege escalation|credential dump|penetration test|buffer overflow exploit)')
def digest(b):return hashlib.sha256(b.strip().replace(b'\r\n',b'\n')).digest()
def eval_repo(repo):return int(hashlib.sha256(repo.lower().encode()).hexdigest()[:8],16)%10==0
def native():
    CACHE.mkdir(exist_ok=True);so=CACHE/'length.so'
    if not so.exists():
        tmp=so.with_suffix('.'+str(os.getpid())+'.so');subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC','-Ibpe','scripts/typescript_addon/length_api.cpp','bpe/bpe_tokenizer.cpp','-o',tmp],check=True);tmp.replace(so)
    lib=ctypes.CDLL(str(so.resolve()));lib.bpe_length.argtypes=[ctypes.c_char_p,ctypes.c_size_t];assert lib.init_bpe(b'bpe_v9.bin');return lambda b:lib.bpe_length(b,len(b))
def index():
    target=CACHE/'old-code.hashes';tmp=target.with_suffix('.part');seen=set();sep=b'<|endoftext|>\n'
    for f in (ROOT/'code').glob('*.txt'):
        with f.open('rb') as stream:
            carry=b''
            for chunk in iter(lambda:stream.read(4<<20),b''):
                parts=(carry+chunk).split(sep);carry=parts.pop();seen.update(digest(x.partition(b'\n')[2] if f.name.startswith('ts_') else x) for x in parts)
            if carry.strip():seen.add(digest(carry))
    tmp.write_bytes(b''.join(sorted(seen)));tmp.replace(target)
def collect(lang,ids):
    META.mkdir(exist_ok=True);n=native();raw=(CACHE/'old-code.hashes').read_bytes();seen={raw[i:i+32] for i in range(0,len(raw),32)};del raw
    total=Counter();prefix={'typescript':'typescript','go':'go','python':'python'}[lang];exts={'typescript':('ts','tsx'),'go':('go',),'python':('py',)}[lang]
    if (META/'early.json').is_file():
        early=json.loads((META/'early.json').read_text());total.update({e:v for e,v in early['tokens'].items() if e in exts});
        with gzip.open(META/early['provenance'],'rt') as prov:seen.update(bytes.fromhex(json.loads(l)['sha256']) for l in prov)
    # Arbitrary Stack snapshots cannot be assumed to predate the issue. Use
    # only the pinned early snapshot builder for deliberate ticket-repo overlaps.
    reserved=set((CACHE/'ticket-repos.txt').read_text().splitlines())
    for record in META.glob('*-*.json'):
        j=json.loads(record.read_text());total.update({e:v for e,v in j['tokens'].items() if e in exts});
        with gzip.open(META/j['provenance'],'rt') as prov:seen.update(bytes.fromhex(json.loads(x)['sha256']) for x in prov)
    for i in ids:
        if all(total[e]>=QUOTA[e] for e in exts):break
        tag=f'{lang}-{i:05d}';marker=META/(tag+'.json');
        if marker.exists():continue
        filename=f'{prefix}/train-{i:05d}-of-{15 if lang=="python" else 6:05d}.parquet';local=CACHE/(lang+'.parquet' if i==0 else tag+'.parquet')
        if not local.exists():
            part=local.with_suffix('.partial');subprocess.run(['curl','-fsSL','--retry','3',f'https://huggingface.co/datasets/{SOURCE}/resolve/{REV}/{filename}?download=true','-o',part],check=True);part.replace(local)
        entries=json.load(urlopen(f'https://huggingface.co/api/datasets/{SOURCE}/tree/{REV}/{lang}',timeout=30));expected=next(x['lfs']['oid'] for x in entries if x['path']==filename)
        with local.open('rb') as src:
            if hashlib.file_digest(src,'sha256').hexdigest()!=expected:raise ValueError('Incomplete or incorrect pinned input: '+str(local))
        cols=['max_stars_repo_name','max_stars_repo_path','max_stars_repo_licenses','max_stars_repo_head_hexsha','content'];counts=Counter();docs=Counter();handles={};files=[];pn=tag+'.jsonl.gz'
        with tempfile.TemporaryDirectory(dir=META) as temp:
            t=Path(temp)
            with gzip.open(t/pn,'wt',compresslevel=1) as prov:
                for batch in pq.ParquetFile(local).iter_batches(batch_size=128,columns=cols):
                    if all(total[e]>=QUOTA[e] for e in exts):break
                    for repo,path,lic,commit,text in zip(*(col.to_pylist() for col in batch.columns)):
                        ext=(path or '').split('.')[-1].lower()
                        if repo and repo.lower() in reserved:continue
                        if ext not in exts or total[ext]>=QUOTA[ext] or not lic or not set(lic)<=LICENSE or not repo or eval_repo(repo) or not commit or SKIP.search(repo+'/'+path) or repo.lower() in ('remix-run/history','type-challenges/type-challenges','regchiu/type-challenges-solutions') or not text or not 150<=len(text)<=90000 or BAD.search(text) or max(map(len,text.splitlines()),default=0)>1200:continue
                        b=text.strip().replace('\r\n','\n').encode();d=digest(b)
                        if d in seen:continue
                        doc=b+b'\n<|endoftext|>\n';size=n(doc)-1;seen.add(d);total[ext]+=size;counts[ext]+=size;docs[ext]+=1
                        if ext not in handles or handles[ext].tell()>96_000_000:
                            if ext in handles:handles[ext].close()
                            fn=f'{tag}-{ext}-{len(files):03}.txt';handles[ext]=(t/fn).open('wb');files.append((BUCKET[ext],fn))
                        handles[ext].write(doc);prov.write(json.dumps(dict(repo=repo,path=path,revision=commit,licenses=lic,sha256=d.hex(),tokens=size,shard=Path(handles[ext].name).name),ensure_ascii=False)+'\n')
            for f in handles.values():f.close()
            report=dict(source=SOURCE,revision=REV,input_file=filename,provenance=pn,tokens=dict(counts),documents=dict(docs),shards={fn:hashlib.file_digest((t/fn).open('rb'),'sha256').hexdigest() for _,fn in files});(t/marker.name).write_text(json.dumps(report,indent=2)+'\n');
            for bucket,fn in files:(ROOT/bucket).mkdir(exist_ok=True);(t/fn).replace(ROOT/bucket/fn)
            (t/pn).replace(META/pn);(t/marker.name).replace(marker)
        print(tag,dict(total),flush=True)
        local.unlink() # verified result published; this download cache belongs to this builder
if __name__=='__main__':
    if sys.argv[1]=='index':index()
    else:collect(sys.argv[1],range(int(sys.argv[2]),int(sys.argv[3])))
