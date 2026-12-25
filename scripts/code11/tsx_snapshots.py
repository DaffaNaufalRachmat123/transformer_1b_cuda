"""Extend only the TSX stream, using public, non-fork MIT repository snapshots."""
import concurrent.futures
import fcntl
import gzip
import hashlib
import json
import re
import shutil
import tarfile
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from corpus import BAD, CACHE, META, QUOTA, ROOT, SKIP, digest, eval_repo, native

WORK = CACHE / 'tsx-snapshots'
NOTICE = re.compile(r'^(?:licen[sc]e|copying|copyright)(?:[._-].*)?$', re.I)
EXCLUDE = re.compile(r'(?:^|/)(?:coverage|out|compiled|__generated__|snapshots|vendored|external|\.next|icons?|patches|golden|solutions?|template[s]?/node_modules)(?:/|$)|(?:\.generated|\.gen)\.tsx$', re.I)
SEP = b'<|endoftext|>\n'


def session():
    s = requests.Session()
    s.mount('https://', HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1, status_forcelist=[429, 502, 503, 504])))
    return s


def excluded():
    names = set((CACHE/'ticket-repos.txt').read_text().lower().splitlines())
    for p in ['rl_train_data/ts_history_sources.json', 'sft_train_data/ts_v3_sources.json']:
        names.update(k.lower() for k in json.loads(Path(p).read_text()))
    for p in ['rl_train_data/train.jsonl', 'rl_train_data/eval.jsonl', 'rl_train_data/benchmark/paired_eval.jsonl', 'sft_train_data/eval.jsonl','dpo_train_data/eval.jsonl','data/code11_post/offline_eval.jsonl']:
        with open(p) as f:
            names.update(str(row.get('repo','')).lower() for row in map(json.loads,f))
    names.update(['remix-run/history','type-challenges/type-challenges','regchiu/type-challenges-solutions'])
    # Exclude same-name transfers/mirrors as well as GitHub's flagged forks.
    return {n.split('/')[-1] for n in names}


def inventory():
    seen = set(); total = 0; done = set()
    for f in sorted(ROOT.glob('*/*.txt')):
        if f.parent.name.startswith('code_') or f.parent.name == 'code11_metadata': continue
        with f.open('rb') as stream:
            carry = b''
            for chunk in iter(lambda: stream.read(4<<20), b''):
                docs = (carry+chunk).split(SEP); carry = docs.pop()
                for doc in docs:
                    seen.add(digest(doc))
                    if f.name.startswith('ts_'): seen.add(digest(doc.partition(b'\n')[2]))
            if carry.strip(): seen.add(digest(carry))
    for f in META.glob('*.json'):
        m=json.loads(f.read_text())
        if 'shards' not in m: continue
        total += m['tokens'].get('tsx',0); done.update(m.get('github_ids', []))
        with gzip.open(META/m['provenance'],'rt') as rows:
            seen.update(bytes.fromhex(row['sha256']) for row in map(json.loads,rows))
    return seen,total,done


def candidates():
    # Partition by stars rather than hitting the search API's 1000-result cap.
    for topic in ['react','nextjs','react-native','typescript','dashboard','frontend','']:
        ceiling=1000000
        while ceiling>=5:
            p=WORK/f'search-{topic}-{ceiling}.json'
            if not p.exists():
                q=f'language:TypeScript license:mit fork:false archived:false size:50..900000 stars:5..{ceiling}' + (f' topic:{topic}' if topic else '')
                with session() as s:
                    r=s.get('https://api.github.com/search/repositories',params=dict(q=q,sort='stars',order='desc',per_page=100),timeout=60);r.raise_for_status(); items=r.json()['items']
                rows=[{k:x[k] for k in ('id','full_name','default_branch','fork','private','license','stargazers_count','archived','mirror_url')} for x in items]; tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(rows));tmp.replace(p)
            rows=json.loads(p.read_text()); yield from rows
            if len(rows)<100: break
            ceiling=rows[-1]['stargazers_count']-1


def fetch(row,temp):
    repo=row['full_name']; target=temp/f"{row['id']}.tgz"
    with session() as s, s.get(f"https://codeload.github.com/{repo}/tar.gz/refs/heads/{row['default_branch']}",stream=True,timeout=(15,60)) as r:
        r.raise_for_status()
        with target.open('wb') as f:
            for chunk in r.iter_content(1<<20):
                f.write(chunk)
                if f.tell()>160<<20: raise ValueError('archive too large')
    return target


def extract(row,archive,t,seen,n,limit,shards,prov):
    repo=row['full_name']; count=docs=0
    with tarfile.open(archive,'r|gz') as tar:
        tar.next(); sha=tar.pax_headers.get('comment','')
        if not re.fullmatch('[0-9a-f]{40}',sha):raise ValueError('missing archive commit')
        notices={}; candidates=[]; size=0
        for m in tar:
            p=PurePosixPath(m.name.partition('/')[2]); path=str(p)
            if not m.isfile(): continue
            if NOTICE.match(p.name):
                notices.setdefault(str(p.parent),[]).append(tar.extractfile(m).read() if m.size<100000 else b'');continue
            if p.suffix!='.tsx' or SKIP.search(path) or EXCLUDE.search(path) or not 150<=m.size<=90000: continue
            size+=m.size
            if size>160<<20: raise ValueError('excess TSX size')
            candidates.append((p,tar.extractfile(m).read()))
    root=notices.get('.',[])
    if len(root)!=1:return 0,0
    lic=b' '.join(root[0].lower().split())
    if not all(k in lic for k in (b'permission is hereby granted, free of charge',b'to deal in the software without restriction',b'the above copyright notice',b'the software is provided "as is"')) or len(lic)>2100: return 0,0
    notice=f"tsx-{row['id']}-{sha}-LICENSE.txt"
    for p,raw in candidates:
        if count>=limit:break
        if any(str(parent) in notices for parent in p.parents if str(parent)!='.'): continue
        try:text=raw.decode('utf8').strip().replace('\r\n','\n')
        except UnicodeError:continue
        if BAD.search(text) or max(map(len,text.splitlines()),default=0)>1200 or re.search(r'(?:@generated|all rights reserved|GNU (?:general|affero)|licensed under|SPDX-License-Identifier:(?! MIT\s))',text,re.I):continue
        b=text.encode(); h=digest(b)
        if h in seen:continue
        doc=b+b'\n'+SEP; nt=n(doc)-1
        if nt<=0:raise ValueError('invalid BPE count')
        if not shards or shards[-1].stat().st_size>=96_000_000:shards.append(t/f'{t.name}-tsx-{len(shards):03}.txt')
        with shards[-1].open('ab') as f:f.write(doc)
        prov.write(json.dumps(dict(repo=repo,revision=sha,path=str(p),licenses=['MIT'],notice='licenses/'+notice,sha256=h.hex(),tokens=nt,shard=shards[-1].name))+'\n')
        seen.add(h);count+=nt;docs+=1
    if docs:(t/notice).write_bytes(root[0])
    return count,docs


def main():
    WORK.mkdir(exist_ok=True); lock=(WORK/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    blocked=excluded();seen,total,done=inventory();n=native();print('indexed',len(seen),'documents; TSX',total,flush=True)
    if total>=QUOTA['tsx']:return
    skipped=WORK/'empty-ids.txt';done.update(map(int,skipped.read_text().split()) if skipped.exists() else [])
    batch=[]
    for row in candidates():
        repo=row['full_name'].lower();slug=repo.split('/')[-1]
        if row['id'] in done or row['private'] or row['fork'] or row['mirror_url'] or row['archived'] or (row['license'] or {}).get('spdx_id')!='MIT' or slug in blocked or 'aaclub' in repo or SKIP.search(repo) or eval_repo(repo):continue
        batch.append(row);done.add(row['id'])
        if len(batch)<4:continue
        if shutil.disk_usage(WORK).free<2<<30:raise OSError('less than 2 GiB free')
        tag='gh-tsx-'+hashlib.sha256(json.dumps([x['id'] for x in batch]).encode()).hexdigest()[:16];pn=tag+'.jsonl.gz'
        with tempfile.TemporaryDirectory(dir=WORK) as td:
            t=Path(td)/tag;t.mkdir();count=docs=0;shards=[];ids=[];empty=[]
            with concurrent.futures.ThreadPoolExecutor(4) as ex,gzip.open(t/pn,'wt',compresslevel=1) as prov:
                futures=[ex.submit(fetch,r,t) for r in batch]
                for r,f in zip(batch,futures):
                    try: archive=f.result()
                    except (requests.RequestException,ValueError) as e: print(r['full_name'],str(e),flush=True);continue
                    try:a,b=extract(r,archive,t,seen,n,QUOTA['tsx']-total-count,shards,prov)
                    except (tarfile.TarError,EOFError) as e: raise RuntimeError(r['full_name']) from e
                    finally:archive.unlink()
                    if b:ids.append(r['id'])
                    else:empty.append(r['id'])
                    count+=a;docs+=b
            if docs:
                checks={}
                for p in shards:
                    with p.open('rb') as f:checks[p.name]=hashlib.file_digest(f,'sha256').hexdigest()
                marker=t/(tag+'.json');marker.write_text(json.dumps(dict(source='GitHub public snapshots',github_ids=ids,provenance=pn,tokens={'tsx':count},documents={'tsx':docs},shards=checks),indent=2)+'\n')
                for p in shards:p.replace(ROOT/'code_ts'/p.name)
                for p in t.glob('*-LICENSE.txt'):p.replace(META/'licenses'/p.name)
                (t/pn).replace(META/pn);marker.replace(META/marker.name);total+=count
            with skipped.open('a') as fp:fp.writelines(f'{i}\n' for i in empty)
            print(tag,'added',count,'tokens /',docs,'documents; TSX',total,flush=True)
        if total>=QUOTA['tsx']:return
        batch=[]
    if total<QUOTA['tsx']:raise SystemExit(f'Candidate list exhausted at {total}')


if __name__=='__main__':main()
