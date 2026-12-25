"""Publish older repository snapshots for overlap with post-training without mining gold patches."""
import gzip,hashlib,json,re,tarfile,tempfile
from collections import Counter
from corpus import CACHE,META,ROOT,BUCKET,SKIP,BAD,native,eval_repo,digest,Path

def main():
    n=native();raw=(CACHE/'old-code.hashes').read_bytes();seen={raw[i:i+32] for i in range(0,len(raw),32)};META.mkdir(exist_ok=True);notice=META/'licenses';notice.mkdir(exist_ok=True);counts=Counter();docs=Counter();info={};files={};pn='early-documents.jsonl.gz'
    with tempfile.TemporaryDirectory(dir=META) as td:
        t=Path(td)
        with gzip.open(t/pn,'wt') as log:
            for f in sorted(CACHE.glob('*@*.tar.gz')):
                repo,sha=f.name[:-7].split('@');repo=repo.replace('__','/');
                if eval_repo(repo):continue
                with tarfile.open(f) as arch:
                    members=[m for m in arch if m.isfile()];labels=[m for m in members if re.fullmatch(r'[^/]+/(?:LICENSE|COPYING)(?:\.\w+)?',m.name,re.I)]
                    if not any(re.search(rb'permission is hereby granted|apache license|redistribution and use in source',arch.extractfile(m).read(),re.I) for m in labels):continue
                    for m in labels:(notice/(f.name.split('@')[0]+'_'+Path(m.name).name)).write_bytes(arch.extractfile(m).read())
                    info[repo]=sha
                    for m in members:
                        path=m.name.partition('/')[2];ext=path.split('.')[-1];
                        if ext not in BUCKET or SKIP.search(repo+'/'+path) or not 150<m.size<90000:continue
                        b=arch.extractfile(m).read().strip().replace(b'\r\n',b'\n');d=digest(b);
                        try:text=b.decode()
                        except UnicodeError:continue
                        if d in seen or BAD.search(text) or max(map(len,text.splitlines()),default=0)>1200:continue
                        if ext not in files:files[ext]=(t/('early-'+ext+'.txt')).open('wb')
                        doc=b+b'\n<|endoftext|>\n';nt=n(doc)-1;counts[ext]+=nt;docs[ext]+=1;seen.add(d);files[ext].write(doc);log.write(json.dumps(dict(repo=repo,path=path,revision=sha,sha256=d.hex(),tokens=nt,shard=Path(files[ext].name).name))+'\n')
        shards={};
        for ext,fp in files.items():
            fp.close();src=Path(fp.name);shards[src.name]=hashlib.file_digest(src.open('rb'),'sha256').hexdigest();dst=ROOT/BUCKET[ext];dst.mkdir(exist_ok=True);src.replace(dst/src.name)
        (t/pn).replace(META/pn);(META/'early.json').write_text(json.dumps(dict(tokens=counts,documents=docs,shards=shards,sources=info,provenance=pn),indent=2)+'\n');print(counts)
if __name__=='__main__':main()
