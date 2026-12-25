"""Finish the pinned bulk collection serially, sharing the cross-language dedup index.

Run after all PR and initial Stack downloads finish. One parquet at a time is
retained beyond the initial three. An interrupted invocation resumes at markers.
"""
import shutil
from corpus import CACHE, META, QUOTA, collect, json, Counter
from reservations import main as reserve

def main():
    reserve()
    for i in range(15):
        for language,limit in [('typescript',6),('go',6),('python',15)]:
            if i>=limit:continue
            if shutil.disk_usage(CACHE).free<4*1024**3:raise OSError('Less than 4 GiB available to stage a pinned parquet and its output')
            collect(language,[i])
        counts=Counter()
        for marker in META.glob('*.json'):counts.update(json.loads(marker.read_text()).get('tokens',{}))
        if all(counts[k]>=v for k,v in QUOTA.items()):break
    print('Remaining unique-token shortfall:',{k:max(0,v-counts[k]) for k,v in QUOTA.items()},flush=True)
if __name__=='__main__':main()
