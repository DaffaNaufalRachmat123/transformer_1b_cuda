"""Validate a 10B -> 11.5B resume and compute weights from the published inventory.

For partial collections only budget the measured tokens; unfilled quota stays with v8.
Print shell assignments (no external text is interpolated). Also callable from notebooks.
"""
import argparse,json,math,shlex
from collections import Counter
from pathlib import Path

def tensor_header(file, dtype):
    with file.open('rb') as stream:
        length=int.from_bytes(stream.read(8),'little')
        if not 2<=length<=16*1024*1024:raise ValueError(f'Invalid tensor header: {file}')
        header=json.loads(stream.read(length))
    header.pop('__metadata__',None);end=0
    for t in sorted(header.values(),key=lambda t:t['data_offsets'][0]):
        start,stop=t['data_offsets'];shape=t['shape']
        if t['dtype']!=dtype or start!=end or not shape or min(shape)<=0 or stop-start!=math.prod(shape)*{'F32':4,'F16':2}[dtype]:raise ValueError(f'Invalid tensor layout: {file}')
        end=stop
    if file.stat().st_size!=8+length+end:raise ValueError(f'Truncated tensor data: {file}')
    return {k:v['shape'] for k,v in header.items()}

def settings(corpus,checkpoint,base=None):
    corpus,checkpoint=Path(corpus),Path(checkpoint);base=base or dict(EN=.26,JA=.30,CODE=.19,MATH=.14,MIXED=.11)
    if not all(math.isfinite(x) and x>=0 for x in base.values()) or abs(sum(base.values())-1)>.005:raise ValueError('Old bucket weights must sum to one')
    state=dict(l.split('=',1) for l in (checkpoint/'train_state.txt').read_text().splitlines() if '=' in l)
    model=tensor_header(checkpoint/'ckpt_pretrain.safetensors','F16');optim=tensor_header(checkpoint/'ckpt_optim.safetensors','F32')
    names=['embed','final_rms']+[f'layer.{i}.{p}' for i in range(24) for p in ('wq','wk','wv','wo','w1','w2','w3','rms_attn','rms_ffn')]
    if model.get('embed.weight')!=[49152,1280] or any(not model.get(k+'.weight') or any(optim.get(p+k)!=model[k+'.weight'] for p in ('m.','v.')) for k in names):raise ValueError('Incomplete or incompatible model/optimizer pair for the active 500M run')
    processed=int(state['tokens_processed']);anchor=int(state.get('extension_anchor',0)) or processed;remaining=11_500_000_000-anchor
    if not anchor<=processed<11_500_000_000:raise ValueError('Inconsistent extension anchor or run already finished')
    if not 5_000_000_000<=anchor<10_000_000_000:raise ValueError('Use active complete 5B+ checkpoint, not the old local snapshot')
    total=Counter()
    for f in sorted((corpus/'code11_metadata').glob('*.json')):
        j=json.loads(f.read_text());
        if 'shards' not in j:continue
        for name in j['shards']:
            found=list(corpus.glob('code_*/'+name))
            if len(found)!=1 or found[0].stat().st_size<=0:raise ValueError('Missing code shard: '+name)
        total.update(j['tokens'])
    new={'TS':min(350e6,total['ts'])+min(250e6,total['tsx']),'GO':min(500e6,total['go']),'PY':min(400e6,total['py'])}
    if not all(new.values()):raise ValueError('Mount updated corpus including all three new streams and code11_metadata')
    share=1-sum(new.values())/remaining
    return {'TW_EXTEND_10B':'1',**{'TW_W_'+k:f'{v*share:.10f}' for k,v in base.items()},**{'TW_W_'+k:f'{v/remaining:.10f}' for k,v in new.items()}}

if __name__=='__main__':
    import os
    p=argparse.ArgumentParser();p.add_argument('corpus');p.add_argument('checkpoint');a=p.parse_args();defaults=dict(EN=.27,JA=.30,CODE=.19,MATH=.15,MIXED=.09);b={k:float(os.getenv('TW_W_'+k) or v) for k,v in defaults.items()};print('\n'.join('export '+k+'='+shlex.quote(v) for k,v in settings(a.corpus,a.checkpoint,b).items()))
