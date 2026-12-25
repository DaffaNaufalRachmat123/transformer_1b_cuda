"""Matched synthetic inputs for MLX vs original pretrain cubin on a real RTX 4090.

Mode mlx/cuda writes a new NPZ; compare consumes two NPZ and fails on ANY bit.
No training files or checkpoints. Requires numpy; cuda also requires CuPy 12.x CUDA build.
"""
import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ELF = Path(__file__).resolve().parents[2]/'artifacts/63050345/train_pretrain_cuda'
ELF_HASH = '18ba0903469e0614055be0bcf4aa3ce990c1c2b744fd30409d12a69ea35a390a'
R,V,D = 8,513,17
SCHEMA = {'loss':((R,),'<f4'),'dlogits':((R,V),'<f2'),'accum':((V,D),'<f4'),'tied':((V,D),'<f2')}


def inputs():
    # No dependency on a random generator or saved model; include masked
    # targets, fractional weights, vocabulary tail, nonzero seed, duplicate IDs.
    def pattern(shape,mod,div):
        i=np.arange(np.prod(shape),dtype=np.int64)
        return (((i*37+i//7)%mod-mod//2)/div).astype('<f2').reshape(shape)
    return (pattern((R,V),223,16), np.array([0,512,44,71,8,233,12,55],'<i4'),
            np.array([1,1,0,0.5,1,0,0.25,1],'<f4'), pattern((V,D),191,32),
            np.array([0,512,44,44,44,44,512,0],'<i4'),pattern((R,D),157,64))


def mlx_run(a):
    import mlx.core as mx
    if not mx.metal.is_available(): raise RuntimeError('Metal required')
    mx.set_default_device(mx.gpu)
    x,t,m,seed,ids,dx=map(mx.array,a); x=x.astype(mx.float32)
    top=mx.max(x,axis=1,keepdims=True); ex=mx.exp(x-top)
    lanes=mx.zeros((R,256));
    for start in range(0,V,256):
        part=ex[:,start:start+256]; lanes=lanes+mx.pad(part,[(0,0),(0,256-part.shape[1])])
    for width in (128,64,32,16,8,4,2,1): lanes=lanes[:,:width]+lanes[:,width:width*2]
    loss=mx.where(m>0,-(x[mx.arange(R),t]-top[:,0]-mx.log(lanes[:,0]))*m,0.)
    dl=((ex/lanes-(mx.arange(V)==t[:,None]).astype(mx.float32))*m[:,None]).astype(mx.float16)
    acc=seed.astype(mx.float32).at[ids].add(dx.astype(mx.float32))
    return [np.asarray(y) for y in (loss,dl,acc,acc.astype(mx.float16))],mx.device_info()['device_name']


def cuda_run(a):
    import cupy as cp
    device=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name'].decode()
    if 'RTX 4090' not in device: raise RuntimeError(f'expected RTX 4090, found {device}')
    if hashlib.sha256(ELF.read_bytes()).hexdigest()!=ELF_HASH: raise ValueError('wrong ELF')
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(['cuobjdump','--extract-elf','all',str(ELF)],cwd=tmp,check=True)
        candidates=[p for p in Path(tmp).glob('*.cubin') if b'_Z17ce_fwd_bwd_kernel' in p.read_bytes()]
        if len(candidates)!=1: raise ValueError(f'expected one CE cubin: {candidates}')
        path=candidates[0]
        module=cp.RawModule(path=str(path));x,t,m,seed,ids,dx=map(cp.asarray,a)
        loss,dl,acc,tied=[cp.empty(shape,dtype) for shape,dtype in SCHEMA.values()]
        def launch(name,blocks,args,shared=0):
            module.get_function(name)((blocks,),(256,),args,shared_mem=shared)
        launch('_Z17ce_fwd_bwd_kernelPK6__halfPKiPKfPfPS_ii',R,(x,t,m,loss,dl,np.int32(R),np.int32(V)),1024)
        size=np.uint64(V*D); blocks=(V*D+255)//256
        launch('_Z22f16_to_f32_seed_kernelPK6__halfPfm',blocks,(seed,acc,size))
        launch('_Z24embed_scatter_add_kernelPK6__halfPKiPfiii',(R*D+255)//256,(dx,ids,acc,*map(np.int32,(R,D,V))))
        launch('_Z21f32_to_f16_add_kernelPKfP6__halfm',blocks,(acc,tied,size))
        return [v.get() for v in (loss,dl,acc,tied)],device


def digest(x): return hashlib.sha256(x.tobytes()).hexdigest()


def compare(left,right):
    ok=True
    with np.load(left,allow_pickle=False) as a,np.load(right,allow_pickle=False) as b:
        for data,backend in [(a,'cuda'),(b,'mlx')]:
            if data['backend'].item()!=backend or data['input_hash'].item()!=input_hash(): raise ValueError('backend/fixture mismatch')
        if a['elf'].item()!=ELF_HASH: raise ValueError('ELF mismatch')
        for name,(shape,dtype) in SCHEMA.items():
            x,y=a[name],b[name]
            if any(v.shape!=shape or v.dtype!=np.dtype(dtype) for v in (x,y)): raise ValueError(name)
            unsigned=f'<u{x.itemsize}'; diff=x.view(unsigned)!=y.view(unsigned); count=int(diff.sum())
            print(name,'RTX',digest(x),'MLX',digest(y),'different elements',count)
            if count:
                idx=tuple(np.argwhere(diff)[0]); print(' first',idx,x[idx].tobytes().hex(),y[idx].tobytes().hex());ok=False
    return ok


def input_hash(): return hashlib.sha256(b''.join(x.tobytes() for x in inputs())).hexdigest()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['cuda','mlx','compare']);parser.add_argument('files',nargs='+',type=Path);args=parser.parse_args()
    if args.mode=='compare':
        if len(args.files)!=2: parser.error('compare requires RTX.npz MLX.npz')
        raise SystemExit(0 if compare(*args.files) else 1)
    if len(args.files)!=1: parser.error('one new output path required')
    a=inputs();values,dev=(cuda_run if args.mode=='cuda' else mlx_run)(a)
    # Independent scalar-order CPU answer for the exact dyadic scatter fixture.
    expected=a[3].astype('<f4');np.add.at(expected,a[4],a[5].astype('<f4'))
    if any(not np.isfinite(v).all() for v in values): raise ValueError('nonfinite result')
    for got,want in zip(values[2:],(expected,expected.astype('<f2'))):
        if got.tobytes()!=want.tobytes(): raise ValueError('seed/scatter/cast mismatch')
    # Independent float64 CE sanity check (not an RTX parity test).
    x=a[0].astype(np.float64);t=a[1];m=a[2]; lse=np.logaddexp.reduce(x,axis=1)
    np.testing.assert_allclose(values[0],(lse-x[np.arange(R),t])*m,rtol=2e-6,atol=1e-6)
    p=np.exp(x-lse[:,None]);p[np.arange(R),t]-=1
    np.testing.assert_allclose(values[1],p*m[:,None],rtol=5e-4,atol=3e-8)
    with args.files[0].open('xb') as f:
        np.savez(f,backend=args.mode,device=dev,elf=ELF_HASH if args.mode=='cuda' else '',input_hash=input_hash(),**dict(zip(SCHEMA,values)))
    print(dev,'input',input_hash());print({n:digest(v) for n,v in zip(SCHEMA,values)})
