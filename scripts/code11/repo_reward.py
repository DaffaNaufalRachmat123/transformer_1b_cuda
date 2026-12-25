"""Test a bounded generated diff in an immutable task image, never on the host checkout."""
import difflib,json,os,re,subprocess,tempfile,uuid
from pathlib import Path

def reward(iid,patch,root=None):
    if not re.fullmatch(r'[\w.\-]+__[\w.\-]+-\d+',iid):raise ValueError('Invalid task id')
    root=Path(root or os.environ.get('CODE11_HARNESS','rl_train_data/harness')).resolve();r=json.loads((root/'tasks'/(iid+'.json')).read_text());image=r['image'];assert re.fullmatch(r'docker\.io/swerebenchv2/[a-z0-9.\-]+:[^\s@]+@sha256:[a-f0-9]{64}',image)
    patch=re.sub(r'\A\s*<\|think\|>.*?<\|/think\|>','',patch,flags=re.S).strip('\r\n');fence=re.fullmatch(r'```(?:diff|patch|ts|tsx|typescript|go|python)?\n(.*?)\n```',patch,re.S);patch=(fence[1] if fence else patch)+'\n'
    if 'residual' in r:
        a=r['residual'];before=a['before'];after=patch
        if not after.strip() or before==after or len(after)>12000:return 0
        delta=list(difflib.unified_diff(before.splitlines(True),after.splitlines(True),n=max(len(before.splitlines()),len(after.splitlines()))));
        if not delta:return 0
        patch=a['prefix']+f"@@ -{a['old_start']},{len(before.splitlines())} +{a['new_start']},{len(after.splitlines())} @@\n"+''.join(delta[3:])+a['suffix']
    targets=re.findall(r'^diff --git a/([^\s]+) b/\1$',patch,re.M)
    if len(patch)>64000 or not targets or not patch.startswith('diff --git ') or set(targets)-set(r['files']) or any('..' in Path(f).parts or f.startswith('/') for f in targets):return 0
    if any(x.startswith(('rename ','copy ','new mode ','old mode ','new file mode 120','GIT binary patch')) for x in patch.splitlines()):return 0
    name='repo-reward-'+uuid.uuid4().hex
    # Docker on macOS may share HOME but not the per-user /var/folders TMPDIR.
    staging=os.environ.get('CODE11_DOCKER_TMP')
    if staging is None and os.uname().sysname=='Darwin':staging=Path.home()/'Library'/'Caches'/'code11-verifier'
    if staging is not None:Path(staging).mkdir(parents=True,exist_ok=True,mode=0o700)
    with tempfile.TemporaryDirectory(dir=staging) as tmp:
        d=Path(tmp);(d/'candidate.diff').write_text(patch);(d/'test.sh').write_text(r['script']);(d/'test.patch').write_text(r['test_patch']);(d/'config.json').write_text(json.dumps(r['config']));(d/'grade.py').write_bytes((root/'graders'/(r['parser']+'.py')).read_bytes());cmd=['docker','run','--pull=never','--rm','--name',name,'--network=none','--cap-drop=ALL','--security-opt=no-new-privileges','--pids-limit=256','--memory=4g','--cpus=2','--log-driver=none','--ulimit','fsize=134217728:134217728','--mount',f'type=bind,src={d},dst=/tests,readonly','-w',r['workdir']]
        cmd.append('--platform=linux/amd64')
        for e in r['env'] or []:cmd.extend(['--env',e['name']+'='+e['value']]);
        cmd.extend(['--entrypoint','/bin/bash',image,'-c','git apply --whitespace=nowarn /tests/candidate.diff || exit 42; bash /tests/test.sh >/tmp/code11-test.log 2>&1 || exit 43; test -s /logs/verifier/report.json || exit 43; test "$(cat /logs/verifier/reward.txt)" = 1 || exit 42'])
        try:res=subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=2000)
        except subprocess.TimeoutExpired:
            subprocess.run(['docker','rm','-f',name],capture_output=True);return 0
        if res.returncode==42:return 0
        if res.returncode:raise RuntimeError(f'RL test environment unavailable for {iid} (rc={res.returncode}): '+res.stderr.decode(errors='replace')[:500])
        return 1
