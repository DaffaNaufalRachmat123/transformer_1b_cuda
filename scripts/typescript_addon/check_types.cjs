// Batch isolated module-scoped compiler tests at collection time; no emit/execution.
const fs=require('node:fs');
const ts=require(process.env.TS_COMPILER);
const dir=process.argv[2];const paths=fs.readdirSync(dir).filter(p=>p.endsWith('.ts')).map(p=>dir+'/'+p);
const program=ts.createProgram(paths,{strict:true,noEmit:true,skipLibCheck:true,target:ts.ScriptTarget.ES2022,types:[]});
const bad=new Set(ts.getPreEmitDiagnostics(program).map(d=>d.file?.fileName));
if (bad.has(undefined)) throw Error('global compiler diagnostic');
console.log(JSON.stringify(paths.filter(p=>!bad.has(p)).map(p=>p.split('/').pop())));
