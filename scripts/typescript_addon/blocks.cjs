// Extract bounded function bodies / JSX subtrees from source; never evaluate modules.
const ts = require(process.env.TS_COMPILER);
const rl = require('node:readline').createInterface({input:process.stdin});
rl.on('line', line => {
  const {path, text} = JSON.parse(line);
  const file=ts.createSourceFile(path,text,ts.ScriptTarget.Latest,true,path.endsWith('.tsx')?ts.ScriptKind.TSX:ts.ScriptKind.TS);
  const out=[];
  function walk(node) {
    const block=ts.isBlock(node)&&ts.isFunctionLike(node.parent);
    const jsx=ts.isJsxElement(node)||ts.isJsxSelfClosingElement(node);
    if(block||jsx){
      const a=node.getStart(file), b=node.end;const answer=text.slice(a,b);
      if(answer.length>=45&&answer.length<=750&&/\n/.test(answer)&&(!block||!answer.includes('throw new Error("Not implemented'))){
        const left=text.slice(Math.max(0,a-900),a).split('\n').slice(-13).join('\n');
        const right=text.slice(b,b+490).split('\n').slice(0,8).join('\n');
        out.push([a,b,jsx?'restore_jsx':'restore_function_body',left+'/* MISSING */'+right,answer]);
      }
    }
    ts.forEachChild(node,walk);
  }
  if(!file.parseDiagnostics.length)walk(file);
  process.stdout.write(JSON.stringify(out)+'\n');
});
