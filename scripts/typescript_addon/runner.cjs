// One isolated container per model completion. Expected outputs stay on the host.
const fs = require('node:fs');
const cp = require('node:child_process');
const { code, inputs, typeTests } = JSON.parse(fs.readFileSync(0, 'utf8'));
if (typeof typeTests === 'string') {
  if (!code.trim() || /@ts-|\/\/\/|\/\*|\b(?:import|namespace|module|global)\b/.test(code)) process.exit(1);
  fs.writeFileSync('types.ts', 'export {};\n' + code + '\n;\n' + typeTests);
  cp.execFileSync('tsc', ['--noEmit','--strict','--target','ES2022','--skipLibCheck','types.ts'], {timeout:12000,stdio:'ignore'});
  process.stdout.write('true');
  process.exit(0);
}
fs.writeFileSync('solution.ts', code);
cp.execFileSync('tsc', ['--strict', '--target', 'ES2022', '--module', 'commonjs', '--skipLibCheck', 'solution.ts'], {timeout: 12000, stdio: 'ignore'});
const { solve } = require('/tmp/solution.js');
process.stdout.write(JSON.stringify(inputs.map(value => solve(value))));
