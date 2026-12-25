"""Original small TS engineering fixtures; no code from the retail holdout.

Each tuple defines an input type, output type, alternative *specifications*
(not random renames), example inputs, and independently specified result vectors.
Sibling policies provide naturally matched, type-correct negative candidates.
"""
# description, code, expected values
CONTRACTS = {
 'empty-label': ('string | null', 'string', [None,'','  ',' Ada '], [
  ('Trim the label; use Unknown for null or blank.', 'x?.trim() || "Unknown"',['Unknown','Unknown','Unknown','Ada']),
  ('Preserve even empty strings; use Unknown only for null.', 'x ?? "Unknown"',['Unknown','','  ',' Ada ']),
  ('Trim non-null labels, preserving blank; use Unknown only for null.', 'x?.trim() ?? "Unknown"',['Unknown','','','Ada'])]),
 'page-index': ('number','number',[-1,0,1,2.8,9],[
  ('Convert one-based page to zero-based index, floor and clamp at zero.', 'Math.max(0, Math.floor(x) - 1)',[0,0,0,1,8]),
  ('Convert zero-based index to one-based page, floor and clamp at one.', 'Math.max(1, Math.floor(x) + 1)',[1,1,2,3,10])]),
 'selection': ('string[]','string[]',[[],['b','a','b','c'],['a','a']],[
  ('Remove duplicates in first-occurrence order.', '[...new Set(x)]',[[],['b','a','c'],['a']]),
  ('Remove duplicates and sort the remaining ASCII keys ascending.', '[...new Set(x)].sort()',[[],['a','b','c'],['a']]),
  ('Keep the keys occurring exactly once in their original order.', 'x.filter(v => x.indexOf(v) === x.lastIndexOf(v))',[[],['a','c'],[]])]),
 'query-value': ('string','string | null',['','q=','q=a&q=b','other=x','q=a+b'],[
  ('Return the first q query parameter, preserving an empty value; absent means null.', 'new URLSearchParams(x).get("q")',[None,'','a',None,'a b']),
  ('Return the last q query parameter; absent means null.', 'new URLSearchParams(x).getAll("q").at(-1) ?? null',[None,'','b',None,'a b'])]),
 'nullable-list': ('(number | null)[]','number[]',[[],[0,None,-2,3],[None,0]],[
  ('Remove only null measurements; zero and negative values are valid.', 'x.filter((n): n is number => n !== null)',[[],[0,-2,3],[0]]),
  ('Keep only strictly positive measurements.', 'x.filter((n): n is number => n !== null && n > 0)',[[],[3],[]]),
  ('Convert missing measurements to zero without changing length.', 'x.map(n => n ?? 0)',[[],[0,0,-2,3],[0,0]])]),
 'retry-status': ('number','boolean',[200,408,429,499,500,503,599,600],[
  ('Retry only HTTP 5xx responses.', 'x >= 500 && x < 600',[False,False,False,False,True,True,True,False]),
  ('Retry HTTP 408, 429 and 5xx responses.', 'x === 408 || x === 429 || (x >= 500 && x < 600)',[False,True,True,False,True,True,True,False])]),
 'join-path': ('[string, string]','string',[['/api/','/items'],['/',''],['/a//','//b'],['/a','b']],[
  ('Join with exactly one boundary slash, including for an empty suffix.', 'x[0].replace(/\\/+$/, "") + "/" + x[1].replace(/^\\/+/, "")',['/api/items','/','/a/b','/a/b']),
  ('Join with one slash for nonempty suffixes, preserving the base verbatim when suffix is empty.', 'x[1] ? x[0].replace(/\\/+$/, "") + "/" + x[1].replace(/^\\/+/, "") : x[0]', ['/api/items','/','/a/b','/a/b'])]),
 'merge-flags': ('{ base: boolean; override?: boolean }','boolean',[{'base':True},{'base':True,'override':False},{'base':False,'override':True},{'base':False}], [
  ('Explicit override wins, even false. Otherwise inherit base.', 'x.override ?? x.base',[True,False,True,False]),
  ('Enable when either base or override is true.', 'x.base || x.override === true',[True,True,True,False])]),
 'sort-order': ('number[]','number[]',[[],[10,2,0],[-1,4,4]],[
  ('Return an ascending numeric sort without mutating the input.', '[...x].sort((a,b) => a-b)',[[],[0,2,10],[-1,4,4]]),
  ('Return a descending numeric sort without mutating the input.', '[...x].sort((a,b) => b-a)',[[],[10,2,0],[4,4,-1]])]),
 'visible-count': ('{hidden?: boolean}[]','number',[[],[{}, {'hidden':True},{'hidden':False}],[{}]], [
  ('Count visible rows; a missing hidden flag means visible.', 'x.filter(r => r.hidden !== true).length',[0,2,1]),
  ('Count only rows explicitly marked visible with hidden=false.', 'x.filter(r => r.hidden === false).length',[0,1,0])]),
 'cache-age': ('{age: number; ttl: number}','boolean',[{'age':1,'ttl':2},{'age':2,'ttl':2},{'age':3,'ttl':2},{'age':0,'ttl':0}], [
  ('Entry is fresh strictly before TTL; equality is expired.', 'x.age < x.ttl',[True,False,False,False]),
  ('Entry remains fresh through the TTL boundary, inclusive.', 'x.age <= x.ttl',[True,True,False,True])]),
 'decimal-id': ('string','boolean',['','0','42','042','-1','4.2',' 2'], [
  ('Accept unsigned ASCII decimal strings, allowing leading zeros.', '/^[0-9]+$/.test(x)',[False,True,True,True,False,False,False]),
  ('Accept only canonical unsigned ASCII decimal strings; 0 is valid, 042 is not.', '/^(0|[1-9][0-9]*)$/.test(x)',[False,True,True,False,False,False,False])]),
 'range-filter': ('number[]','number[]',[[],[-1,0,1,9,10,11],[10]],[
  ('Return values in the closed interval [0,10].','x.filter(n => n >= 0 && n <= 10)',[[],[0,1,9,10],[10]]),
  ('Return values in the half-open interval [0,10).','x.filter(n => n >= 0 && n < 10)',[[],[0,1,9],[]])]),
 'extension': ('string','string | null',['foo','a.ts','.env','file.','a.test.ts'],[
  ('Return the last nonempty extension. Single leading dots mark hidden files, not extensions.', 'x.lastIndexOf(".") > 0 && !x.endsWith(".") ? x.slice(x.lastIndexOf(".") + 1) : null',[None,'ts',None,None,'ts']),
  ('Return everything after the first dot, unless the first dot is leading or trailing.', 'x.indexOf(".") > 0 && x.indexOf(".") < x.length - 1 ? x.slice(x.indexOf(".") + 1) : null',[None,'ts',None,None,'test.ts'])]),
 'role-check': ('string[]','boolean',[[],['read'],['write'],['read','write'],['admin']], [
  ('Allow only if both read and write roles exist.', 'x.includes("read") && x.includes("write")',[False,False,False,True,False]),
  ('Allow if either read or write exists.', 'x.includes("read") || x.includes("write")',[False,True,True,True,False])]),
 'queue-end': ('string[]','string | null',[[],['first'],['first','last'],['','x']], [
  ('Peek the oldest entry (index zero); return null for an empty queue.', 'x[0] ?? null',[None,'first','first','']),
  ('Peek the newest entry (last index); return null for an empty queue.', 'x.at(-1) ?? null',[None,'first','last','x'])]),
}
# Case distinguishing an empty suffix on a base without a trailing separator.
CONTRACTS['join-path'][2].append(['/api',''])
CONTRACTS['join-path'][3][0][2].append('/api/')
CONTRACTS['join-path'][3][1][2].append('/api')
