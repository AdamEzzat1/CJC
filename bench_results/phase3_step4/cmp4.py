"""Step 4 against 15d911d: which graphs change, and is every change explained?

Allowed: any change in a graph with elu or selu (expm1), and changes of
entries that were NaN before (strong zeros, Kahan with infinities).
"""
import json, sys, struct, collections, re
f = lambda h: struct.unpack('>d', bytes.fromhex(h))[0]
HEX = re.compile(r'"([0-9a-f]{16})"')
old = [json.loads(l) for l in open(sys.argv[1])]; new = [json.loads(l) for l in open(sys.argv[2])]
assert len(old) == len(new)
why = collections.Counter(); bad = []
for a, b in zip(old, new):
    assert a['id'] == b['id'] and a['nodes'] == b['nodes']
    ops = sorted({n['op'] + (':' + n['act'] if n.get('act') else '') for n in a['nodes']})
    elu = any('elu' in o for o in ops)
    for k in ('value', 'grads', 'hvps'):
        ja, jb = json.dumps(a.get(k)), json.dumps(b.get(k))
        if ja == jb: continue
        if elu: why[k + ': graph has elu/selu'] += 1; continue
        xa, xb = HEX.findall(ja), HEX.findall(jb)
        if len(xa) == len(xb) and all(x == y or f(x) != f(x) for x, y in zip(xa, xb)):
            why[k + ': only entries that were NaN'] += 1; continue
        bad.append((a['id'], k, ops))
print(len(old), 'graphs; changes explained:', dict(why))
print('UNEXPLAINED', len(bad), bad[:10])
