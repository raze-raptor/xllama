# gguf_types.py <file>: tensor types/shapes from a GGUF header (pure Python, header bytes only)
import struct, sys, collections
f = open(sys.argv[1], 'rb'); rd = lambda fmt: struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))
assert f.read(4) == b'GGUF'; ver, = rd('I'); nt, nkv = rd('QQ')
def s(): n, = rd('Q'); return f.read(n).decode('utf-8', 'replace')
SZ = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def val(t):
    if t == 8: return s()
    if t == 9:
        et, n = rd('IQ'); a = [val(et) for _ in range(n)]; return a if n < 64 else f'<{n} items>'
    return rd(SZ[t])[0]
kv = {}
for _ in range(nkv):
    k = s(); t, = rd('I'); kv[k] = val(t)
for k, v in kv.items():
    if any(x in k for x in ('expert', 'block_count', 'embedding_length', 'feed_forward', 'file_type')): print(k, v)
TN = {0:'f32',1:'f16',2:'q4_0',8:'q8_0',10:'q2_K',11:'q3_K',12:'q4_K',13:'q5_K',14:'q6_K',16:'iq2_xxs',17:'iq2_xs',18:'iq3_xxs',19:'iq1_s',20:'iq4_nl',21:'iq3_s',22:'iq2_s',23:'iq4_xs',30:'bf16'}
by = collections.Counter(); ex = []
for _ in range(nt):
    name = s(); nd, = rd('I'); dims = rd('Q' * nd); t, = rd('I'); rd('Q')
    by[TN.get(t, t)] += 1
    if 'blk.1.' in name or 'blk.0.' in name: ex.append((name, dims, TN.get(t, t)))
print(dict(by)); print('\n'.join(map(str, ex)))
