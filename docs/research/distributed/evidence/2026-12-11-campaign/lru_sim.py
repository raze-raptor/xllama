# lru_sim.py <route.txt>: LRU hit rate of an expert cache over a decode routing trace.
# Each line "<weight name> <expert>"; gate/up/down of one expert count as one cache entry per layer.
import sys, collections
seq = []
for l in open(sys.argv[1]):
    p = l.split()
    if len(p) == 2 and 'gate' in p[0]:   # one entry per (layer, expert): count the gate access only
        seq.append((p[0].split('.')[1], int(p[1])))
uniq = len(set(seq)); layers = len({l for l, _ in seq})
print(f"accesses {len(seq)} layers {layers} distinct (layer,expert) {uniq} of {layers*256}")
def lru(cap):
    c = collections.OrderedDict(); h = 0
    for k in seq:
        if k in c: h += 1; c.move_to_end(k)
        else:
            c[k] = 1
            if len(c) > cap: c.popitem(last=False)
    return h / len(seq)
for frac in (0.05, 0.1, 0.2, 0.3, 0.5):
    cap = int(layers * 256 * frac); print(f"cache {int(frac*100)}% of experts ({cap}): hit {lru(cap)*100:.1f}%")
assert lru(layers * 256) == 1 - uniq / len(seq)   # infinite cache = only compulsory misses
