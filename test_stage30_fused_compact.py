"""CPU-only Stage30 membership/order/packed-key bounded tie repair oracle."""
import random
from collections import Counter
R = random.Random(20270102)
CAP = 2048
TIE_LIMIT = 16

def fused(shards, packed):
    records = [p for shard in shards for p in shard]
    n = len(records)
    if not n:
        return [], False
    if not packed:
        return sorted(records), False
    m = max(32, 1 << (n - 1).bit_length())
    mask = m - 1
    keys = sorted([(v[0] & ~mask) | k for k, v in enumerate(records)])
    fallback = any((keys[k]&~mask) == (keys[k+TIE_LIMIT]&~mask)
                   for k in range(n-TIE_LIMIT))
    if fallback:
        return sorted(records), True
    out = [None] * n
    for k, key in enumerate(keys):
        local, bucket = key & mask, key & ~mask
        first = k
        while first and keys[first-1]&~mask == bucket:
            first -= 1
        rank = 0
        j = first
        while j < n and keys[j]&~mask == bucket:
            other = keys[j]&mask
            rank += ((records[other],other) < (records[local],local))
            j += 1
        dest = first+rank
        assert out[dest] is None
        out[dest] = records[local]
    return out, False

def shard_assign(records):
    shards=[[] for _ in range(32)]
    for k,p in enumerate(records):
        shards[k%32].append(p)
    assert all(len(s)<=64 for s in shards)
    return shards

cases=0; samples=0; fallbacks=0
for n in [0,1,2,15,16,17,31,32,33,63,64,65,127,128,129,255,256,257,511,512,513,1023,1024,1025,2047,2048]:
    for pattern in range(6):
        for rep in range(9):
            points=[]
            for i in range(n):
                # Random finite positive depth bits or forced equal/near/tie cases.
                base=0x3f000000
                d=(base+R.randrange(0,0x1000000) if pattern==0 else
                   base+R.randrange(0,64) if pattern==1 else
                   base if pattern==2 else
                   base+(i//16)*2048+R.randrange(16) if pattern==3 else
                   base+(i//17)*2048+R.randrange(16) if pattern==4 else
                   base+R.randrange(0,3))
                slot=(i if pattern!=5 else R.randrange(max(1,n//8)))
                points.append((d,slot))
            # Duplicate slot IDs with same depth are invalid for genuine projection,
            # but tie rank handles exact duplicate tuples without collision.
            R.shuffle(points)
            shards=shard_assign(points)
            expected=sorted(points)
            exact,_=fused(shards,False)
            got, fallback=fused(shards,True)
            assert exact==expected==got and Counter(got)==Counter(points)
            cases+=1; samples+=n; fallbacks+=int(fallback)
print(dict(cases=cases,pairs=samples,heavy_tie_fallbacks=fallbacks,exact=True))
