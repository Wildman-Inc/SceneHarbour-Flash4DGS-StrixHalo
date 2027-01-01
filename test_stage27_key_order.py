"""Stage27 algorithm contract tests, independent CPU sanity checks.
GPU compact validation additionally compares every sorted key against the CPU
reference over the full official checkpoint, without entering timed frames.
"""
import random
r=random.Random(27)
cases=1000
for _ in range(cases):
    n=r.randrange(1,2049)
    # Force repeated depth bit patterns and unique slot IDs, incl high bits.
    keys=[(r.randrange(32)+0x3f000000,r.randrange(1<<19)) for i in range(n)]
    ids=r.sample(range(1<<19),n)
    keys=[(depth,i) for (depth,_),i in zip(keys,ids)]
    expected=sorted(keys)
    for bits in (4,8):
        vals=keys[:]
        mask=(1<<bits)-1
        for field,width in ((1,19),(0,32)):
            for shift in range(0,width,bits):
                bins=[[] for _ in range(1<<bits)]
                for key in vals:bins[(key[field]>>shift)&mask].append(key)
                vals=[key for b in bins for key in b]
        assert vals==expected
    vals=sorted(keys,key=lambda v:v[0])
    i=0
    while i<n:
        k=i+1
        while k<n and vals[k][0]==vals[i][0]:k+=1
        vals[i:k]=sorted(vals[i:k],key=lambda v:v[1])
        i=k
    assert vals==expected
print(f"{cases} forced-depth-tie cases passed, 4/8-bit stable radix and depth-only tie repair")
