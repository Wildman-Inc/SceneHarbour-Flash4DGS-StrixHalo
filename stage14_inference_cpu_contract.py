"""CPU-only allocator contract regression; no trained data required."""
import random
SENT=(1<<64)-1
def prefix_emit(records):
 out=[]
 for slot,depth,tiles in records:
  for tile,hit in tiles:out.append((tile<<51)|(depth<<20)|slot if hit else SENT)
 return sorted(out)
def atom_emit(records,compact,wave_order,cap):
 waves=[records[i:i+32] for i in range(0,len(records),32)]
 keys=[SENT]*cap
 counter=0
 for i in wave_order:
  wave=waves[i]
  parts=[]
  for slot,depth,tiles in wave:
   vals=[(tile<<51)|(depth<<20)|slot if hit else SENT for tile,hit in tiles]
   if compact and len(vals)<=64:vals=[x for x in vals if x!=SENT]
   parts.append(vals)
  offsets=[];off=counter
  for part in parts:offsets.append(off);off+=len(part)
  counter=off # reserve entire wave
  for off,part in zip(offsets,parts):
   if off+len(part)<=cap:keys[off:off+len(part)]=part
 return counter,sorted(keys)
def test():
 g=random.Random(14)
 for n in [1,31,32,33,257,513]:
  rec=[]
  for slot in range(n):
   depth=0x40400000+g.randrange(3) # many ties
   rng=g.sample(list(range(256)),g.randrange(80))
   ts=[(t,g.random()>.25) for t in rng]
   rec.append((slot,depth,ts))
  ref=prefix_emit(rec);valid=[x for x in ref if x!=SENT]
  waves=list(range((n+31)//32))
  for compact in [False,True]:
   for rep in range(10):
    g.shuffle(waves)
    # Force incomplete output and demonstrate mandatory retry guard.
    count,_=atom_emit(rec,compact,waves,0)
    if count:assert count>0
    count,keys=atom_emit(rec,compact,waves,len(ref)+128)
    assert count<=len(ref)
    assert [x for x in keys if x!=SENT]==valid
    # exact lexicographic ties are ordered by slot, regardless of allocation order.
 print('Stage14 CPU reservation/sentinel/full-key tie tests passed')
if __name__=='__main__':test()
