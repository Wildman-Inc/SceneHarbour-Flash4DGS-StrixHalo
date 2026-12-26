from pathlib import Path
p=Path('official_cps_tune.py');s=p.read_text(encoding='utf-8-sig')
s=s.replace("run('scan',lambda:torch.cumsum(self.counts,dim=0,out=self.cum));tic=time.perf_counter();n=int(self.cum[-1].item());", "counts=self.counts[:N];cum=self.cum[:N];run('scan',lambda:torch.cumsum(counts,dim=0,out=cum));tic=time.perf_counter();n=int(cum[-1].item());")
p.write_text(s,encoding='utf-8')
