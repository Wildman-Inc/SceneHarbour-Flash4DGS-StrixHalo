from pathlib import Path
s=Path('rdna_official_cps_v2.hip').read_text()
# Reuse our own Stage2 microtile arithmetic, but keep official-sized 16x16 bins.
start=s.index('template<int BATCH,bool FAST,bool EARLY> __global__ void compose_micro32')
end=s.index('extern "C" __declspec(dllexport) int rdna_compose_micro',start)
c=s[start:end]
micro=c.replace('compose_micro32','compose_micro16').replace('list[8]','list[2]').replace('threadIdx.y*16+threadIdx.x','threadIdx.y*8+threadIdx.x').replace('wx=(wave&3)*8,wy=(wave>>2)*16','wx=wave*8,wy=0').replace('blockIdx.x*32','blockIdx.x*16').replace('blockIdx.y*32','blockIdx.y*16').replace('k+=256','k+=64')
half=c.replace('compose_micro32','compose_half16').replace('list[8]','list[4]').replace('threadIdx.y*16+threadIdx.x','threadIdx.y*16+threadIdx.x').replace('wx=(wave&3)*8,wy=(wave>>2)*16','wx=(wave&1)*8,wy=(wave>>1)*8').replace('blockIdx.x*32','blockIdx.x*16').replace('blockIdx.y*32','blockIdx.y*16').replace('(lane>>2)*2','(lane>>2)').replace('15*stepy','7*stepy').replace('k+=256','k+=128').replace('[4]={1,1,1,1}','[2]={1,1}').replace('[4]={}','[2]={}').replace('bool ok[4]','bool ok[2]').replace('p<4','p<2')
wrapper='''
extern "C" __declspec(dllexport) int rdna_compose_micro16(void* proj,const uint64_t* sorted,long long pairs,long long* starts,int h,int w,float* out,int mode,void* stream){
 hipStream_t st=(hipStream_t)stream;int tx=(w+15)/16,ty=(h+15)/16,nt=tx*ty;hipLaunchKernelGGL(ranges,dim3((nt+128)/128),dim3(128),0,st,sorted,pairs,nt,starts);
 if(mode==0)hipLaunchKernelGGL((compose_micro16<64,true,true>),dim3(tx,ty),dim3(8,8),0,st,(Proj*)proj,sorted,starts,h,w,out);
 else if(mode==1)hipLaunchKernelGGL((compose_micro16<128,true,true>),dim3(tx,ty),dim3(8,8),0,st,(Proj*)proj,sorted,starts,h,w,out);
 else if(mode==2)hipLaunchKernelGGL((compose_micro16<256,true,true>),dim3(tx,ty),dim3(8,8),0,st,(Proj*)proj,sorted,starts,h,w,out);
 else if(mode==3)hipLaunchKernelGGL((compose_half16<64,true,true>),dim3(tx,ty),dim3(16,8),0,st,(Proj*)proj,sorted,starts,h,w,out);
 else if(mode==4)hipLaunchKernelGGL((compose_half16<128,true,true>),dim3(tx,ty),dim3(16,8),0,st,(Proj*)proj,sorted,starts,h,w,out);
 else hipLaunchKernelGGL((compose_half16<256,true,true>),dim3(tx,ty),dim3(16,8),0,st,(Proj*)proj,sorted,starts,h,w,out);
 return (int)hipGetLastError();
}
'''
# DC-only path bypasses normalizing the view or evaluating SH.
old='float sv[3]={a[0]-cam[0],a[1]-cam[1],a[2]-cam[2]};float invlen=rsqrtf(fmaxf(dot3(sv,sv),1e-12f));float sh[16]; int begin=offsets[i],count=offsets[i+1]-begin; real_sh(sv[0]*invlen,sv[1]*invlen,sv[2]*invlen,sh,count);'
new='float sh[16];int begin=offsets[i],count=offsets[i+1]-begin;if(count==1){sh[0]=.282094791773878f;}else{float sv[3]={a[0]-cam[0],a[1]-cam[1],a[2]-cam[2]};float invlen=rsqrtf(fmaxf(dot3(sv,sv),1e-12f));real_sh(sv[0]*invlen,sv[1]*invlen,sv[2]*invlen,sh,count);}'
assert old in s;s=s.replace(old,new)
Path('rdna_official_cps_opt.hip').write_text(s+micro+half+wrapper)
