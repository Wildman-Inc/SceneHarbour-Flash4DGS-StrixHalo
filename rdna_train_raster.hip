// Independent full-view differentiable HIP rasterizer, using existing binner/sort.
// Training gradients hold discrete support, order and cutoff decisions fixed.
#include "rdna_official_cps_indexed.hip"
__device__ inline bool eval_train(const Proj &g,float px,float py,float &dx,float &dy,float &q,float &ep,float &raw,float &a){
 dx=px-g.x;dy=py-g.y;if(fabsf(dx)>g.rx||fabsf(dy)>g.ry)return false;
 q=g.ia*dx*dx+2*g.ib*dx*dy+g.ic*dy*dy;if(q>40)return false;ep=expf(-.5f*fmaxf(0,q));raw=g.alpha*ep;a=fminf(.99f,fmaxf(0,raw));return a>=ALPHACUT;
}
__global__ void train_forward(const Proj* P,const uint64_t* keys,const long long* start,int H,int W,float* out,float* trans,int* last_used){
 __shared__ Proj sh[256];int loc=threadIdx.y*16+threadIdx.x,x=blockIdx.x*16+threadIdx.x,y=blockIdx.y*16+threadIdx.y;
 int tile=blockIdx.y*gridDim.x+blockIdx.x;long long first=start[tile],last=start[tile+1];bool valid=x<W&&y<H,done=!valid;
 float px=((x+.5f)/W)*2-1,py=1-((y+.5f)/H)*2,tr=1,r=0,gc=0,b=0;int lastidx=-1;
 for(long long base=first;base<last;base+=256){long long k=base+loc;if(k<last)sh[loc]=P[keys[k]&0xfffff];__syncthreads();
  if(!done)for(int j=0;j<256&&base+j<last;j++){Proj v=sh[j];float dx,dy,q,e,raw,a;if(!eval_train(v,px,py,dx,dy,q,e,raw,a))continue;
   float nt=tr*(1-a);if(nt<T_EARLY){done=true;break;}float w=tr*a;r+=w*v.r;gc+=w*v.g;b+=w*v.b;tr=nt;lastidx=(int)(base+j-first);
  }__syncthreads();
 }
 if(valid){int at=y*W+x;out[3*at]=r;out[3*at+1]=gc;out[3*at+2]=b;trans[at]=tr;last_used[at]=lastidx;}
}
__device__ inline float wave_sum(float v){for(int i=warpSize/2;i>0;i>>=1)v+=__shfl_down(v,i,warpSize);return v;}
__global__ void train_backward(const Proj* P,const uint64_t* keys,const long long* start,int H,int W,const float* trans,const int* last_used,const float* imggrad,float* grad){
 __shared__ Proj sh[256];__shared__ int gs[256];int loc=threadIdx.y*16+threadIdx.x,x=blockIdx.x*16+threadIdx.x,y=blockIdx.y*16+threadIdx.y,tile=blockIdx.y*gridDim.x+blockIdx.x;long long first=start[tile],last=start[tile+1];bool ok=x<W&&y<H;int at=ok?y*W+x:0;
 float px=((x+.5f)/W)*2-1,py=1-((y+.5f)/H)*2,tr=ok?trans[at]:1,dr=ok?imggrad[3*at]:0,dg=ok?imggrad[3*at+1]:0,db=ok?imggrad[3*at+2]:0,sr=0,sg=0,sb=0;int lastidx=ok?last_used[at]:-1;
 for(long long end=last;end>first;end-=256){long long base=end-256;if(base<first)base=first;int n=(int)(end-base);if(loc<n){gs[loc]=(int)(keys[base+loc]&0xfffff);sh[loc]=P[gs[loc]];}__syncthreads();
  for(int j=n-1;j>=0;j--){Proj v=sh[j];float dx=0,dy=0,q=0,e=0,raw=0,a=0;bool active=ok&&(base+j-first)<=lastidx&&eval_train(v,px,py,dx,dy,q,e,raw,a);
   if(!__any(active))continue;
   float xx=0,yy=0,ia=0,ib=0,ic=0,alpha=0,r=0,gc=0,b=0;
   if(active){float before=tr/(1-a);float da=before*(dr*(v.r-sr)+dg*(v.g-sg)+db*(v.b-sb));float w=before*a;r=w*dr;gc=w*dg;b=w*db;
    if(raw<.99f){alpha=da*e;if(q>0){float dq=-.5f*raw*da;xx=-2*dq*(v.ia*dx+v.ib*dy);yy=-2*dq*(v.ib*dx+v.ic*dy);ia=dq*dx*dx;ib=dq*2*dx*dy;ic=dq*dy*dy;}}
    sr=a*v.r+(1-a)*sr;sg=a*v.g+(1-a)*sg;sb=a*v.b+(1-a)*sb;tr=before;
   }
   xx=wave_sum(xx);yy=wave_sum(yy);ia=wave_sum(ia);ib=wave_sum(ib);ic=wave_sum(ic);alpha=wave_sum(alpha);r=wave_sum(r);gc=wave_sum(gc);b=wave_sum(b);
   if(loc%warpSize==0){float* z=grad+gs[j]*12;atomicOr(reinterpret_cast<unsigned int*>(z+5),0x3f800000u);atomicAdd(z+0,xx);atomicAdd(z+1,yy);atomicAdd(z+2,ia);atomicAdd(z+3,ib);atomicAdd(z+4,ic);atomicAdd(z+6,alpha);atomicAdd(z+7,r);atomicAdd(z+8,gc);atomicAdd(z+9,b);}
  }__syncthreads();
 }
}
extern "C" __declspec(dllexport) int rdna_train_forward(void* proj,const uint64_t* keys,long long pairs,long long* starts,int h,int w,float* out,float* trans,int* last,void* stream){hipStream_t s=(hipStream_t)stream;int tx=(w+15)/16,ty=(h+15)/16,nt=tx*ty;hipLaunchKernelGGL(ranges,dim3((nt+128)/128),dim3(128),0,s,keys,pairs,nt,starts);hipLaunchKernelGGL(train_forward,dim3(tx,ty),dim3(16,16),0,s,(Proj*)proj,keys,starts,h,w,out,trans,last);return (int)hipGetLastError();}
extern "C" __declspec(dllexport) int rdna_train_backward(void* proj,const uint64_t* keys,const long long* starts,int h,int w,const float* trans,const int* last,const float* imggrad,float* grad,void* stream){int tx=(w+15)/16,ty=(h+15)/16;hipLaunchKernelGGL(train_backward,dim3(tx,ty),dim3(16,16),0,(hipStream_t)stream,(Proj*)proj,keys,starts,h,w,trans,last,imggrad,grad);return (int)hipGetLastError();}
