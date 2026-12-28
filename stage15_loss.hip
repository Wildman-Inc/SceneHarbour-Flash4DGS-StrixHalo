// Stage 14, independently derived Gaussian-window SSIM + L1 fusion.
// Inspired by Flash4DGS Apache-2.0 batch_step use of fused-ssim, not copied source.
// 11x11 sigma 1.5 Gaussian, zero padding and standard constants.
#include <hip/hip_runtime.h>
#include <cmath>
#define T 16
#define K 26
__constant__ float gauss[11]={0.0010283801f,0.0075987581f,0.0360007721f,0.1093606895f,0.2130055377f,0.2660117249f,0.2130055377f,0.1093606895f,0.0360007721f,0.0075987581f,0.0010283801f};
__global__ void moments(const float* a,const float* b,float* coeff,float* loss,int H,int W){
  __shared__ float aa[K*K],bb[K*K];
  int tx=threadIdx.x,ty=threadIdx.y,l=ty*T+tx, ch=blockIdx.z;
  int bx=blockIdx.x*T,by=blockIdx.y*T;
  for(int p=l;p<K*K;p+=T*T){int x=bx+p%K-5,y=by+p/K-5;
    float av=0,bv=0; if(x>=0&&y>=0&&x<W&&y<H){int i=(y*W+x)*3+ch;av=a[i];bv=b[i];}
    aa[p]=av;bb[p]=bv;
  }
  __syncthreads();
  int x=bx+tx,y=by+ty;if(x>=W||y>=H)return;
  float sx=0,sy=0;
  #pragma unroll
  for(int j=0;j<11;j++){
    #pragma unroll
    for(int i=0;i<11;i++){int q=(ty+j)*K+tx+i;float xx=aa[q],yy=bb[q];float wt=gauss[i]*gauss[j];sx+=wt*xx;sy+=wt*yy;}
  }
  const float n=1.f;
  float mx=sx*n,my=sy*n;
  // Centered second moments avoid subtracting nearly equal floats on flat patches.
  float vx=0,vy=0,cv=0;
  #pragma unroll
  for(int j=0;j<11;j++){
    #pragma unroll
    for(int i=0;i<11;i++){int q=(ty+j)*K+tx+i;float xx=aa[q]-mx,yy=bb[q]-my,wt=gauss[i]*gauss[j];vx+=wt*xx*xx;vy+=wt*yy*yy;cv+=wt*xx*yy;}
  }
  float A=2*mx*my+.0001f,B=2*cv+.0009f,C=mx*mx+my*my+.0001f,D=vx+vy+.0009f;
  float v=A*B/(C*D);
  // Partial derivatives wrt three independent moment statistics, scaled by the window normalization.
  int at=(y*W+x)*3+ch;coeff[3*at]=(2*my*(B-A)/(C*D)-v*(2*mx/C-2*mx/D))*n;
  coeff[3*at+1]=(-v/D)*n; coeff[3*at+2]=(2*A/(C*D))*n;
  loss[at]=.8f*fabsf(a[at]-b[at])+.2f*(1-v);
}
__global__ void gradients(const float* a,const float* b,const float* coeff,float* grad,int H,int W){
 __shared__ float cc[K*K*3];int tx=threadIdx.x,ty=threadIdx.y,l=ty*T+tx,ch=blockIdx.z,bx=blockIdx.x*T,by=blockIdx.y*T;
 for(int q=l;q<K*K;q+=T*T){int x=bx+q%K-5,y=by+q/K-5;float u=0,v=0,w=0;
  if(x>=0&&y>=0&&x<W&&y<H){int at=3*((y*W+x)*3+ch);u=coeff[at];v=coeff[at+1];w=coeff[at+2];}
  cc[q*3]=u;cc[q*3+1]=v;cc[q*3+2]=w;
 }
 __syncthreads();int x=bx+tx,y=by+ty;if(x>=W||y>=H)return;
 float su=0,sv=0,sw=0;
 #pragma unroll
 for(int j=0;j<11;j++){
 #pragma unroll
  for(int i=0;i<11;i++){int q=((ty+j)*K+tx+i)*3;float wt=gauss[i]*gauss[j];su+=wt*cc[q];sv+=wt*cc[q+1];sw+=wt*cc[q+2];}
 }
 int at=(y*W+x)*3+ch;float xx=a[at],yy=b[at],sgn=(xx>yy)-(xx<yy);
 grad[at]=(.8f*sgn-.2f*(su+2*xx*sv+yy*sw))/(H*W*3);
}
extern "C" __declspec(dllexport) int stage15_gaussian_loss(const float* a,const float* b,float* coeff,float* loss,float* grad,int H,int W,hipStream_t stream){
 dim3 tile(T,T),grid((W+T-1)/T,(H+T-1)/T,3);
 moments<<<grid,tile,0,stream>>>(a,b,coeff,loss,H,W);
 auto e=hipGetLastError();if(e)return e;
 gradients<<<grid,tile,0,stream>>>(a,b,coeff,grad,H,W);
 return hipGetLastError();
}

