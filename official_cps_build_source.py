from pathlib import Path
p=Path('rdna_inference_alpha.hip');s=p.read_text()
s=s.replace('// Original HIP inference implementation. Paper equations only; no upstream kernels.','// SceneHarbour independent renderer: official CPS-format numeric weights, rectangular camera and 4DGS marginal/filter semantics. No upstream kernels.')
s=s.replace('#define ALPHACUT 0.00001f','#define ALPHACUT (1.0f/255.0f)\n#endif\n#ifndef MARGINAL_CUT\n#define MARGINAL_CUT 0.05f\n#endif\n#ifndef FILTER_VAR\n#define FILTER_VAR 0.3f\n#endif\n#ifndef T_EARLY\n#define T_EARLY 0.0001f')
s=s.replace('float t,float f,int N,int H,Proj* out','float t,float f,int N,int H,int W,Proj* out')
s=s.replace('float dt=t-a[3];float opacity=a[8]*expf(-.5f*dt*dt*a[7]*a[7]);if(opacity<=ALPHACUT)','float dt=t-a[3];float time_weight=expf(-.5f*dt*dt*a[7]*a[7]);float opacity=a[8]*time_weight;if(time_weight<MARGINAL_CUT||opacity<=ALPHACUT)')
s=s.replace('float X=dot3(v,R),Y=dot3(v,R+3),Z=fmaxf(.15f,dot3(v,R+6));','float X=dot3(v,R),Y=dot3(v,R+3),Z=dot3(v,R+6);if(Z<=.2f){Proj p={};p.z=1e10f;out[i]=p;depth[i]=p.z;return;}float fx=f*H/W,fy=f;float cx=fminf(1.3f/fx,fmaxf(-1.3f/fx,X/Z)),cy=fminf(1.3f/fy,fmaxf(-1.3f/fy,Y/Z));')
s=s.replace('j0[k]=f*(R[k]/Z-X*R[6+k]/(Z*Z));j1[k]=f*(R[3+k]/Z-Y*R[6+k]/(Z*Z));','j0[k]=fx*(R[k]-cx*R[6+k])/Z;j1[k]=fy*(R[3+k]-cy*R[6+k])/Z;')
s=s.replace('float blur=(1.4f/H)*(1.4f/H);float A=dot3(j0,c0)+blur,B=dot3(j0,c1),C=dot3(j1,c1)+blur,D=fmaxf(A*C-B*B,1e-10f);','float blurx=4*FILTER_VAR/(W*(float)W),blury=4*FILTER_VAR/(H*(float)H);float A=dot3(j0,c0)+blurx,B=dot3(j0,c1),C=dot3(j1,c1)+blury,D=fmaxf(A*C-B*B,1e-24f);')
s=s.replace('Proj p={f*X/Z,f*Y/Z,C/D,-B/D,A/D,Z,opacity,rgb[0],rgb[1],rgb[2],','Proj p={fx*X/Z,fy*Y/Z,C/D,-B/D,A/D,Z,opacity,fmaxf(0,rgb[0]),fmaxf(0,rgb[1]),fmaxf(0,rgb[2]),')
s=s.replace('int n,int h,void* proj,float* depth,void* stream){\n  hipLaunchKernelGGL(project,dim3((n+127)/128),dim3(128),0,(hipStream_t)stream,g,c,off,cam,r,t,f,n,h,(Proj*)proj,depth);','int n,int h,void* proj,float* depth,void* stream){\n  hipLaunchKernelGGL(project,dim3((n+127)/128),dim3(128),0,(hipStream_t)stream,g,c,off,cam,r,t,f,n,h,4*h/3,(Proj*)proj,depth);')
# Insert proper rectangular ABI while retaining old ABI for Python wrapper.
where='template<int TILE,bool CULL> __global__ void compose'
new='extern "C" __declspec(dllexport) int rdna_project_rect(const float* g,const float* c,const int* off,const float* cam,const float* r,float t,float f,int n,int h,int w,void* proj,float* depth,void* stream){\n  hipLaunchKernelGGL(project,dim3((n+127)/128),dim3(128),0,(hipStream_t)stream,g,c,off,cam,r,t,f,n,h,w,(Proj*)proj,depth);return (int)hipGetLastError();\n}\n'
s=s.replace(where,new+where)
s=s.replace('tr*.035f','0').replace('tr*.047f','0').replace('tr*.075f','0').replace('tr[i]*.035f','0').replace('tr[i]*.047f','0').replace('tr[i]*.075f','0').replace('tr[p]*.035f','0').replace('tr[p]*.047f','0').replace('tr[p]*.075f','0')
s=s.replace('.985f','.99f').replace('tr[p]<1e-6f','tr[p]<T_EARLY')
# Apply the per-pixel cutoff in every blend kernel.
s=s.replace(');float w=tr*a;',');if(a<ALPHACUT)continue;float w=tr*a;')
s=s.replace('))),w=tr[i]*a;',')));if(a<ALPHACUT)continue;float w=tr[i]*a;')
s=s.replace(')),w=tr[i]*a;','));if(a<ALPHACUT)continue;float w=tr[i]*a;')
s=s.replace(')),w=tr[p]*op;','));if(op<ALPHACUT)continue;float w=tr[p]*op;')
s=s.replace(')))),w=tr[p]*op;','))));if(op<ALPHACUT)continue;float w=tr[p]*op;')
Path('rdna_official_cps.hip').write_text(s)
