"""Experimental fixed-convolution image descriptors for adaptive view selection.
No external model weights; never accesses held-out test observations during selection.
This is an extension to Flash4DGS, not the paper's Gaussian pruning.
"""
import argparse, pathlib, json,time
import numpy as np
import onnx,onnxruntime as ort
from onnx import helper as H, TensorProto as T, numpy_helper as NH
ROOT=pathlib.Path(__file__).resolve().parent
def model_file(n,batch=1):
    # Fixed color summaries and locally averaged signed gradients. All original kernels.
    w=np.zeros((16,3,4,4),np.float32)
    for c in range(3):
        w[c,c]=1/16
        w[3+c,c,:,:2]=-1/16;w[3+c,c,:,2:]=1/16
        w[6+c,c,:2,:]=-1/16;w[6+c,c,2:,:]=1/16
        w[9+c,c,:2,:2]=1/16;w[9+c,c,2:,2:]=1/16;w[9+c,c,:2,2:]=-1/16;w[9+c,c,2:,:2]=-1/16
    w[12]=1/48;w[13,0]=1/16;w[13,1]=-1/16;w[14,1]=1/16;w[14,2]=-1/16;w[15,2]=1/16;w[15,0]=-1/16
    # Explicit calibrated symmetric INT8 weights, unsigned inputs, signed output.
    # QDQ boundaries may execute on CPU; actual convolution must be assigned to VAI.
    iw=np.rint(w*384).astype(np.int8)
    init=[NH.from_array(iw,'qw'),NH.from_array(np.array(1/384,np.float32),'ws'),NH.from_array(np.array(0,np.int8),'wz'),
          NH.from_array(np.array(1/255,np.float32),'xs'),NH.from_array(np.array(0,np.uint8),'xz'),
          NH.from_array(np.array(1/127,np.float32),'ys'),NH.from_array(np.array(0,np.int8),'yz')]
    nodes=[H.make_node('QuantizeLinear',['image','xs','xz'],['qx']),
           H.make_node('DequantizeLinear',['qx','xs','xz'],['dx']),
           H.make_node('DequantizeLinear',['qw','ws','wz'],['dw']),
           H.make_node('Conv',['dx','dw'],['yy'],kernel_shape=[4,4],strides=[4,4]),
           H.make_node('Relu',['yy'],['pos']),
           H.make_node('QuantizeLinear',['pos','ys','yz'],['qy']),
           H.make_node('DequantizeLinear',['qy','ys','yz'],['features'])]
    graph=H.make_graph(nodes,'FrameDescriptorQDQ',[H.make_tensor_value_info('image',T.FLOAT,[batch,3,n,n])],[H.make_tensor_value_info('features',T.FLOAT,[batch,16,n//4,n//4])],init)
    model=H.make_model(graph,opset_imports=[H.make_opsetid('',17)],ir_version=9)
    onnx.checker.check_model(model);path=ROOT/f'frame_descriptor_int8_relu_{n}_b{batch}.onnx';onnx.save(model,str(path));return path
def run(ar):
    z=np.load(ROOT/ar.data);ims=z['images'];n=ims.shape[1]; assert n%4==0
    ids=np.flatnonzero(z['train']);x=np.ascontiguousarray(ims[ids].transpose(0,3,1,2),dtype=np.float32)
    path=model_file(n,ar.batch);cache=ROOT/'npu_cache';cache.mkdir(exist_ok=True)
    so=ort.SessionOptions();so.enable_profiling=True;so.profile_file_prefix=str(ROOT/'outputs'/'npu_prof');so.log_severity_level=1;so.add_session_config_entry('session.disable_cpu_ep_fallback','0')
    assert 'VitisAIExecutionProvider' in ort.get_available_providers()
    t=time.perf_counter();npus=ort.InferenceSession(str(path),so,providers=['VitisAIExecutionProvider'],provider_options=[{'target':'X2','cache_dir':str(cache),'enable_cache_file_io_in_mem':'0'}]);compile_s=time.perf_counter()-t
    assert npus.get_providers()[0]=='VitisAIExecutionProvider'
    cpu=ort.InferenceSession(str(path),providers=['CPUExecutionProvider'])
    def f(sess):
        padded=np.concatenate((x,np.repeat(x[-1:],(-len(x))%ar.batch,axis=0)))
        return np.concatenate([sess.run(None,{'image':padded[i:i+ar.batch]})[0] for i in range(0,len(padded),ar.batch)],axis=0)[:len(x)]
    f(npus);f(cpu)
    times={};results={}
    for name,sess in [('cpu',cpu),('npu',npus)]:
        d=[]
        for _ in range(ar.repeat):
            t=time.perf_counter();y=f(sess);d.append(time.perf_counter()-t)
        results[name]=y;times[name]=d
    p=pathlib.Path(npus.end_profiling());trace=json.loads(p.read_text())
    provider_counts={}
    for ev in trace:
        k=ev.get('args',{}).get('provider')
        if k:provider_counts[k]=provider_counts.get(k,0)+1
    if provider_counts.get('VitisAIExecutionProvider',0)==0:raise RuntimeError('No VitisAI operator in ORT profile; not proven NPU execution: '+str(provider_counts))
    err=float(np.max(np.abs(results['cpu']-results['npu']))); assert err<=1/127+1e-6, f'CPU-NPU quality gate failed: {err}'
    # Greedy temporal redundancy per camera; preserve endpoint and middle anchors,
    # gap <= .25 and never remove across a camera/time boundary.
    def choose(v):
        desc=v.reshape(len(ids),-1); kept=set(range(len(ids)))
        cam_groups={}
        for j,k in enumerate(ids):cam_groups.setdefault(tuple(z['camera'][k]),[]).append(j)
        pairs=[]
        for g in cam_groups.values():
            g.sort(key=lambda i:float(z['time'][ids[i]]))
            for pos,i in enumerate(g[1:-1],1):
                ti=float(z['time'][ids[i]])
                if abs(ti-.5)<1e-6:continue
                l,r=g[pos-1],g[pos+1]; score=float(np.mean((desc[i]-desc[l])**2+(desc[i]-desc[r])**2))
                pairs.append((score,i,g))
        for score,i,g in sorted(pairs,key=lambda p:p[0]):
            if len(kept)<=round(len(ids)*(1-ar.prune_frac)):break
            ix=g.index(i);left=[j for j in g[:ix] if j in kept];right=[j for j in g[ix+1:] if j in kept]
            if left and right and float(z['time'][ids[right[0]]]-z['time'][ids[left[-1]]])<=.251:kept.remove(i)
        return sorted(int(ids[i]) for i in kept)
    keep=choose(results['npu']);keep_cpu=choose(results['cpu'])
    report=dict(providers=npus.get_providers(),profile_node_counts=provider_counts,compile_s=compile_s,descriptor_shape=list(results['npu'].shape),max_abs_error=err,train_count=len(ids),kept_count=len(keep),kept=keep,pruned=sorted(set(map(int,ids))-set(keep)),cpu_kept=keep_cpu,selection_equal=keep==keep_cpu,
                elapsed_s={k:float(np.median(v)) for k,v in times.items()},all_timings=times,profile_file=str(p))
    path=ROOT/'outputs'/f'npu_selection_{ar.tag}.json';path.write_text(json.dumps(report,indent=2));print('NPU_RESULT',json.dumps(report),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--data',default='data/views.npz');a.add_argument('--tag',default='initial');a.add_argument('--prune-frac',type=float,default=.22);a.add_argument('--repeat',type=int,default=3);a.add_argument('--batch',type=int,default=1);run(a.parse_args())
