"""See-through, only the layer step: own start script around the reviewed modules. picture(s) -> folder with one picture per layer.
python -I -B run.py CODE ENV MODEL OUT picture [picture ...] [--size 1280] [--steps 30] [--seed 42] [--offload]"""
import os,sys,types,time
A=sys.argv[1:]
def opt(n,d,t=int):
    if n in A:
        i=A.index(n);v=t(A[i+1]);del A[i:i+2];return v
    return d
size,steps,seed=opt('--size',1280),opt('--steps',30),opt('--seed',42);off='--offload' in A
if off:A.remove('--offload')
code,env,model,out,*pics=[os.path.abspath(a) for a in A]
os.makedirs(out,exist_ok=True);tmp=os.path.join(out,'tmp');os.makedirs(tmp,exist_ok=True)
for k in list(os.environ):
    if any(w in k.upper() for w in('TOKEN','SECRET','API_KEY','PASSWORD','CREDENTIAL')):del os.environ[k]
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',DO_NOT_TRACK='1',DIFFUSERS_VERBOSITY='error',HF_HOME=os.path.join(tmp,'hf'),TORCH_HOME=os.path.join(tmp,'torch'),MPLCONFIGDIR=tmp,TORCHINDUCTOR_CACHE_DIR=os.path.join(tmp,'inductor'),TRITON_CACHE_DIR=os.path.join(tmp,'triton'),TEMP=tmp,TMP=tmp,TMPDIR=tmp)
sys.path[:0]=[env,os.path.join(code,'common')]
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import guard;log=guard.on([out]);sys.path.pop(0)
def no(*a,**k):raise RuntimeError('not available in this run')
for n,w in {'psd_tools':['PSDImage'],'pycocotools':['mask'],'pycocotools.mask':[],'annotators':[],'annotators.lama_inpainter':['apply_inpaint']}.items():
    m=types.ModuleType(n);sys.modules[n]=m
    for q in w:setattr(m,q,no)
sys.modules['pycocotools'].mask=sys.modules['pycocotools.mask']
import torch
_load=torch.load
torch.load=lambda *a,**k:_load(*a,**{**k,'weights_only':True})
torch.hub.load_state_dict_from_url=no;torch.hub.load=no
t=time.time()
from utils.inference_utils import apply_layerdiff
print('modules',round(time.time()-t,1),'s; free GPU memory',[round(q/1e9,1) for q in torch.cuda.mem_get_info()],flush=True)
for p in pics:
    t=time.time();torch.cuda.reset_peak_memory_stats()
    apply_layerdiff(p,model,save_dir=out,seed=seed,resolution=size,num_inference_steps=steps,disable_progressbar=True,group_offload=off)
    print(os.path.basename(p),round(time.time()-t,1),'s; most GPU memory',round(torch.cuda.max_memory_allocated()/1e9,1),'GB',flush=True)
print('guard:',log or 'nothing stopped')
