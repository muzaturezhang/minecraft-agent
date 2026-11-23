#!/usr/bin/env python3
"""Remote fixed-rollout scoring/gradient equivalence and microbatch timing check."""
import argparse,hashlib,json,os,socket,sys,time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
p=argparse.ArgumentParser();p.add_argument('--module-root',default='.');p.add_argument('--config',default='configs/rl_stepwise.json');p.add_argument('--adapter',required=True);p.add_argument('--sizes',default='2,4');p.add_argument('--dtype',default='auto');p.add_argument('--wait-for-pause',action='store_true');args=p.parse_args()
root=Path.cwd();assert socket.gethostname()==os.environ['MC_REMOTE_HOSTNAME']
sys.path.insert(0,str(Path(args.module_root).resolve()/'src'));sys.path.append(str(root/'src'))
import torch
from rl.policy import Policy
from rl.training import rollout_group
from rl.batching import length_batches
cfg=json.loads((root/args.config).read_text());cfg['dtype']=args.dtype
if args.wait_for_pause:
 while not (root/'tmp/batch_stage/pause_receipt.json').exists():time.sleep(1)
torch.manual_seed(42);torch.cuda.manual_seed_all(42)
policy=Policy(cfg,adapter=args.adapter);tasks=json.loads((root/cfg['tasks_path']).read_text());catalog=json.loads((root/cfg['recipes_path']).read_text())
s=next(t for t in tasks if t['split']=='train' and t['metadata']['difficulty']=='L2')
g=rollout_group(policy,s,catalog,cfg,s['instruction']);from rl.stepwise import credit
coefficients,_,_=credit(g,policy,cfg,True);flat_weights=[v/(cfg['group_size']*cfg['loss_normalizer']) for row in coefficients for v in row]
flat=[t for e in g for t in e['turns']];turns=[flat[i] for i in range(0,len(flat),max(1,len(flat)//12))][:12]
params=[x for x in policy.model.parameters() if x.requires_grad]
weights=[flat_weights[i] for i in range(0,len(flat),max(1,len(flat)//12))][:12]
def sync():torch.cuda.synchronize()
def scores(size,reference=False):
 result=[None]*len(turns)
 for chunk in length_batches(turns,size):
  ts=[t for _,t in chunk];values=[policy.log_prob_sum(ts[0],reference=reference).item()] if size==1 else policy.log_prob_sums(ts,reference=reference).tolist()
  for (i,_),value in zip(chunk,values):result[i]=value
 return torch.tensor(result)
def gradient(size):
 policy.model.zero_grad(set_to_none=True);loss_sum=0.
 for chunk in length_batches(list(zip(turns,weights)),size,lambda x:x[0]):
  ts=[pair[0] for _,pair in chunk];ws=[pair[1] for _,pair in chunk]
  if size==1:loss=policy.log_prob_sum(ts[0],grad=True)*ws[0]
  else:
   logp=policy.log_prob_sums(ts,grad=True);loss=(logp*torch.tensor(ws,device='cuda')).sum()
  loss.backward();loss_sum+=loss.item()
 return loss_sum,torch.cat([x.grad.detach().float().flatten().cpu() for x in params])
# Warm up kernels and checkpointed backward before comparing timings.
scores(1);gradient(1);sync()
t=time.perf_counter();a=scores(1);ar=scores(1,True);la,ga=gradient(1);sync();serial=time.perf_counter()-t
results=[]
for size in [int(x) for x in args.sizes.split(',')]:
 try:
  torch.cuda.reset_peak_memory_stats();sync();t=time.perf_counter();b=scores(size);br=scores(size,True);lb,gb=gradient(size);sync();elapsed=time.perf_counter()-t
  item={'batch_size':size,'seconds':elapsed,'serial_seconds':serial,'speedup':serial/elapsed,'max_logp_error':float((a-b).abs().max()),'max_reference_error':float((ar-br).abs().max()),'gradient_cosine':float(torch.nn.functional.cosine_similarity(ga,gb,dim=0)),'gradient_relative_error':float((ga-gb).norm()/ga.norm()),'loss_error':abs(la-lb),'peak_cuda_bytes':torch.cuda.max_memory_allocated()}
  item['accepted']=item['gradient_cosine']>=.995 and item['gradient_relative_error']<=.1 and max(item['max_logp_error'],item['max_reference_error'])<=.5 and item['speedup']>1.05
  results.append(item);print(json.dumps(item),flush=True)
 except torch.OutOfMemoryError:
  policy.model.zero_grad(set_to_none=True);torch.cuda.empty_cache();results.append({'batch_size':size,'accepted':False,'error':'CUDA OOM'})
run=root/'outputs/rl_batching'/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d_%H%M%S');run.mkdir(parents=True)
record={'dtype':str(policy.dtype),'hostname':socket.gethostname(),'adapter':args.adapter,'seed':42,'gpu':torch.cuda.get_device_name(),'turns':len(turns),'prompt_lengths':[len(t['prompt_ids']) for t in turns],'completion_lengths':[len(t['completion_ids']) for t in turns],'results':results,'source_hashes':{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (Path(args.module_root)/'src/rl').glob('*.py')}}
(run/'benchmark.json').write_text(json.dumps(record,indent=2));print('BENCHMARK_DIR='+str(run),flush=True)
assert any(r['accepted'] for r in results),'No faster numerically compatible batch configuration'
