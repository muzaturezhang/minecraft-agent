"""Batch packing and RL objective invariants without local model execution."""
import sys,unittest,copy,os
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from rl.batching import score_batch_inputs,length_batches,objective_items
from rl.stepwise import credit
class BatchTests(unittest.TestCase):
 def test_masks_select_exact_completion_including_eos(self):
  turns=[{'prompt_ids':[11,12,13,14],'completion_ids':[21,99]}, {'prompt_ids':[15],'completion_ids':[22,23,99]}]
  p=score_batch_inputs(turns,0)
  for i,t in enumerate(turns):
   self.assertEqual([x for x,m in zip(p['input_ids'][i],p['attention_mask'][i]) if m],t['prompt_ids']+t['completion_ids'])
   self.assertEqual([x for x,m in zip(p['targets'][i],p['completion_mask'][i]) if m],t['completion_ids'])
   self.assertEqual([q for q,m in zip(p['prediction_positions'][i],p['completion_mask'][i]) if m],list(range(len(t['prompt_ids'])-1,len(t['prompt_ids'])+len(t['completion_ids'])-1)))
 def test_heterogeneous_length_batches_preserve_every_index_once(self):
  ts=[{'prompt_ids':[1]*n,'completion_ids':[2]} for n in [8,1,5,2,9]]
  batches=length_batches(ts,2)
  self.assertEqual(sorted(i for b in batches for i,_ in b),list(range(5)))
  self.assertTrue(all(len(b)<=2 for b in batches));self.assertEqual([i for b in batches for i,_ in b],[1,3,2,0,4])
 def test_only_branch_first_action_enters_objective_with_same_weight(self):
  a,b,c,d=[{'token':i} for i in range(4)]
  got=objective_items([{'turns':[a,b]}],[[2,-3]],[{'turns':[c,d]}],[[4,999]],.5)
  self.assertEqual(got,[(a,2),(b,-3),(c,2)])
 def test_empty_completion_and_invalid_batch_size_rejected(self):
  with self.assertRaises(ValueError):score_batch_inputs([{'prompt_ids':[1],'completion_ids':[]}],0)
  with self.assertRaises(ValueError):length_batches([],0)
 def test_serial_batched_credits_match_after_length_sorting(self):
  class V:
   def __init__(self,v):self.v=v
   def item(self):return self.v
   def tolist(self):return self.v
  class P:
   def log_prob_sum(self,t,reference=False):return V(t['ref'] if reference else t['old'])
   def log_prob_sums(self,ts,reference=False,grad=False):return V([t['ref'] if reference else t['old'] for t in ts])
  def t(n,r,o):return {'prompt_ids':[1]*n,'completion_ids':[2,3],'environment_reward':r,'old':o,'ref':o-.2}
  g=[{'turns':[t(4,-.1,-3),t(1,1,-2)]},{'turns':[t(8,-.1,-4),t(2,-.1,-2)]}]
  with patch.dict(os.environ,{'MC_SCORE_BATCH_SIZE':'1'}):a=credit(copy.deepcopy(g),P(),{'kl_beta':.01})
  with patch.dict(os.environ,{'MC_SCORE_BATCH_SIZE':'3'}):b=credit(copy.deepcopy(g),P(),{'kl_beta':.01})
  self.assertEqual(a,b)
if __name__=='__main__':unittest.main()
