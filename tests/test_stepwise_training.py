"""Causal credits and identical-history branch rollout regression checks."""
import copy,json,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from rl.stepwise import credit,branch_group
from rl.environment import ToolEnvironment,messages

class StepwiseTests(unittest.TestCase):
 def test_past_penalty_does_not_penalize_later_action(self):
  group=[{'turns':[{'environment_reward':-.2},{'environment_reward':1.0}]},
         {'turns':[{'environment_reward':-.1},{'environment_reward':0.0}]}]
  coefficients,scores,kl=credit(group,None,{'kl_beta':0},True)
  self.assertAlmostEqual(coefficients[0][0],.9)
  self.assertAlmostEqual(coefficients[0][1],1.1)
  self.assertEqual(scores,[.8,-.1]);self.assertEqual(kl,[0,0])
 def test_episode_mode_preserves_original_rloo(self):
  group=[{'turns':[{'environment_reward':-.2},{'environment_reward':1.0}]},
         {'turns':[{'environment_reward':-.1},{'environment_reward':0.0}]}]
  c,_,_=credit(group,None,{'kl_beta':0},False)
  self.assertAlmostEqual(c[0][0],.9);self.assertEqual(c[0][0],c[0][1])
 def test_kl_attached_to_its_actual_turn(self):
  class Scalar:
   def __init__(self,x):self.x=x
   def item(self):return self.x
  class Policy:
   def log_prob_sum(self,t,reference=False):return Scalar(t['ref'] if reference else t['old'])
  group=[{'turns':[{'environment_reward':0.,'old':-2.,'ref':-4.},
                   {'environment_reward':1.,'old':-3.,'ref':-3.}]},
         {'turns':[{'environment_reward':0.,'old':-2.,'ref':-2.}]}]
  credit(group,Policy(),{'kl_beta':.1},True)
  self.assertAlmostEqual(group[0]['turns'][0]['return_to_go'],.8)
  self.assertAlmostEqual(group[0]['turns'][1]['return_to_go'],1.)
 def fixture(self):
  scenes=json.loads((ROOT/'data/datasets/multistep_v1/tasks.json').read_text());catalog=json.loads((ROOT/'data/datasets/multistep_v1/recipe_catalog.json').read_text())
  scene=next(s for s in scenes if s['split']=='train' and s['metadata']['difficulty']=='L2')
  env=ToolEnvironment(catalog,max_steps=5);env.reset(scene);env.step('invalid');env.step('invalid')
  return env
 def test_branch_clones_history_original_goal_failed_calls_and_budget(self):
  env=self.fixture();original=copy.deepcopy(env.__dict__);first=[]
  class Policy:
   def sample_batch(self,inputs):
    if not first:first.extend(inputs)
    return [{'raw':'invalid','truncated':False} for _ in inputs]
  import random
  group,anchor=branch_group(Policy(),[{'turns':[{'_branch_env':env}]}],{'group_size':4,'max_steps':5},random.Random(42))
  self.assertEqual(env.__dict__,original)
  self.assertTrue(all(p==messages(env.observe()) for p in first))
  self.assertEqual(anchor['remaining_steps'],3)
  self.assertTrue(all(e['steps']==3 and len(e['history'])==5 for e in group))
  self.assertTrue(all(abs(e['turns'][0]['environment_reward']+.11)<1e-8 for e in group))
  self.assertTrue(all('goal' not in json.loads(p[-1]['content']) for p in first))
 def test_no_error_anchor_uses_no_extra_calls(self):
  import random
  group,anchor=branch_group(None,[{'turns':[]}],{'group_size':4,'max_steps':5},random.Random(42))
  self.assertEqual(group,[]);self.assertIsNone(anchor)
 def test_nonfinite_credit_rejected(self):
  with self.assertRaises(FloatingPointError):credit([{'turns':[{'environment_reward':float('nan')}]},{'turns':[{'environment_reward':0.}]}],None,{'kl_beta':0},True)

if __name__=='__main__':unittest.main()
