"""Post-error branch state and history-conditioned advantage regression checks."""
import copy,json,random,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from rl.stepwise import credit,branch_group
from rl.training import rollout_group
from rl.batching import objective_items
class ConditionalTests(unittest.TestCase):
 def turn(self,prompt,reward,remaining=4):return {'prompt_ids':prompt,'completion_ids':[9],'environment_reward':reward,'remaining_steps':remaining}
 def test_same_history_compares_future_returns(self):
  g=[{'turns':[self.turn([1,2],1)]},{'turns':[self.turn([1,2],-.1)]}]
  a,_,_=credit(g,None,{'kl_beta':0,'credit_assignment':'recovery_local'})
  self.assertAlmostEqual(a[0][0],1.1);self.assertAlmostEqual(a[1][0],-1.1)
  self.assertTrue(all(e['turns'][0]['conditional_group_size']==2 for e in g))
 def test_equal_inventory_different_history_or_budget_do_not_mix(self):
  g=[{'turns':[self.turn([1,2],1)]},{'turns':[self.turn([1,3],-.1)]},{'turns':[self.turn([1,2],-.2,3)]}]
  credit(g,None,{'kl_beta':0,'credit_assignment':'recovery_local'})
  self.assertTrue(all(e['turns'][0]['conditional_group_size']==1 for e in g))
 def test_singletons_kept_in_main_but_excluded_from_local_auxiliary(self):
  ts=[self.turn([1],1),self.turn([2],-.1)];ts[0]['conditional_group_size']=2;ts[1]['conditional_group_size']=1
  items=objective_items([{'turns':ts}],[[.2,-.3]],[{'turns':ts}],[[.4,999]],.5,shared_local=True)
  self.assertEqual(items,[(ts[0],.2),(ts[1],-.3),(ts[0],.2)])
 def test_post_error_anchor_keeps_feedback_and_excludes_terminal_states(self):
  tasks=json.loads((ROOT/'data/datasets/multistep_v1/tasks.json').read_text());cat=json.loads((ROOT/'data/datasets/multistep_v1/recipe_catalog.json').read_text());scene=next(s for s in tasks if s['split']=='train')
  class Policy:
   def sample_batch(self,inputs):return [{'raw':'invalid','truncated':False,'prompt_ids':[1],'completion_ids':[2]} for _ in inputs]
  cfg={'group_size':4,'max_steps':3,'rewards':{},'batch_rollouts':True,'credit_assignment':'recovery_local','branch_max_prefix':2}
  main=rollout_group(Policy(),scene,cat,cfg,scene['instruction']);anchors=[t['_branch_env'] for e in main for t in e['turns'] if '_branch_env' in t]
  self.assertEqual(len(anchors),8);self.assertTrue(all(e.history[-1]['status']=='error' and not e.done for e in anchors))
  group,anchor=branch_group(Policy(),main,cfg,random.Random(42))
  self.assertEqual(anchor['last_history_status'],'error');self.assertTrue(all(e['steps']+anchor['prefix_steps']==3 for e in group))
  self.assertTrue(all(e['history'][:anchor['prefix_steps']]==group[0]['history'][:anchor['prefix_steps']] for e in group))
 def test_shared_later_steps_receive_local_credit(self):
  g=[{'turns':[self.turn([1],-.01,5),self.turn([2],1,4)]},{'turns':[self.turn([1],-.01,5),self.turn([2],-.1,4)]}]
  a,_,_=credit(g,None,{'kl_beta':0,'credit_assignment':'recovery_local'})
  self.assertEqual(g[0]['turns'][1]['conditional_group_size'],2)
  items=objective_items([],[],g,a,.5,shared_local=True)
  self.assertEqual(len(items),4);self.assertAlmostEqual(items[1][1],.55)
if __name__=='__main__':unittest.main()
