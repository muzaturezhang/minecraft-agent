"""Recovery resets preserve original goals, actual histories and the total budget."""
import copy,json,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from rl.environment import ToolEnvironment,compact
from rl.recovery import build_pool,fingerprint,restore,validated_record
from rl.training import rollout_group

class RecoveryTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.tasks=json.loads((ROOT/'data/datasets/multistep_v1/tasks.json').read_text());cls.catalog=json.loads((ROOT/'data/datasets/multistep_v1/recipe_catalog.json').read_text())
 def scene(self):
  return copy.deepcopy(next(s for s in self.tasks if s['split']=='train' and s['goal']['kind']=='obtain' and s['metadata']['difficulty']=='L1'))
 def fixture(self):
  s=self.scene();route=[{'raw':compact({'name':x['tool'],'arguments':x['args']})} for x in s['steps']]
  for future in reversed(route):
   try:return s,route,validated_record(s,self.catalog,[future],route,12,'test')
   except ValueError:pass
  self.fail('No recoverable missing prerequisite')
 def test_original_goal_initial_and_failure_history_preserved(self):
  s,route,r=self.fixture();e=ToolEnvironment(self.catalog);o=restore(e,s,s['instruction'],r)
  self.assertEqual(e.initial,s['initial_state']);self.assertEqual(e.goal,s['goal']);self.assertEqual(o['history'][-1]['status'],'error');self.assertEqual(e.total_reward,0)
  for c in route:e.step(c['raw'])
  self.assertTrue(e.success);self.assertEqual(len(e.history),1+len(route))
 def test_prefix_is_charged_to_total_budget(self):
  s,route,r=self.fixture();e=ToolEnvironment(self.catalog,max_steps=2);restore(e,s,s['instruction'],r)
  e.step('invalid');self.assertTrue(e.done);self.assertEqual(len(e.history),2)
 def test_tampered_and_nontrain_prefixes_rejected(self):
  s,route,r=self.fixture();bad=copy.deepcopy(r);bad['state_sha256']='bad'
  with self.assertRaises(ValueError):restore(ToolEnvironment(self.catalog),s,s['instruction'],bad)
  s['split']='valid'
  with self.assertRaises(ValueError):restore(ToolEnvironment(self.catalog),s,s['instruction'],r)
 def test_group_same_prefix_and_loss_only_generated_continuation(self):
  s,route,r=self.fixture()
  class Policy:
   def sample_batch(self,turns):
    n=len(json.loads(turns[0][-1]['content'])['history'])-1
    self_test.assertTrue(all(json.loads(t[-1]['content'])['history']==json.loads(turns[0][-1]['content'])['history'] for t in turns))
    return [{'raw':route[n]['raw'],'truncated':False} for t in turns]
  self_test=self;cfg={'group_size':4,'max_steps':12,'rewards':{},'batch_rollouts':True}
  group=rollout_group(Policy(),s,self.catalog,cfg,s['instruction'],r)
  self.assertTrue(all(e['success'] for e in group));self.assertTrue(all(len(e['turns'])==len(route) for e in group));self.assertTrue(all(len(e['history'])==len(route)+1 for e in group))
 def test_builder_only_train_and_witnesses_complete_original_goals(self):
  s,route,r=self.fixture();pool,_=build_pool([s],self.catalog,[])
  self.assertIn(s['task_id'],pool)
  self.assertNotIn('witness',pool[s['task_id']][0]);self.assertNotIn('goal',pool[s['task_id']][0])
  with self.assertRaises(ValueError):build_pool([s],self.catalog,[{'task_id':'valid_hidden','episodes':[]}])
 def test_completed_prefix_rejected(self):
  s,route,r=self.fixture()
  with self.assertRaises(ValueError):validated_record(s,self.catalog,route,[],12,'test')
if __name__=='__main__':unittest.main()
