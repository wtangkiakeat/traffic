"""Training-only demonstrations, DQN refinement, and validation measurements."""

import argparse
import csv
import hashlib
import json
import importlib.metadata
import os
from pathlib import Path
import sys

os.environ['LIBSUMO_AS_TRACI'] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
os.chdir(ROOT)
import numpy as np
import torch
from stable_baselines3 import DQN
from performance_env import PerformanceSignalEnv, DurationReplayBuffer
import performance_features as pf
from train_dqn import EpisodeLogger

SCENARIOS = ['balanced', 'heavy', 'side_road', 'uneven']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def teacher_gap(obs, alpha, margin, beta):
    current = ('N2C','S2C') if obs.phase_group == 'ns' else ('E2C','W2C')
    opposite = ('E2C','W2C') if obs.phase_group == 'ns' else ('N2C','S2C')
    def score(group):
        return (sum(obs.queues[a] + alpha*max(0,obs.presence[a]-obs.queues[a]) for a in group)
                + beta*max(obs.waits[a] for a in group)/10)
    return score(opposite)-score(current)-margin


def environment(args, seeds):
    return PerformanceSignalEnv(SCENARIOS, seeds, gamma_per_second=args.gamma,
                                reward_kind=args.reward, fairness_weight=0.0)


def collect(args):
    inputs=[*Path('src').rglob('*.py'),Path('scripts/improve_dqn.py'),Path('scripts/make_routes.py'),
            Path('scenarios/net/intersection.net.xml'),Path('scenarios/net/intersection.add.xml')]
    inputs += [Path('scenarios/routes/%s.seed%03d.rou.xml'%(s,n)) for s in SCENARIOS for n in range(1,args.routes+1)]
    source_hashes={str(p):sha(p) for p in inputs}
    env = environment(args, list(range(1, args.routes+1)))
    data = {k:[] for k in ['obs','next_obs','actions','rewards','dones','intervals','gaps','returns']}
    try:
        for episode in range(args.routes*4):
            obs, _ = env.reset(seed=0 if episode==0 else None)
            begin=len(data['actions'])
            done=False
            while not done:
                gap=teacher_gap(env._last_obs,args.alpha,args.margin,args.beta)
                action=int(gap>0)
                nxt,reward,terminated,truncated,info=env.step(action)
                done=terminated or truncated
                for k,v in dict(obs=obs,next_obs=nxt,actions=action,rewards=reward,
                                dones=done,intervals=info['interval'],gaps=gap,returns=0.).items():
                    data[k].append(v)
                obs=nxt
            value=0.
            for i in range(len(data['actions'])-1,begin-1,-1):
                value=data['rewards'][i]+args.gamma**data['intervals'][i]*value
                data['returns'][i]=value
            print('collected episode',episode+1,'transitions',len(data['actions']),flush=True)
    finally:
        env.close()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out,**{k:np.asarray(v) for k,v in data.items()})
    meta=dict(reward=args.reward,gamma=args.gamma,alpha=args.alpha,margin=args.margin,
              beta=args.beta,training_route_seeds=list(range(1,args.routes+1)),
              transitions=len(data['actions']),dataset_sha256=sha(args.out),feature_schema=pf.METADATA_SCHEMA,
              input_sha256=source_hashes)
    if any(sha(p)!=h for p,h in source_hashes.items()):
        raise ValueError('collection inputs changed during collection')
    args.out.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')


def train(args):
    dataset={key:value for key,value in np.load(args.dataset).items()}
    meta=json.loads(args.dataset.with_suffix('.json').read_text())
    if meta.get('feature_schema')!=pf.METADATA_SCHEMA:
        raise ValueError('dataset feature schema differs')
    if meta['gamma']!=args.gamma or meta['reward']!=args.reward or meta['dataset_sha256']!=sha(args.dataset):
        raise ValueError('dataset reward, discount or hash differs')
    if not meta.get('input_sha256') or any(sha(p)!=h for p,h in meta['input_sha256'].items()):
        raise ValueError('dataset inputs are missing or changed; collect a fresh dataset')
    if not set(meta['training_route_seeds'])<=set(range(1,16)):
        raise ValueError('demonstrations include non-training routes')
    env=environment(args,list(range(1,16)))
    inputs=[*Path('src').rglob('*.py'),Path('scripts/improve_dqn.py'),Path('scripts/train_dqn.py'),args.dataset,args.dataset.with_suffix('.json')]
    inputs += [Path('scenarios/net/intersection.net.xml'),Path('scenarios/net/intersection.add.xml'),
               Path('scripts/make_routes.py'),Path('PERFORMANCE_PROTOCOL.json')]
    inputs += [Path('scenarios/routes/%s.seed%03d.rou.xml'%(s,n)) for s in SCENARIOS for n in range(1,16)]
    input_hashes={str(p):sha(p) for p in inputs}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    log_path=args.out.with_name('training_'+args.out.stem.removesuffix('_policy')+'.csv')
    logger=EpisodeLogger(log_path)
    model=DQN('MlpPolicy',env,policy_kwargs={'net_arch':[]},learning_rate=args.lr,
              gamma=args.gamma,buffer_size=max(100000,len(dataset['actions'])+args.steps+1),
              learning_starts=0,batch_size=128,train_freq=4,gradient_steps=1,
              target_update_interval=1000,exploration_initial_eps=.05,exploration_final_eps=.01,
              exploration_fraction=.2,replay_buffer_class=DurationReplayBuffer,
              replay_buffer_kwargs={'gamma_per_second':args.gamma,'handle_timeout_termination':False},
              device='cpu',seed=args.seed,verbose=0)
    model.feature_schema=pf.METADATA_SCHEMA
    args.out.parent.mkdir(parents=True,exist_ok=True)
    info={'status':'incomplete','learner_seed':args.seed,'feature_schema':pf.METADATA_SCHEMA,
          'dataset':str(args.dataset),'dataset_sha256':sha(args.dataset),'dataset_config':meta,
          'training_route_seeds':list(range(1,16)), 'validation_route_seeds':list(range(16,21)),
          'steps':args.steps,'learning_rate':args.lr,'gamma_per_second':args.gamma,
          'reward':args.reward,'warmstart':args.warm,'gap_scale':args.gap_scale}
    metadata_path=args.out.with_name(args.out.stem.removesuffix('_policy')+'_metadata.json')
    metadata_path.write_text(json.dumps(info,indent=2)+'\n')
    try:
        if args.warm:
            design=np.column_stack([dataset['obs'].astype(float),np.ones(len(dataset['obs']))])
            gap=(dataset['gaps']-.001)*args.gap_scale/20
            value=dataset['returns']
            target=np.column_stack([value-np.maximum(gap,0),value+np.minimum(gap,0)])
            fit=np.linalg.lstsq(design,target,rcond=None)[0]
            layer=model.q_net.q_net[0]
            with torch.no_grad():
                layer.weight.copy_(torch.tensor(fit[:-1].T,dtype=torch.float32))
                layer.bias.copy_(torch.tensor(fit[-1],dtype=torch.float32))
            model.q_net_target.load_state_dict(model.q_net.state_dict())
            for i in range(len(dataset['actions'])):
                model.replay_buffer.add(dataset['obs'][i:i+1],dataset['next_obs'][i:i+1],
                                        dataset['actions'][i:i+1],dataset['rewards'][i:i+1],
                                        dataset['dones'][i:i+1],[{'interval':float(dataset['intervals'][i])}])
        before=np.concatenate([p.detach().cpu().numpy().ravel() for p in model.q_net.parameters()])
        pre_actions=model.predict(dataset['obs'],deterministic=True)[0]
        info['initial_teacher_agreement']=float(np.mean(pre_actions==dataset['actions']))
        model.save(str(args.out).removesuffix('.zip')+'_clone')
        model.learn(total_timesteps=args.steps,callback=logger,progress_bar=False)
        after=np.concatenate([p.detach().cpu().numpy().ravel() for p in model.q_net.parameters()])
        post_actions=model.predict(dataset['obs'],deterministic=True)[0]
        info.update(status='complete',actual_timesteps=model.num_timesteps,gradient_updates=model._n_updates,
                    parameter_delta_l2=float(np.linalg.norm(after-before)),
                    final_teacher_agreement=float(np.mean(post_actions==dataset['actions'])),
                    changed_actions=float(np.mean(pre_actions!=post_actions)),
                    training_pairs=[list(p) for p in sorted(env.started_pairs)],
                    hyperparameters={'net_arch':[],'train_freq':4,'batch_size':128},
                    source_hashes={str(p):sha(p) for p in sorted([*Path('src').rglob('*.py'),Path(__file__)])})
        assert info['gradient_updates']>0 and info['parameter_delta_l2']>0
        assert all(torch.isfinite(p).all().item() for p in model.policy.parameters())
        model.save(args.out)
        if any(sha(p)!=h for p,h in input_hashes.items()):
            raise ValueError('training inputs changed during run')
        info.update(learner_seed=args.seed,requested_timesteps=args.steps,
                    configured_route_seeds=list(range(1,16)),configured_scenarios=SCENARIOS,
                    started_pairs=[{'scenario':s,'seed':n} for s,n in sorted(env.started_pairs)],
                    episodes_completed=len(logger.rows),
                    agent_overrides=sum(r['overrides_at_decision_points'] for r in logger.rows),
                    input_sha256=input_hashes, training_log_sha256=sha(log_path),
                    feature_names=pf.FEATURE_NAMES, reward_spec='per-second discounted '+args.reward+' cost /20; log terms are undiscounted diagnostics',
                    versions={p:importlib.metadata.version(p) for p in ['eclipse-sumo','libsumo','traci','stable-baselines3','torch','numpy','gymnasium']})
        info['policy_sha256']=sha(args.out)
        info['clone_path']=str(args.out).removesuffix('.zip')+'_clone.zip'
        metadata_path.write_text(json.dumps(info,indent=2)+'\n')
        print(json.dumps({k:info[k] for k in ['gradient_updates','initial_teacher_agreement','final_teacher_agreement','changed_actions','parameter_delta_l2']}),flush=True)
    finally:
        logger.close()
        env.close()


def evaluate(args):
    import run_experiment as runner
    import metrics
    seeds=[int(n) for n in args.seeds.split(',')]
    if not args.final and not set(seeds)<=set(range(1,21)):
        raise ValueError('only training/validation traffic allowed before final freeze')
    if args.final:
        selection=json.loads(Path('PERFORMANCE_SELECTION.json').read_text())
        if runner.source_hash()!=selection['source_sha256']:
            raise ValueError('source changed after selection')
        if runner.controller_config('max_pressure')!={'margin':2}:
            raise ValueError('final baseline must use frozen margin2')
        if not set(seeds)<=set(selection['final_seeds']):
            raise ValueError('not a sealed final seed')
        if args.policy and sha(args.policy)!=selection['policies'][str(args.learner_seed)]['sha256']:
            raise ValueError('final policy differs from selection freeze')
    for scenario in SCENARIOS:
        for seed in seeds:
            row=runner.run_one('dqn' if args.policy else 'max_pressure',None,scenario,seed,'sumo',False,
                               policy_path=str(args.policy) if args.policy else None)
            metrics.write_episodes([row],str(args.out))
            print(scenario,seed,row['mean_time_loss'],row['worst_approach_mean_wait'],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['collect','train','evaluate'])
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--dataset',type=Path)
    parser.add_argument('--policy',type=Path)
    parser.add_argument('--gamma',type=float,default=.99)
    parser.add_argument('--reward',choices=['queue','delay'],default='queue')
    parser.add_argument('--alpha',type=float,default=2.)
    parser.add_argument('--margin',type=float,default=1.)
    parser.add_argument('--beta',type=float,default=0.)
    parser.add_argument('--routes',type=int,default=5)
    parser.add_argument('--steps',type=int,default=10000)
    parser.add_argument('--lr',type=float,default=2e-5)
    parser.add_argument('--gap-scale',type=float,default=20.)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--learner-seed',type=int,default=0)
    parser.add_argument('--warm',action='store_true')
    parser.add_argument('--seeds',default='16,17,18,19,20')
    parser.add_argument('--final',action='store_true')
    args=parser.parse_args()
    if args.mode=='collect' and not 1<=args.routes<=15:
        parser.error('collect routes must be in1..15')
    torch.set_num_threads(1)
    if args.mode!='evaluate' and args.out.exists():
        parser.error('output exists, use a new path')
    {'collect':collect,'train':train,'evaluate':evaluate}[args.mode](args)


if __name__=='__main__':
    main()
