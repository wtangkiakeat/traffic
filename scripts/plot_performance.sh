#!/bin/sh
# Plot paired final outcomes without running the simulator.
set -eu
cd "$(dirname "$0")/.."
MPLCONFIGDIR="$PWD/scratch/matplotlib" .venv/bin/python - <<'PY'
import csv,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,'src')
from m7_analysis import crossed_interval
out=Path('results/performance/final')
s=json.loads((out/'summary.json').read_text())
read=lambda p:{(r['scenario'],int(r['seed'])):r for r in csv.DictReader(p.open())}
b=read(out/'baseline.csv')
g={k:read(out/('learner_'+k+'.csv')) for k in s['learner_seeds']}
scenarios=['balanced','heavy','side_road','uneven']
fig,axes=plt.subplots(1,2,figsize=(10,4))
for i,scene in enumerate(scenarios):
    a=np.array([[float(g[k][(scene,n)]['mean_time_loss'])-float(b[(scene,n)]['mean_time_loss']) for n in s['traffic_seeds']] for k in g])
    lo,hi=crossed_interval(a)
    axes[0].vlines(i,lo,hi,color='#225b8c',linewidth=2)
    axes[0].scatter(i,a.mean(),color='#225b8c',zorder=3)
    wait=s['per_scenario'][scene]['worst_wait_delta_seconds']
    axes[1].bar(i,wait,color='#a3453d' if wait>0 else '#36765b',width=.6)
for ax in axes:
    ax.axhline(0,color='#777777',linewidth=1)
    ax.set_xticks(range(4),['Balanced','Heavy','Side road','Uneven'],rotation=15)
    ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True)
axes[0].set_ylabel('DQN minus max-pressure mean time loss (s)')
axes[0].set_title('Delay; descriptive crossed 95% intervals')
axes[1].set_ylabel('DQN minus max-pressure worst-approach wait (s)')
axes[1].set_title('Secondary fairness trade-off')
fig.suptitle('Expert-assisted DQN: %.2f%% lower scenario-balanced delay'%(100*s['relative_improvement']))
fig.tight_layout()
fig.savefig(out/'comparison.png',dpi=150)
plt.close(fig)
PY
