"""Figure 3 (NISQ resilience): statistics from the per-chain noise records.

Inputs: data/bbht_sparse_chain_metrics.csv (BBHT at four noise levels, clean Sparse-RS),
        data/comparator_chain_metrics.csv (Vanilla Grover and GAS-BBHT at four noise levels).
        restricted_first_hit = first-hit query count, H = 10^5 if no hit by H.
Output: data/per_image_metrics.csv, data/paired_image_ratios.csv, data/main_figure_data.csv,
        data/noise_envelopes.csv, data/component_figure_data.csv, data/setting_summary.csv.
"""
import collections,csv,math,statistics
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent
DATA=OUT/'data';DATA.mkdir(exist_ok=True)
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(name,rs):
    with (DATA/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
rs=read(DATA/'comparator_chain_metrics.csv')+read(DATA/'bbht_sparse_chain_metrics.csv')
assert len(rs)==19500
groups=collections.defaultdict(list)
for r in rs:groups[r['dataset'],int(r['image_index']),r['method'],float(r['p'])].append(r)
assert len(groups)==1950 and all(len(x)==10 for x in groups.values())
images=[]
for (ds,im,m,p),rr in sorted(groups.items()):
    images.append(dict(dataset=ds,image_index=im,method=m,p=p,n=int(rr[0]['n']),rho=float(rr[0]['rho']),
        mean_cost=statistics.mean(int(r['restricted_first_hit']) for r in rr),
        hits_by_H=sum(r['hit_by_H']=='True' for r in rr),runs=len(rr)))
write('per_image_metrics.csv',images)
idx={(r['dataset'],r['image_index'],r['method'],r['p']):r for r in images}
paired=[]
for r in images:
    if r['method']=='SparseRS':continue
    ds,im,p=r['dataset'],r['image_index'],r['p']
    base=idx[ds,im,'SparseRS',0.];bb=idx[ds,im,'BBHTOnly',p]
    paired.append(dict(r,sparse_rs_mean_cost=base['mean_cost'],
        sparse_rs_over_method=base['mean_cost']/r['mean_cost'],
        method_over_bbht=r['mean_cost']/bb['mean_cost']))
write('paired_image_ratios.csv',paired)
def binned(method,field,seed):
    bins=collections.defaultdict(list);out=[];rng=np.random.RandomState(seed)
    for r in paired:
        if r['method']==method:bins[r['dataset'],r['p'],math.floor(math.log10(r['rho']))].append(r)
    for (ds,p,d),rr in sorted(bins.items()):
        v=np.array([r[field] for r in rr]);lo=hi=''
        if len(v)>=5:lo,hi=np.percentile(v[rng.randint(0,len(v),size=(4000,len(v)))].mean(axis=1),[2.5,97.5])
        out.append(dict(dataset=ds,n=rr[0]['n'],method=method,p=p,decade=d,
            bin_center=10.**(d+.5),images=len(rr),mean_ratio=float(v.mean()),ci_low=lo,ci_high=hi,
            hits_by_H=sum(r['hits_by_H'] for r in rr),runs=10*len(rr),estimand=field))
    return out
main=binned('BBHTOnly','sparse_rs_over_method',20261015)+binned('VanillaGrover','sparse_rs_over_method',20261016)
component=binned('GASBBHT','method_over_bbht',20261017)
write('main_figure_data.csv',main);write('component_figure_data.csv',component)
# Noise envelope: pointwise min/max of the four noise-condition means in each density bin.
envelopes=[]
groups_env=collections.defaultdict(list)
for r in main:groups_env[r['dataset'],r['method'],r['decade']].append(r)
for (ds,m,d),rr in sorted(groups_env.items()):
    assert len(rr)==4
    envelopes.append(dict(dataset=ds,method=m,decade=d,bin_center=rr[0]['bin_center'],images=rr[0]['images'],
        lower=min(r['mean_ratio'] for r in rr),upper=max(r['mean_ratio'] for r in rr),noise_conditions=4,
        definition='min/max of condition means, including clean'))
write('noise_envelopes.csv',envelopes)
settings=[]
for ds,m,p in sorted(set((r['dataset'],r['method'],r['p']) for r in images)):
    rr=[r for r in images if (r['dataset'],r['method'],r['p'])==(ds,m,p)]
    settings.append(dict(dataset=ds,method=m,p=p,images=len(rr),runs=10*len(rr),
        hits_by_H=sum(r['hits_by_H'] for r in rr),mean_cost=statistics.mean(r['mean_cost'] for r in rr)))
write('setting_summary.csv',settings)
assert len(main)==112 and len(component)==56
print('Figure 3: 19500 chains, 112 main points, 56 component points, 28 envelope bins.')
