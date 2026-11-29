"""Bounded chronological study: develop/freeze first, evaluate final test separately."""
from pathlib import Path
import argparse, copy, hashlib, json, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.special import softmax
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from threadpoolctl import threadpool_limits
from evaluation import probability_metrics, training_prior, development_masks

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT/'reports/final'
PRIVATE = ROOT/'experiments/final'
SEEDS = [42, 123, 2026]
CONFIG = dict(epochs=100, patience=10, batch_size=256, lr=.001, weight_decay=1e-4,
              dropout=.2, mlp_widths=[128,64], gru_width=32, seeds=SEEDS)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def probabilities(logits, temperature=1.):
    return softmax(np.asarray(logits, dtype=np.float64)/temperature, axis=1)


def temperature_fit(logits, y):
    def objective(log_t):
        return probability_metrics(y, probabilities(logits, np.exp(log_t)))['log_loss']
    result = minimize_scalar(objective, bounds=(-3., 3.), method='bounded')
    # Include identity as a safe fallback, including finite-sample optimization failure.
    return float(np.exp(result.x)) if result.success and result.fun < objective(0.) else 1.


class MLP(nn.Module):
    def __init__(self, columns):
        super().__init__()
        self.register_buffer('columns', torch.tensor(columns, dtype=torch.long))
        self.net = nn.Sequential(nn.Linear(len(columns),128),nn.ReLU(),nn.Dropout(.2),
                                 nn.Linear(128,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,3))
    def forward(self, x, sequence, mask):
        return self.net(x[:,self.columns])


class GRU(nn.Module):
    def __init__(self, columns):
        super().__init__()
        self.register_buffer('columns', torch.tensor(columns,dtype=torch.long))
        self.encoder = nn.GRU(20,32,batch_first=True)
        self.head = nn.Sequential(nn.Linear(64+len(columns),64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,3))
    def encode(self, sequence, mask):
        n = len(sequence)
        values = sequence.reshape(n*2,10,20)
        lengths = mask.reshape(n*2,10).sum(1)
        packed = nn.utils.rnn.pack_padded_sequence(values, lengths.clamp(min=1).cpu(),batch_first=True,enforce_sorted=False)
        _, h = self.encoder(packed)
        # No-history teams use zero representations, not learned bias from a dummy match.
        h = h[0] * (lengths>0).unsqueeze(1)
        return h.reshape(n,64)
    def forward(self, x, sequence, mask):
        return self.head(torch.cat([self.encode(sequence,mask), x[:,self.columns]],dim=1))


def data():
    meta = pd.read_csv(ROOT/'data/processed/model_matches.csv',usecols=['match_id','date','season_start','league','split'],parse_dates=['date'])
    z = np.load(ROOT/'data/processed/model_inputs.npz',allow_pickle=False)
    np.testing.assert_array_equal(z['match_id'],meta.match_id)
    np.testing.assert_array_equal(z['split'],meta.split)
    manifest=json.loads((ROOT/'data/processed/feature_manifest.json').read_text())
    assert manifest['no_odds'] and manifest['preprocessing_fit_partition']=='train (season_start <= 2017)'
    tr, dv = development_masks(meta)
    ca=(meta.split.eq('validation') & meta.season_start.eq(2020)).to_numpy()
    te=meta.split.eq('test').to_numpy()
    assert np.all(tr.astype(int)+dv+ca+te==1)
    assert meta.loc[dv,'date'].max()<meta.loc[ca,'date'].min()<meta.loc[te,'date'].min()
    assert np.isfinite(z['X']).all() and np.isfinite(z['sequence_values']).all()
    mask=z['sequence_mask']
    assert not ((~mask[:,:,:-1]) & mask[:,:,1:]).any(), 'Histories must have trailing padding'
    seq=np.concatenate([z['sequence_values'],z['sequence_observed'].astype(np.float32)],axis=-1)
    tensors=(torch.from_numpy(z['X']),torch.from_numpy(seq),torch.from_numpy(mask))
    return meta,z,manifest,dict(train=tr,development=dv,calibration=ca,test=te),tensors


def logits_for(model, tensors, indices):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(*(v[indices[i:i+1024]] for v in tensors)) for i in range(0,len(indices),1024)]).numpy()


def make_model(kind, columns):
    return GRU(columns) if kind=='gru' else MLP(columns)


def train_neural(name, kind, columns, seed, weighted, tensors, y, partitions):
    state_path=PRIVATE/(name+'.pt')
    record_path=PUBLIC/(name+'.json')
    if state_path.exists() and record_path.exists():
        record=json.loads(record_path.read_text())
        assert record['config']==CONFIG and record['input_sha256']==digest(ROOT/'data/processed/model_inputs.npz')
        assert record['columns']==columns and record['seed']==seed and record['weighted']==weighted
        return record
    torch.manual_seed(seed); np.random.seed(seed)
    model=make_model(kind,columns)
    train_idx=np.flatnonzero(partitions['train']); val_idx=np.flatnonzero(partitions['development'])
    target=torch.from_numpy(y)
    counts=np.bincount(y[train_idx],minlength=3)
    weights=torch.tensor(len(train_idx)/(3*counts),dtype=torch.float32) if weighted else None
    loss=nn.CrossEntropyLoss(weight=weights)
    optimizer=torch.optim.Adam(model.parameters(),lr=CONFIG['lr'],weight_decay=CONFIG['weight_decay'])
    best=float('inf'); best_state=None; best_epoch=0; history=[]; started=time.monotonic()
    for epoch in range(1,CONFIG['epochs']+1):
        model.train()
        for batch in torch.from_numpy(train_idx)[torch.randperm(len(train_idx))].split(CONFIG['batch_size']):
            optimizer.zero_grad()
            value=loss(model(*(v[batch] for v in tensors)),target[batch]); value.backward(); optimizer.step()
        lp=logits_for(model,tensors,val_idx)
        vl=probability_metrics(y[val_idx],probabilities(lp))['log_loss']
        tl=probability_metrics(y[train_idx],probabilities(logits_for(model,tensors,train_idx)))['log_loss']
        history.append(dict(epoch=epoch,train_log_loss=tl,development_log_loss=vl))
        if vl < best-1e-6:
            best=vl; best_epoch=epoch; best_state=copy.deepcopy(model.state_dict())
        if epoch-best_epoch>=CONFIG['patience']:break
    model.load_state_dict(best_state)
    torch.save(best_state,state_path)
    record=dict(name=name,kind=kind,columns=columns,seed=seed,weighted=weighted,config=CONFIG,
                best_epoch=best_epoch,epochs_run=epoch,seconds=time.monotonic()-started,history=history,
                input_sha256=digest(ROOT/'data/processed/model_inputs.npz'),checkpoint_sha256=digest(state_path))
    for part in ['train','development']:
        idx=np.flatnonzero(partitions[part]);p=probabilities(logits_for(model,tensors,idx))
        record[part]=detailed_metrics(y[idx],p)
    write_json(record_path,record)
    print(name,'best epoch',best_epoch,'dev log loss',round(best,4),flush=True)
    return record


def detailed_metrics(y,p):
    result=probability_metrics(y,p)
    result['classes']=classification_report(y,p.argmax(1),labels=[0,1,2],target_names=['H','D','A'],output_dict=True,zero_division=0)
    result['confusion']=confusion_matrix(y,p.argmax(1),labels=[0,1,2]).tolist()
    result['auc']={k:float(roc_auc_score(y==j,p[:,j])) if len(np.unique(y==j))==2 else None for j,k in enumerate(['H','D','A'])}
    return result


def develop():
    if (PUBLIC/'selection.json').exists():
        raise RuntimeError('Selection already frozen. Preserve this run; do not overwrite it.')
    meta,z,manifest,partitions,tensors=data(); y=z['y']; x=z['X']
    cols=manifest['model_matrix_columns']
    elo=[cols.index(k) for k in ['home_elo','away_elo','elo_difference']]
    summaries=[cols.index(k) for k in ['home_elo','away_elo','home_rest_days','away_rest_days','season_day']]
    no_shots=[i for i,k in enumerate(cols) if 'shots' not in k and 'sot' not in k]
    tr=partitions['train'];dv=partitions['development']
    classical={}
    for name,selected_cols in [('logistic',list(range(x.shape[1]))),('elo',elo)]:
        model=LogisticRegression(C=1,max_iter=2000,solver='lbfgs',random_state=42,tol=1e-4)
        model.fit(x[tr][:,selected_cols],y[tr])
        if model.n_iter_.max()>=2000:raise RuntimeError('Classical model did not converge')
        np.testing.assert_array_equal(model.classes_,[0,1,2])
        np.savez(PRIVATE/(name+'.npz'),coef=model.coef_,intercept=model.intercept_,columns=selected_cols)
        classical[name]=detailed_metrics(y[dv],model.predict_proba(x[dv][:,selected_cols]))
    write_json(PUBLIC/'classical_development.json',classical)
    runs=[]
    for weighted in [False,True]:
        for seed in SEEDS:
            name=f'mlp_{"weighted" if weighted else "plain"}_{seed}'
            runs.append(train_neural(name,'mlp',list(range(x.shape[1])),seed,weighted,tensors,y,partitions))
    for seed in SEEDS:
        runs.append(train_neural(f'gru_{seed}','gru',summaries,seed,False,tensors,y,partitions))
    chosen=min(['plain','weighted'],key=lambda s:np.mean([r['development']['log_loss'] for r in runs if r['name'].startswith('mlp_'+s)]))
    ablation=train_neural('mlp_no_shots_42','mlp',no_shots,42,chosen=='weighted',tensors,y,partitions)
    selected=[r['name'] for r in runs if r['kind']=='gru' or r['name'].startswith('mlp_'+chosen)]
    # Grouped permutation importance on development only, preserving each group's flags.
    representative=next(r for r in runs if r['name']==f'mlp_{chosen}_42')
    model=make_model('mlp',representative['columns']);model.load_state_dict(torch.load(PRIVATE/(representative['name']+'.pt'),weights_only=True))
    idx=np.flatnonzero(dv); rng=np.random.default_rng(42); importance={}
    base=representative['development']['log_loss']
    groups={'elo':[i for i,k in enumerate(cols) if 'elo' in k],
            'shots':[i for i,k in enumerate(cols) if 'shots' in k or 'sot' in k],
            'goals_points':[i for i,k in enumerate(cols) if 'goals' in k or 'points' in k],
            'rest':[i for i,k in enumerate(cols) if 'rest' in k]}
    for group,indices in groups.items():
        changes=[]
        for _ in range(3):
            tx=tensors[0][idx].clone(); tx[:,indices]=tx[rng.permutation(len(idx))][:,indices]
            p=probabilities(logits_for(model,(tx,tensors[1][idx],tensors[2][idx]),np.arange(len(idx))))
            changes.append(probability_metrics(y[idx],p)['log_loss']-base)
        importance[group]=dict(mean_increase=float(np.mean(changes)),sd=float(np.std(changes)),repeats=changes)
    write_json(PUBLIC/'development_importance.json',importance)
    selection=dict(date='2026-11-29',config=CONFIG,selected_mlp_variant=chosen,selected_neural=selected,
                   representative_seed=42,ablation=ablation['name'],classical=['logistic','elo','training_frequency','always_home'],
                   selection_rule='Lowest mean uncalibrated development log loss across three MLP seeds; GRU architecture fixed.',
                   calibration_rule='Per-neural-run scalar temperature on 2020/21, bounded exp(-3) to exp(3), identity fallback.',
                   test_policy='One final fixed comparison; no tuning after test results.',
                   counts={k:int(v.sum()) for k,v in partitions.items()},
                   input_sha256=digest(ROOT/'data/processed/model_inputs.npz'),
                   manifest_sha256=digest(ROOT/'data/processed/feature_manifest.json'),
                   checkpoint_sha256={name:digest(PRIVATE/(name+'.pt')) for name in selected},
                   classical_sha256={name:digest(PRIVATE/(name+'.npz')) for name in ['logistic','elo']},
                   prior=training_prior(y[tr]).tolist(),final_test_evaluated=False,
                   omitted=['XGBoost','team embeddings','expanding folds','held-out-league retraining','COVID-history rebuild','burn-in sensitivity'])
    write_json(PUBLIC/'selection.json',selection)
    print('SELECTION FROZEN:',chosen,flush=True)


def paired_interval(y,p,q,dates,repeats=1000):
    delta=-np.log(np.clip(p[np.arange(len(y)),y],1e-15,1))+np.log(np.clip(q[np.arange(len(y)),y],1e-15,1))
    _,ids=np.unique(dates,return_inverse=True)
    sums=np.bincount(ids,weights=delta);counts=np.bincount(ids)
    rng=np.random.default_rng(42);sample=[]
    for _ in range(repeats):
        draw=rng.integers(0,len(sums),size=len(sums)); sample.append(sums[draw].sum()/counts[draw].sum())
    return dict(mean_difference=float(delta.mean()),lower=float(np.quantile(sample,.025)),upper=float(np.quantile(sample,.975)),replicates=repeats,blocks=len(sums))


def evaluate():
    if (PUBLIC/'final_metrics.json').exists():raise RuntimeError('Final evaluation exists; no automatic rerun')
    selection=json.loads((PUBLIC/'selection.json').read_text())
    meta,z,manifest,parts,tensors=data();y=z['y'];x=z['X']
    assert digest(ROOT/'data/processed/model_inputs.npz')==selection['input_sha256']
    assert digest(ROOT/'data/processed/feature_manifest.json')==selection['manifest_sha256']
    idx=np.flatnonzero(parts['test']);cal=np.flatnonzero(parts['calibration']);test_y=y[idx]
    predictions={'training_frequency':np.tile(selection['prior'],(len(idx),1))}
    for name in ['logistic','elo']:
        assert digest(PRIVATE/(name+'.npz'))==selection['classical_sha256'][name]
        fit=np.load(PRIVATE/(name+'.npz'))
        predictions[name]=probabilities(x[idx][:,fit['columns']]@fit['coef'].T+fit['intercept'])
    calibration={}
    # Temperature is fitted before computing any test score.
    for name in selection['selected_neural']:
        assert digest(PRIVATE/(name+'.pt'))==selection['checkpoint_sha256'][name]
        record=json.loads((PUBLIC/(name+'.json')).read_text())
        model=make_model(record['kind'],record['columns']);model.load_state_dict(torch.load(PRIVATE/(name+'.pt'),weights_only=True))
        lc=logits_for(model,tensors,cal);temp=temperature_fit(lc,y[cal])
        calibration[name]=dict(temperature=temp,before=detailed_metrics(y[cal],probabilities(lc)),after=detailed_metrics(y[cal],probabilities(lc,temp)))
        lt=logits_for(model,tensors,idx)
        predictions[name]=probabilities(lt);predictions[name+'_cal']=probabilities(lt,temp)
    write_json(PUBLIC/'calibration.json',calibration)
    results={name:detailed_metrics(test_y,p) for name,p in predictions.items()}
    results['always_home']={'accuracy':float((test_y==0).mean()),'macro_f1':None,'log_loss':None,'brier':None,'rps':None}
    from evaluation import classification_metrics
    results['always_home'].update(classification_metrics(test_y,np.zeros(len(idx),dtype=int)))
    write_json(PUBLIC/'final_metrics.json',results)
    out=meta.loc[parts['test']].reset_index(drop=True);out['target']=test_y
    for name,p in predictions.items():
        for j,label in enumerate(['H','D','A']):out[name+'_'+label]=p[:,j]
    out.to_csv(PRIVATE/'test_predictions.csv',index=False)
    representative=f"mlp_{selection['selected_mlp_variant']}_42"
    names=['logistic','elo',representative,representative+'_cal','gru_42','gru_42_cal']
    odds=pd.read_csv(ROOT/'data/processed/odds_benchmarks.csv').set_index('match_id').reindex(out.match_id)
    market={}
    for market_name in ['b365_pre','pinnacle_close']:
        p=odds[[market_name+'_p_'+label for label in ['H','D','A']]].to_numpy(float)
        valid=np.isfinite(p).all(1)&(p>0).all(1)
        if valid.any():
            market[market_name]=dict(count=int(valid.sum()),metrics={name:detailed_metrics(test_y[valid],predictions[name][valid]) for name in names})
            market[market_name]['metrics']['market']=detailed_metrics(test_y[valid],p[valid])
            market[market_name]['mlp_minus_market']=paired_interval(test_y[valid],predictions[representative+'_cal'][valid],p[valid],out.date.to_numpy()[valid])
    write_json(PUBLIC/'market.json',market)
    slices={}
    for field in ['league','season_start']:
        slices[field]={str(group):{'count':int((out[field]==group).sum()),'metrics':{name:probability_metrics(test_y[out[field]==group],predictions[name][out[field]==group]) for name in names}} for group in sorted(out[field].unique())}
    write_json(PUBLIC/'slices.json',slices)
    intervals={name+'_minus_logistic':paired_interval(test_y,predictions[name],predictions['logistic'],out.date.to_numpy()) for name in names if name!='logistic'}
    write_json(PUBLIC/'paired_intervals.json',intervals)
    summary={}
    for family,base in [('mlp',f"mlp_{selection['selected_mlp_variant']}"),('gru','gru')]:
        for suffix in ['', '_cal']:
            values=[results[f'{base}_{seed}{suffix}'] for seed in SEEDS]
            summary[family+suffix]={metric:{'mean':float(np.mean([v[metric] for v in values])),'sd':float(np.std([v[metric] for v in values],ddof=1))} for metric in ['accuracy','macro_f1','log_loss','brier','rps']}
    write_json(PUBLIC/'seed_summary.json',summary)
    write_json(PUBLIC/'evaluation_receipt.json',dict(date='2026-11-29',selection_sha256=digest(PUBLIC/'selection.json'),test_count=len(idx),calibration_count=len(cal),final_test_evaluated=True))
    pd.DataFrame({k:{m:v[m] for m in ['accuracy','macro_f1','log_loss','brier','rps']} for k,v in results.items()}).T.to_csv(PUBLIC/'comparison.csv',index_label='model')
    print(pd.read_csv(PUBLIC/'comparison.csv').to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['develop','evaluate']);args=parser.parse_args()
    PUBLIC.mkdir(parents=True,exist_ok=True);PRIVATE.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=2):
        develop() if args.stage=='develop' else evaluate()
