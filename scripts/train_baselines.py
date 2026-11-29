"""One fixed baseline experiment; never evaluates calibration or final-test rows."""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import time
import warnings
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import classification_report, confusion_matrix
from threadpoolctl import threadpool_limits
from evaluation import classification_metrics, probability_metrics, training_prior, development_masks

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root
    data_path = root/'data/processed/model_inputs.npz'
    meta = pd.read_csv(root/'data/processed/model_matches.csv', usecols=['match_id','split','season_start','date'], parse_dates=['date'])
    manifest = json.loads((root/'data/processed/feature_manifest.json').read_text())
    with np.load(data_path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['match_id'], meta.match_id.to_numpy())
        np.testing.assert_array_equal(z['split'], meta.split.to_numpy())
        train, val = development_masks(meta)
        # Only the specified partitions are ever passed to fitting or evaluation.
        x_train = z['X'][train].astype(np.float64)
        y_train = z['y'][train]
        x_val = z['X'][val].astype(np.float64)
        y_val = z['y'][val]
    assert x_train.shape[1] == len(manifest['model_matrix_columns']) == 260
    assert np.isfinite(x_train).all() and np.isfinite(x_val).all()
    assert manifest['no_odds'] is True
    params = {'C': 1.0, 'penalty': 'l2', 'solver': 'lbfgs', 'class_weight': None,
              'random_state': 42, 'tol': 1e-4, 'max_iter': 2000}
    started = time.perf_counter()
    attempts = []
    with threadpool_limits(limits=2):
        for limit in [2000, 5000]:
            params['max_iter'] = limit
            model = LogisticRegression(**params)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                model.fit(x_train, y_train)
            failed = any(issubclass(w.category, ConvergenceWarning) for w in caught)
            attempts.append({'max_iter':limit, 'iterations':int(model.n_iter_.max()), 'converged':not failed})
            if not failed: break
        else:
            raise RuntimeError('Logistic regression failed to converge; do not publish results')
        np.testing.assert_array_equal(model.classes_, [0, 1, 2])
        p_train, p_val = model.predict_proba(x_train), model.predict_proba(x_val)
    elapsed = time.perf_counter()-started
    prior = training_prior(y_train)
    p_prior = np.broadcast_to(prior, (len(y_val), 3))
    home_metrics = {**classification_metrics(y_val, np.zeros(len(y_val), dtype=int)), 'log_loss':None, 'brier':None, 'rps':None}
    metrics = {'always_home':home_metrics, 'training_frequency':probability_metrics(y_val, p_prior),
               'logistic_regression':probability_metrics(y_val, p_val)}
    result = {'experiment':'project_update_fixed_baselines', 'class_order':['H','D','A'],
        'train_seasons':'2005/06-2017/18', 'validation_seasons':'2018/19-2019/20',
        'training_matches':int(train.sum()), 'validation_matches':int(val.sum()),
        'calibration_season_2020_evaluated':False, 'final_test_evaluated':False,
        'feature_count':x_train.shape[1], 'primary_inputs_include_odds':False,
        'configuration':params, 'attempts':attempts, 'fit_and_predict_seconds':elapsed,
        'training_class_counts':np.bincount(y_train,minlength=3).tolist(),
        'validation_class_counts':np.bincount(y_val,minlength=3).tolist(),
        'smoothed_training_prior':prior.tolist(), 'validation_metrics':metrics,
        'logistic_training_metrics':probability_metrics(y_train, p_train),
        'logistic_validation_by_season':{str(s):probability_metrics(y_val[meta.loc[val,'season_start'].to_numpy()==s],p_val[meta.loc[val,'season_start'].to_numpy()==s]) for s in [2018,2019]},
        'metric_conventions':{'log_loss':'natural logarithm; true probability clipped at 1e-15', 'brier':'sum of three squared errors, range 0-2','rps':'mean of two cumulative squared errors, H/D/A order','macro_f1':'mean across all 3 labels, undefined class F1=0'},
        'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'scikit_learn':sklearn.__version__},
        'inputs_sha256':hashlib.sha256(data_path.read_bytes()).hexdigest(),
        'feature_manifest_sha256':hashlib.sha256((root/'data/processed/feature_manifest.json').read_bytes()).hexdigest()}
    public = root/'reports/baselines'; private = root/'experiments/project_update'
    public.mkdir(parents=True, exist_ok=True); private.mkdir(parents=True, exist_ok=True)
    (public/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    pd.DataFrame(metrics).T.rename_axis('model').to_csv(public/'validation_metrics.csv')
    class_detail = {'classification_report': classification_report(y_val, p_val.argmax(1), labels=[0,1,2], target_names=['home','draw','away'], output_dict=True, zero_division=0),
                    'confusion_matrix_H_D_A': confusion_matrix(y_val, p_val.argmax(1), labels=[0,1,2]).tolist()}
    (public/'class_metrics.json').write_text(json.dumps(class_detail,indent=2)+'\n')
    preds = meta.loc[val,['match_id','season_start','date']].reset_index(drop=True)
    preds['target']=y_val
    for j,label in enumerate(['H','D','A']):
        preds['logistic_p_'+label]=p_val[:,j]
        preds['frequency_p_'+label]=p_prior[:,j]
    preds.to_csv(private/'validation_predictions.csv',index=False)
    np.savez_compressed(private/'logistic_coefficients.npz',coef=model.coef_,intercept=model.intercept_,classes=model.classes_)
    (private/'configuration.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
