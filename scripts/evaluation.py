"""Three-class forecasting metrics with fixed H=0, D=1, A=2 order."""
import numpy as np


def labels(values):
    y = np.asarray(values)
    if y.ndim != 1 or not len(y) or not np.isin(y, [0, 1, 2]).all():
        raise ValueError('Expected a nonempty vector of H=0, D=1, A=2 labels')
    return y.astype(np.int64)


def classification_metrics(y, predicted):
    y, predicted = labels(y), labels(predicted)
    if y.shape != predicted.shape:
        raise ValueError('Target and prediction lengths differ')
    f1 = []
    for k in range(3):
        tp = int(((y == k) & (predicted == k)).sum())
        fp = int(((y != k) & (predicted == k)).sum())
        fn = int(((y == k) & (predicted != k)).sum())
        denom = 2 * tp + fp + fn
        f1.append(2 * tp / denom if denom else 0.0)
    return {'accuracy': float((y == predicted).mean()), 'macro_f1': float(np.mean(f1))}


def probability_metrics(y, probabilities):
    y, p = labels(y), np.asarray(probabilities, dtype=float)
    if p.shape != (len(y), 3):
        raise ValueError('Probabilities must have shape N x 3, in H/D/A order')
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-8, rtol=0):
        raise ValueError('Probabilities must be finite, nonnegative and sum to 1')
    actual = np.eye(3)[y]
    # Clip the true-class probability for finite numerical log loss only.
    ll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)).mean()
    brier = np.square(p - actual).sum(axis=1).mean()  # sum, not mean over classes
    rps = (0.5 * np.square(np.cumsum(p - actual, axis=1)[:, :2]).sum(axis=1)).mean()
    return {**classification_metrics(y, p.argmax(axis=1)), 'log_loss': float(ll),
            'brier': float(brier), 'rps': float(rps)}


def training_prior(y):
    counts = np.bincount(labels(y), minlength=3)
    return (counts + 1) / (len(y) + 3)


def development_masks(metadata):
    train = metadata['split'].eq('train').to_numpy()
    validation = (metadata['split'].eq('validation') & metadata['season_start'].isin([2018, 2019])).to_numpy()
    if not train.any() or not validation.any():
        raise ValueError('Missing requested train or development validation partition')
    if not metadata.loc[train, 'season_start'].between(2005, 2017).all():
        raise ValueError('Unexpected training seasons')
    if not metadata.loc[validation, 'season_start'].between(2018, 2019).all() or (train & validation).any():
        raise ValueError('Invalid development partition')
    if metadata.loc[train, 'date'].max() >= metadata.loc[validation, 'date'].min():
        raise ValueError('Training must precede validation chronologically')
    return train, validation
