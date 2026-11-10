"""Fixed experiments, validation-only early stopping, aggregate-only publication."""
import copy
import hashlib
import json
import os
import platform
import random
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score,
    precision_recall_fscore_support, confusion_matrix, log_loss, accuracy_score)
from xgboost import XGBClassifier
from .build_cohort import ROOT, CLASSES, FEATURES, NUMERIC, CATEGORICAL, VITALS

def preprocessor(columns):
    numeric = [c for c in NUMERIC if c in columns]
    categorical = [c for c in CATEGORICAL if c in columns]
    return ColumnTransformer([
        ('numeric', Pipeline([('fill', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True)),
                              ('scale', StandardScaler())]), numeric),
        ('categorical', Pipeline([('fill', SimpleImputer(strategy='constant', fill_value=-1)),
                                  ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), categorical)
    ], remainder='drop')

def train_mlp(train, y, validation, yv, config, name):
    torch.manual_seed(config['seed'])
    model = nn.Sequential(nn.Linear(train.shape[1], 64), nn.ReLU(), nn.Dropout(config['dropout']),
                          nn.Linear(64, 32), nn.ReLU(), nn.Dropout(config['dropout']), nn.Linear(32, 4))
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    loss_fn = nn.CrossEntropyLoss()
    x = torch.tensor(train, dtype=torch.float32)
    labels = torch.tensor(y, dtype=torch.long)
    xv = torch.tensor(validation, dtype=torch.float32)
    labels_v = torch.tensor(yv, dtype=torch.long)
    generator = torch.Generator().manual_seed(config['seed'])
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, labels),
                batch_size=config['batch_size'], shuffle=True, generator=generator)
    best, best_epoch, stale, history = float('inf'), 0, 0, []
    for epoch in range(config['max_epochs']):
        model.train()
        total = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(yb)
        model.eval()
        with torch.no_grad():
            validation_loss = loss_fn(model(xv), labels_v).item()
        history.append({'model': name, 'epoch': epoch + 1, 'train_loss': total / len(y), 'validation_loss': validation_loss})
        if validation_loss < best - 1e-5:
            best, best_epoch, stale = validation_loss, epoch + 1, 0
            state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= config['patience']:
            break
    model.load_state_dict(state)
    model.eval()
    def predict(a):
        with torch.no_grad():
            return torch.softmax(model(torch.tensor(a, dtype=torch.float32)), dim=1).numpy()
    return predict, history, best_epoch

def metrics(y, probabilities, name, split):
    probabilities = np.asarray(probabilities, dtype=float)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    predicted = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(y, predicted, labels=range(4), zero_division=0)
    per_class, aucs = [], []
    for i, label in enumerate(CLASSES):
        truth = (y == i).astype(int)
        valid = len(np.unique(truth)) == 2
        auc = roc_auc_score(truth, probabilities[:, i]) if valid else np.nan
        aucs.append(auc)
        per_class.append({'model': name, 'split': split, 'class': label, 'n': int(support[i]),
            'prevalence': float(truth.mean()), 'precision': precision[i], 'recall': recall[i], 'f1': f1[i],
            'auroc': auc, 'auprc': average_precision_score(truth, probabilities[:, i]) if valid else np.nan})
    confidence = probabilities.max(axis=1)
    correct = predicted == y
    ece = 0.0
    calibration = []
    for i in range(10):
        mask = (confidence >= i / 10) & ((confidence < (i + 1) / 10) if i < 9 else (confidence <= 1))
        if mask.any():
            acc, conf = correct[mask].mean(), confidence[mask].mean()
            ece += mask.mean() * abs(acc - conf)
            calibration.append({'model': name, 'split': split, 'bin': i, 'n': int(mask.sum()),
                                'accuracy': float(acc), 'confidence': float(conf)})
    summary = {'model': name, 'split': split, 'n': len(y), 'accuracy': accuracy_score(y, predicted),
        'macro_f1': f1_score(y, predicted, labels=range(4), average='macro', zero_division=0),
        'macro_auroc': float(np.mean(aucs)), 'log_loss': log_loss(y, probabilities, labels=range(4)),
        'brier_multiclass': float(np.mean(np.sum((probabilities - np.eye(4)[y]) ** 2, axis=1))),
        'ece_top_label_10bins': ece}
    # Binary collapse is secondary: predicts inpatient admission OR hospital transfer,
    # not admission to this hospital alone. No separately tuned threshold.
    binary = (y != 0).astype(int)
    pb = 1 - probabilities[:, 0]
    summary['admission_or_transfer_auroc'] = roc_auc_score(binary, pb) if len(np.unique(binary)) == 2 else np.nan
    return summary, per_class, calibration, confusion_matrix(y, predicted, labels=range(4)).tolist()

def main():
    config = json.loads((ROOT / 'configs' / 'baseline.json').read_text())
    random.seed(config['seed']); np.random.seed(config['seed'])
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    frames = {s: pd.read_csv(ROOT / 'data' / 'processed' / f'{year}.csv') for s, year in
              [('train', config['train_year']), ('validation', config['validation_year']), ('test', config['test_year'])]}
    for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        assert set(frames[a].record_id).isdisjoint(frames[b].record_id)
    y = frames['train'].label.to_numpy(dtype=int)
    yv = frames['validation'].label.to_numpy(dtype=int)
    assert set(y) == set(range(4)), 'Missing training class; stop and review cohort rather than invent results.'
    specifications = [('majority', ['IMMEDR']), ('triage_logistic', ['IMMEDR']),
                      ('full_logistic', FEATURES), ('xgboost', FEATURES), ('mlp', FEATURES),
                      ('mlp_no_vitals', [c for c in FEATURES if c not in VITALS]),
                      ('mlp_no_reason', [c for c in FEATURES if c != 'RFV1'])]
    summaries, classes, calibration, curves, metadata = [], [], [], [], []
    matrices = {}
    for name, columns in specifications:
        prep = preprocessor(columns)
        x = prep.fit_transform(frames['train'][columns]).astype(np.float32)
        xv = prep.transform(frames['validation'][columns]).astype(np.float32)
        if name.startswith('mlp'):
            predict, history, best_epoch = train_mlp(x, y, xv, yv, config, name)
            curves.extend(history)
            details = {'best_epoch': best_epoch}
        else:
            if name == 'majority':
                model = DummyClassifier(strategy='most_frequent')
            elif name == 'xgboost':
                model = XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05,
                    subsample=0.8, colsample_bytree=0.8, objective='multi:softprob', num_class=4,
                    eval_metric='mlogloss', n_jobs=2, random_state=config['seed'], tree_method='hist')
            else:
                model = LogisticRegression(C=1.0, max_iter=2000, random_state=config['seed'])
            model.fit(x, y)
            predict = model.predict_proba
            details = {'parameters': model.get_params()}
        metadata.append({'model': name, 'features': columns, 'encoded_dimensions': int(x.shape[1]), **details})
        # Test transformation and evaluation occur only after training/checkpoint selection.
        for split in ['validation', 'test']:
            frame = frames[split]
            probabilities = predict(prep.transform(frame[columns]).astype(np.float32))
            summary, per_class, bins, cm = metrics(frame.label.to_numpy(dtype=int), probabilities, name, split)
            summaries.append(summary); classes.extend(per_class); calibration.extend(bins)
            matrices[f'{name}_{split}'] = cm
        print(f'Completed {name}; validation macro F1 {summaries[-2]["macro_f1"]:.3f}', flush=True)
    output = ROOT / 'results'
    pd.DataFrame(summaries).to_csv(output / 'metrics.csv', index=False)
    pd.DataFrame(classes).to_csv(output / 'per_class_metrics.csv', index=False)
    pd.DataFrame(calibration).to_csv(output / 'calibration.csv', index=False)
    pd.DataFrame(curves).to_csv(output / 'training_curves.csv', index=False)
    (output / 'confusion_matrices.json').write_text(json.dumps(matrices, indent=2))
    provenance = {'config': config, 'models': metadata, 'python': platform.python_version(),
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'run_id': os.environ.get('GITHUB_RUN_ID'), 'run_attempt': os.environ.get('GITHUB_RUN_ATTEMPT'),
        'split_hashes': {s: hashlib.sha256('\n'.join(f.record_id).encode()).hexdigest() for s, f in frames.items()},
        'patient_level_disjointness': 'Not verifiable from public annual identifiers',
        'sample_weighting': 'Unweighted; not nationally representative performance'}
    (output / 'run_metadata.json').write_text(json.dumps(provenance, indent=2, default=str))

if __name__ == '__main__':
    main()
