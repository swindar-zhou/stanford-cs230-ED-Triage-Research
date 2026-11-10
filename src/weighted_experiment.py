"""Train/validation-only class weighting; preserves baseline and never loads 2022."""
import copy, hashlib, json, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from .build_cohort import ROOT, CLASSES, FEATURES
from .experiment import preprocessor, metrics

OUT=ROOT/'results/weighted_v1'

def weights(y, alpha):
    counts=np.bincount(y,minlength=4)
    assert (counts>0).all()
    w=(len(y)/(4*counts))**alpha
    return w/np.mean(w[y])

def fit_mlp(x,y,xv,yv,w):
    torch.manual_seed(230)
    net=nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,32),nn.ReLU(),nn.Dropout(.15),nn.Linear(32,4))
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    criterion=nn.CrossEntropyLoss(weight=torch.tensor(w,dtype=torch.float32))
    xt=torch.tensor(x);yt=torch.tensor(y,dtype=torch.long)
    vt=torch.tensor(xv);vy=torch.tensor(yv,dtype=torch.long)
    loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(xt,yt),batch_size=256,shuffle=True,generator=torch.Generator().manual_seed(230))
    best=float('inf');stale=0;history=[]
    for epoch in range(80):
        net.train()
        for xb,yb in loader:
            opt.zero_grad();loss=criterion(net(xb),yb);loss.backward();opt.step()
        net.eval()
        with torch.no_grad(): value=criterion(net(vt),vy).item()
        history.append({'epoch':epoch+1,'weighted_validation_loss':value})
        if value<best-1e-5:
            best=value;state=copy.deepcopy(net.state_dict());chosen=epoch+1;stale=0
        else: stale+=1
        if stale>=10: break
    net.load_state_dict(state);net.eval()
    with torch.no_grad(): p=torch.softmax(net(vt),dim=1).numpy()
    return p,chosen,history

def main():
    OUT.mkdir(exist_ok=True)
    protocol=json.loads((ROOT/'configs/weighted_v1.json').read_text())
    baseline_paths=sorted((ROOT/'results/baseline_v1').glob('*'))
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in baseline_paths}
    train=pd.read_csv(ROOT/'data/processed/2020.csv')
    val=pd.read_csv(ROOT/'data/processed/2021.csv')
    y=train.label.to_numpy(dtype=int);yv=val.label.to_numpy(dtype=int)
    assert set(train.record_id).isdisjoint(val.record_id)
    prep=preprocessor(FEATURES)
    x=prep.fit_transform(train[FEATURES]).astype(np.float32)
    xv=prep.transform(val[FEATURES]).astype(np.float32)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    rows=[];classrows=[];cal=[];cms={};details=[]
    for kind in protocol['models']:
        for alpha in protocol['alphas']:
            w=weights(y,alpha);name=f'{kind}_weighted_{alpha}'
            if kind=='logistic':
                model=LogisticRegression(C=1,max_iter=2000,random_state=230)
                model.fit(x,y,sample_weight=w[y]);prob=model.predict_proba(xv)
                extra={'iterations':model.n_iter_.tolist()}
            else:
                prob,epoch,hist=fit_mlp(x,y,xv,yv,w)
                extra={'best_epoch':epoch,'history':hist}
            summary,pc,bins,cm=metrics(yv,prob,name,'validation')
            matrix=np.array(cm)
            summary.update(alpha=alpha,kind=kind)
            for i,label in [(1,'critical_care'),(3,'hospital_transfer')]:
                summary[label+'_recall']=pc[i]['recall'];summary[label+'_precision']=pc[i]['precision']
                summary[label+'_fp']=int(matrix[:,i].sum()-matrix[i,i])
                summary[label+'_tp']=int(matrix[i,i])
                summary[label+'_predicted']=int(matrix[:,i].sum())
            rows.append(summary);classrows.extend(pc);cal.extend(bins);cms[name]=cm
            details.append({'model':name,'weights':w.tolist(),**extra})
            # Private local probabilities support later verification; excluded from Git.
            private=ROOT/'data/weighted_v1';private.mkdir(exist_ok=True)
            np.savez_compressed(private/f'{name}_validation.npz',y=yv,p=prob)
            print(json.dumps(summary),flush=True)
    candidates=pd.DataFrame(rows)
    eligible=candidates[(candidates.critical_care_recall>0)&(candidates.hospital_transfer_recall>0)]
    success=len(eligible)>0
    chosen=(eligible if success else candidates).sort_values(['macro_f1','model'],ascending=[False,True]).iloc[0]
    candidates.to_csv(OUT/'validation_metrics.csv',index=False)
    pd.DataFrame(classrows).to_csv(OUT/'per_class_metrics.csv',index=False)
    pd.DataFrame(cal).to_csv(OUT/'calibration.csv',index=False)
    (OUT/'confusion_matrices.json').write_text(json.dumps(cms,indent=2))
    result={'selected':chosen.model,'both_target_recalls_positive':success,'protocol':protocol,'models':details,
            'baseline_sha256':before,'training_counts':np.bincount(y,minlength=4).tolist(),
            'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'validation_is_selection_set':True,'test_evaluated':False}
    assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in baseline_paths}
    (OUT/'selection.json').write_text(json.dumps(result,indent=2))
    print('SELECTED '+chosen.model,flush=True)

if __name__=='__main__':main()
