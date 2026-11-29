"""Create aggregate publication figures from the frozen study outputs.

Reads reports/final/*.json and the local test predictions, and writes each
figure as PDF (for LaTeX) and PNG to reports/final/figures/.
"""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/eurosoccer-matplotlib')
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'reports/final';F=P/'figures'

def read(name):
    """Load one saved JSON result from reports/final/."""
    return json.loads((P/(name+'.json')).read_text())
def save(fig,name):
    """Save a figure as both PDF and PNG, then close it."""
    fig.savefig(F/(name+'.pdf'),bbox_inches='tight');fig.savefig(F/(name+'.png'),dpi=180,bbox_inches='tight');plt.close(fig)

def main():
    """Draw all figures used in the report and slides."""
    F.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.dpi':120})
    s=read('selection');metrics=read('final_metrics');pred=pd.read_csv(ROOT/'experiments/final/test_predictions.csv')
    mlp=f"mlp_{s['selected_mlp_variant']}_42";names=['logistic',mlp+'_cal','gru_42_cal'];labels=['Logistic','MLP calibrated','GRU calibrated']
    # Learning curves: train (dashed) vs development (solid) loss per seed; dot = restored checkpoint.
    fig,axs=plt.subplots(1,2,figsize=(10,3.1))
    for ax,base,title in zip(axs,[f"mlp_{s['selected_mlp_variant']}",'gru'],['MLP','GRU']):
        for seed in [42,123,2026]:
            r=read(f'{base}_{seed}');h=pd.DataFrame(r['history'])
            line=ax.plot(h.epoch,h.development_log_loss,label=f'Validation, seed {seed}')[0]
            ax.plot(h.epoch,h.train_log_loss,ls='--',color=line.get_color(),alpha=.65)
            ax.scatter(r['best_epoch'],r['development']['log_loss'],color=line.get_color(),s=22)
        ax.set(title=title,xlabel='Epoch',ylabel='Unweighted log loss');ax.legend(fontsize=7)
    fig.tight_layout();save(fig,'learning_curves')
    fig,axs=plt.subplots(1,3,figsize=(10,3.1))
    # Confusion matrices: raw counts, shaded by the share of each observed class.
    for ax,n,label in zip(axs,names,labels):
        cm=np.array(metrics[n]['confusion']);ax.imshow(cm/cm.sum(1,keepdims=True),vmin=0,vmax=1,cmap='Blues')
        for i in range(3):
            for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]/cm[i].sum()>.6 else 'black')
        ax.set(xticks=range(3),yticks=range(3),xticklabels=['H','D','A'],yticklabels=['H','D','A'],xlabel='Predicted',ylabel='Observed',title=label)
    fig.tight_layout();save(fig,'confusion')
    fig,axs=plt.subplots(1,3,figsize=(10,3.1))
    # Reliability curves: ten equal-width probability bins; bins with <20 matches are skipped.
    for j,(ax,label) in enumerate(zip(axs,['H','D','A'])):
        ax.plot([0,1],[0,1],ls='--',c='gray',lw=1)
        for name,lab in zip(['logistic',mlp,mlp+'_cal'],['Logistic','MLP raw','MLP calibrated']):
            p=pred[name+'_'+label].to_numpy();truth=(pred.target==j).to_numpy();xs=[];ys=[]
            bins=np.minimum((p*10).astype(int),9)
            for b in range(10):
                mask=bins==b
                if mask.sum()>=20:xs.append(p[mask].mean());ys.append(truth[mask].mean())
            ax.plot(xs,ys,'o-',ms=3,label=lab)
        ax.set(title=f'{label}: reliability',xlabel='Mean predicted probability',ylabel='Observed frequency',xlim=(0,1),ylim=(0,1))
    axs[0].legend(fontsize=7);fig.tight_layout();save(fig,'calibration')
    fig,axs=plt.subplots(1,3,figsize=(10,3.1))
    # One-vs-rest ROC curves for each outcome, with AUROC in the legend.
    for j,(ax,label) in enumerate(zip(axs,['H','D','A'])):
        ax.plot([0,1],[0,1],ls='--',c='gray',lw=1)
        for name,lab in zip(names,labels):
            fpr,tpr,_=roc_curve(pred.target==j,pred[name+'_'+label]);ax.plot(fpr,tpr,label=f"{lab}: {metrics[name]['auc'][label]:.3f}")
        ax.set(title=f'{label}: one-vs-rest ROC',xlabel='False-positive rate',ylabel='True-positive rate');ax.legend(fontsize=6.5,loc='lower right')
    fig.tight_layout();save(fig,'roc')
    # Test log loss broken down by season and by league.
    slices=read('slices');fig,axs=plt.subplots(1,2,figsize=(10,3.2))
    for ax,field,title in zip(axs,['season_start','league'],['Test season','Test league']):
        keys=list(slices[field])
        for name,lab in zip(names,labels):ax.plot(keys,[slices[field][k]['metrics'][name]['log_loss'] for k in keys],'o-',label=lab)
        ax.set(xlabel=title,ylabel='Log loss');ax.legend(fontsize=7)
    fig.tight_layout();save(fig,'slices')
    # Grouped permutation importance (development data only).
    importance=read('development_importance');fig,ax=plt.subplots(figsize=(6,2.6))
    ax.barh(list(importance),[v['mean_increase'] for v in importance.values()],xerr=[v['sd'] for v in importance.values()],color='#246b8f')
    ax.axvline(0,c='gray',lw=.8);ax.set(xlabel='Development log-loss increase after group permutation')
    fig.tight_layout();save(fig,'importance')
    # Architecture diagram: boxes and arrows drawn in axes coordinates.
    fig,ax=plt.subplots(figsize=(10,2));ax.axis('off')
    boxes=[(.02,.5,'Prior-date histories\n5 leagues, 20 seasons'),(.29,.75,'260 summary inputs\nMLP: 128 / 64'),(.29,.22,'Two 10-match sequences\nShared GRU: 32 units'),(.59,.5,'Three logits\nH / D / A'),(.82,.5,'Temperature scaling\n2020/21 only')]
    for x,y,t in boxes:ax.text(x,y,t,transform=ax.transAxes,va='center',fontsize=9,bbox=dict(boxstyle='round,pad=.6',fc='#edf4f7',ec='#246b8f'))
    for a,b in [((.22,.5),(.28,.75)),((.22,.5),(.28,.22)),((.51,.75),(.58,.5)),((.52,.22),(.58,.5)),((.72,.5),(.81,.5))]:ax.annotate('',xy=b,xytext=a,xycoords='axes fraction',arrowprops=dict(arrowstyle='->',color='#246b8f'))
    save(fig,'architecture')
if __name__=='__main__':main()
