"""Export scientific figures from verified summaries; no model inference."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);args=p.parse_args()
    output=args.root/'analysis'
    with (output/'summary_by_rate.csv').open(newline='') as handle:rows=list(csv.DictReader(handle))
    colors={'none':'#444444','symspell':'#0072B2','qwen':'#D55E00'}
    labels={'none':'No correction','symspell':'SymSpell','qwen':'Qwen3-4B correction'}
    models=[('bertweet','BERTweet'),('qwen17','Qwen3-1.7B'),('qwen4','Qwen3-4B')]
    settings=[('isarc','response','iSarcasmEval'),('csc','response','CSC: response only'),('csc','context','CSC: response + context')]
    fig,axes=plt.subplots(3,3,figsize=(12,9),sharex=True,sharey=True)
    for i,(dataset,context,title) in enumerate(settings):
        for j,(model,model_title) in enumerate(models):
            ax=axes[i,j]
            for correction in colors:
                values=sorted([r for r in rows if r['dataset']==dataset and r['context']==context and
                               r['model']==model and r['correction']==correction and r['split']=='test' and r['unadapted']=='False'],
                              key=lambda r:int(r['nominal_rate']))
                if len(values)!=4:raise ValueError('Incomplete figure data')
                ax.errorbar([int(r['nominal_rate']) for r in values],[float(r['macro_f1_mean']) for r in values],
                            yerr=[float(r['macro_f1_std']) for r in values],color=colors[correction],label=labels[correction],
                            marker='o',capsize=3,linewidth=1.6,markersize=4)
            ax.set_title(model_title if i==0 else '')
            if j==0:ax.set_ylabel(title+'\nMacro-F1')
            if i==2:ax.set_xlabel('Nominal typo rate (%)')
            ax.set_xticks([0,5,10,20]);ax.grid(alpha=.2);ax.set_ylim(.3,.95)
    handles,legend_labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,legend_labels,loc='upper center',ncol=3,bbox_to_anchor=(.5,1.025),frameon=False)
    fig.suptitle('Clean-trained classifiers under spelling noise',y=1.055,fontsize=15)
    fig.text(.5,-.01,'Points: mean over 3 training seeds; bars: sample SD. Noisy rates average the 4 typo operations within each seed.',ha='center',fontsize=9)
    fig.tight_layout()
    for suffix in ['png','svg']:fig.savefig(output/f'robustness_by_rate.{suffix}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    print('FIGURES_SAVED',output,flush=True)


if __name__=='__main__':main()
