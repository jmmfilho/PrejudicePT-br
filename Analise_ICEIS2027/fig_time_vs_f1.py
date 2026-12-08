import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':8.5,'axes.edgecolor':'#9c9c9c','axes.linewidth':0.6})
C={'Classical ML':('#257de0','o'),'Pre-trained LM (frozen)':('#f47230','s'),'LLM (no training)':('#00b894','^')}
D={'PrejudiceWhatsApp.Br':[
 ('Classical ML','TF-IDF uni + words (SGD)',312.8,0.876,(-95,10)),
 ('Classical ML','TF-IDF bigram (GB)',944.0,0.868,(14,2)),
 ('Classical ML','Words only (LinearSVC)',34.71,0.812,(6,-3)),
 ('Classical ML','Categories only (GB)',5.7,0.733,(6,-3)),
 ('Pre-trained LM (frozen)','TupiBERTBase + words (LR)',971.0,0.880,(10,10)),
 ('Pre-trained LM (frozen)','TupiBERTBase (LR)',1359.3,0.855,(8,-3)),
 ('LLM (no training)','DeepSeek-V3.2 (role)',167.0,0.853,(-92,6)),
 ('LLM (no training)','GPT-4o-mini (role)',339.6,0.838,(7,-4)),
],'PrejudiceTelegram.Br':[
 ('Classical ML','BoW unigram (GB)',313.0,0.860,(-95,10)),
 ('Classical ML','BoW trigram + categories (GB)',2134.6,0.857,(-60,14)),
 ('Classical ML','Words only (MNB)',24.8,0.713,(6,-3)),
 ('Classical ML','Categories only (RF)',5.8,0.640,(6,-3)),
 ('Pre-trained LM (frozen)','HateBR + categories (LR)',777.0,0.810,(-70,-32)),
 ('Pre-trained LM (frozen)','HateBR + words (GB)',1114.6,0.812,(-10,16)),
 ('Pre-trained LM (frozen)','HateBR (LR)',4555.4,0.807,(-20,-16)),
 ('LLM (no training)','DeepSeek-V3.2 (role)',164.4,0.821,(-100,6)),
 ('LLM (no training)','GPT-4o-mini (role)',411.0,0.808,(-75,-18)),
]}
fig,axs=plt.subplots(1,2,figsize=(7.0,3.5),sharey=True)
for ax,(ds,pts) in zip(axs,D.items()):
    for fam,lab,t,f,off in pts:
        col,mk=C[fam]
        ax.scatter(t,f,s=34,color=col,marker=mk,edgecolor='white',linewidth=1.0,zorder=3)
        ax.annotate(lab,(t,f),xytext=off,textcoords='offset points',fontsize=6.6,color='#333333',arrowprops=dict(arrowstyle='-',color='#9c9c9c',lw=0.5,shrinkA=0,shrinkB=3) if max(abs(off[0]),abs(off[1]))>12 else None)
    ax.set_xscale('log'); ax.set_xlim(3,9000); ax.set_ylim(0.62,0.90)
    ax.set_title(ds,fontsize=9); ax.set_xlabel('Time (s, log scale)')
    ax.grid(True,color='#e6e6e6',linewidth=0.5,zorder=0); ax.tick_params(length=2,colors='#555555')
    for sp in ['top','right']: ax.spines[sp].set_visible(False)
axs[0].set_ylabel('F1-score')
h=[plt.Line2D([],[],marker=m,color=c,linestyle='',markersize=6,label=k) for k,(c,m) in C.items()]
fig.legend(handles=h,loc='lower center',ncol=3,frameon=False,fontsize=7.5,bbox_to_anchor=(0.5,-0.01))
fig.tight_layout(rect=(0,0.06,1,1))
import os
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'resultados')
fig.savefig(os.path.join(out,'time_vs_f1.pdf')); fig.savefig(os.path.join(out,'time_vs_f1.png'),dpi=200)
