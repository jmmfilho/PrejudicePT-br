import numpy as np, pandas as pd, glob, re, json, itertools
from scipy import stats
from scipy.stats import friedmanchisquare, binomtest
import scikit_posthocs as sp
from sklearn.metrics import f1_score, precision_score, recall_score

import os
HERE=os.path.dirname(os.path.abspath(__file__))
R=os.path.join(HERE,'..')+os.sep  # pasta Experimentos/
O=os.path.join(HERE,'resultados')+os.sep
os.makedirs(O,exist_ok=True)
out={}
def holm(p):
    p=np.asarray(p); o=np.argsort(p); m=len(p); adj=np.empty(m); run=0
    for r,i in enumerate(o): run=max(run,min(1,(m-r)*p[i])); adj[i]=run
    return adj
def nb_ttest(a,b,ntr=2400,nte=600):
    d=np.asarray(a)-np.asarray(b); k=len(d); var=np.var(d,ddof=1)
    t=d.mean()/np.sqrt((1/k+nte/ntr)*var) if var>0 else np.inf
    return t, 2*stats.t.sf(abs(t),k-1)
BERTNAME={'FpOliveira':'TupiBERTBase (fine-tuned)','ruanchaves':'HateBR BERT (fine-tuned)','melll_uff':'BERTweetBR (fine-tuned)'}
for ds,dsdir in [('wpp','WhatsApp'),('telegram','Telegram')]:
    cv=pd.read_csv(O+f'cv_folds_{ds}.csv')
    piv=cv.pivot(index='fold',columns='config',values='f1')
    for key,nm in BERTNAME.items():
        f=pd.read_csv(R+f'Bert/{dsdir}/resultados/resultados_folds_{key}_Sempre_processamento.csv')
        piv[nm]=f.sort_values('fold')['f1'].values
    means=piv.mean().sort_values(ascending=False)
    fr=friedmanchisquare(*[piv[c] for c in piv.columns])
    nem=sp.posthoc_nemenyi_friedman(piv)
    ranks=piv.rank(axis=1,ascending=False).mean().sort_values()
    k=piv.shape[1]; N=piv.shape[0]
    q={2:1.960,3:2.343,4:2.569,5:2.728,6:2.850,7:2.949,8:3.031,9:3.102,10:3.164}[k]
    CD=q*np.sqrt(k*(k+1)/(6*N))
    # corrected resampled t-test: best model vs every other
    best=means.index[0]; rows=[]
    for c in means.index[1:]:
        t,p=nb_ttest(piv[best],piv[c]); rows.append((c,piv[best].mean()-piv[c].mean(),t,p))
    adj=holm([r[3] for r in rows])
    # best classical vs best fine-tuned bert explicitly
    cls=[c for c in piv.columns if 'fine-tuned' not in c]; brt=[c for c in piv.columns if 'fine-tuned' in c]
    bc=piv[cls].mean().idxmax(); bb=piv[brt].mean().idxmax(); t,p=nb_ttest(piv[bb],piv[bc])
    out[ds]=dict(means=means.round(4).to_dict(), std=piv.std(ddof=1).round(4).to_dict(), friedman=dict(chi2=fr.statistic,p=fr.pvalue),
                 avg_rank=ranks.round(2).to_dict(), CD=CD, best=best,
                 best_vs_others=[dict(other=c,diff=round(d,4),t=round(t_,3),p=round(p_,4),p_holm=round(a,4)) for (c,d,t_,p_),a in zip(rows,adj)],
                 best_classical=bc, best_bert=bb, bert_vs_classical=dict(diff=piv[bb].mean()-piv[bc].mean(),t=t,p=p),
                 nemenyi_best_classical_vs_best_bert=float(nem.loc[bc,bb]))
    piv.to_csv(O+f'cv_f1_matrix_{ds}.csv'); nem.to_csv(O+f'nemenyi_{ds}.csv')

# ---------- LLM test set: McNemar
gold={'wpp':pd.read_csv(R+'Datasets/Correto_whatsapp_rotulado_revisado.csv')['preconceito'],
      'telegram':pd.read_csv(R+'Datasets/Telegram_Tratado_Rotulado_Revisado_Final.csv')['preconceito']}
LLMF={'wpp':{'GPT-4o-mini zero-shot':'ChatGpt/resultados/wpp/arquivo_combinado_zeroShot_wpp.csv',
             'GPT-4o-mini few-shot':'ChatGpt/resultados/wpp/arquivo_combinado_fewShot_wpp.csv',
             'GPT-4o-mini role':'ChatGpt/resultados/wpp/arquivo_combinado_role_prompting_wpp.csv',
             'GPT-4o-mini dictionary':'ChatGpt/resultados/wpp/arquivo_combinado_role_prompting_dic_wpp.csv',
             'Gemini zero-shot':'Gemini/resultados/wpp/arquivo_combinado_zeroShot_wpp.csv',
             'Gemini role':'Gemini/resultados/wpp/arquivo_combinado_role_prompting_wpp.csv',
             'Gemini dictionary':'Gemini/resultados/wpp/arquivo_combinado_role_prompting_dic_wpp.csv',
             'DeepSeek zero-shot':'deepseek/resultados/wpp/arquivo_combinado_zeroShot_wpp.csv',
             'DeepSeek few-shot':'deepseek/resultados/wpp/arquivo_combinado_fewShot_wpp.csv',
             'DeepSeek role':'deepseek/resultados/wpp/arquivo_combinado_role_prompting_wpp.csv',
             'DeepSeek dictionary':'deepseek/resultados/wpp/arquivo_combinado_dicionario_wpp.csv'},
      'telegram':{'GPT-4o-mini zero-shot':'ChatGpt/resultados/telegram/arquivo_combinado_zeroShot_telegram.csv',
             'GPT-4o-mini few-shot':'ChatGpt/resultados/telegram/arquivo_combinado_few_shot_telegram.csv',
             'GPT-4o-mini role':'ChatGpt/resultados/telegram/arquivo_combinado_role_prompting_telegram.csv',
             'GPT-4o-mini dictionary':'ChatGpt/resultados/telegram/arquivo_combinado_role_prompting_dicionario_telegram.csv',
             'Gemini zero-shot':'Gemini/resultados/telegram/arquivo_combinado_zeroShot_telegram.csv',
             'Gemini few-shot':'Gemini/resultados/telegram/arquivo_combinado_fewShot_telegram.csv',
             'Gemini role':'Gemini/resultados/telegram/arquivo_combinado_role_prompting_telegram.csv',
             'Gemini dictionary':'Gemini/resultados/telegram/arquivo_combinado_role_prompting_dicionario_telegram.csv',
             'DeepSeek zero-shot':'deepseek/resultados/telegram/arquivo_combinado_zeroShot_telegram.csv',
             'DeepSeek few-shot':'deepseek/resultados/telegram/arquivo_combinado_fewShot_telegram.csv',
             'DeepSeek role':'deepseek/resultados/telegram/arquivo_combinado_role_prompting_telegram.csv',
             'DeepSeek dictionary':'deepseek/resultados/telegram/arquivo_combinado_dicionario_telegram.csv'}}
def mcnemar(y,a,b):
    ca=(a==y); cb=(b==y); n01=int((ca&~cb).sum()); n10=int((~ca&cb).sum())
    p=binomtest(min(n01,n10),n01+n10,0.5).pvalue if n01+n10>0 else 1.0
    return n01,n10,p
def boot_ci(y,p,B=2000,seed=0):
    rng=np.random.default_rng(seed); n=len(y); v=[]
    for _ in range(B):
        i=rng.integers(0,n,n); v.append(f1_score(y[i],p[i]))
    return np.percentile(v,[2.5,97.5])
for ds in ['wpp','telegram']:
    cl=pd.read_csv(O+f'llmset_classical_{ds}.csv').set_index('id')
    ids=cl.index.values; y=cl['y'].values
    preds={c:cl[c].values for c in cl.columns if c!='y'}
    for nm,f in LLMF[ds].items():
        x=pd.read_csv(R+'LLMs/'+f).set_index('id').loc[ids,'rotulo_modelo']
        x=pd.to_numeric(x,errors='coerce')
        preds[nm]=x.values
    res=[]
    for nm,p in preds.items():
        ok=~np.isnan(p.astype(float)); pp=p[ok].astype(int); yy=y[ok]
        lo,hi=boot_ci(yy,pp)
        res.append(dict(model=nm,n=int(ok.sum()),f1=f1_score(yy,pp),precision=precision_score(yy,pp),recall=recall_score(yy,pp),
                        fp=int(((pp==1)&(yy==0)).sum()),fn=int(((pp==0)&(yy==1)).sum()),ci_lo=lo,ci_hi=hi))
    res=pd.DataFrame(res).sort_values('f1',ascending=False); res.to_csv(O+f'llmset_scores_{ds}.csv',index=False)
    # comparisons
    cls_best=out[ds]['best_classical']
    llm_names=[n for n in LLMF[ds]]
    best_llm=res[res.model.isin(llm_names)].iloc[0]['model']
    comps=[]
    fam1=[(cls_best,n) for n in llm_names]                          # classical vs every LLM config
    fam2=[(f'{m} few-shot',f'{m} {s}') for m in ['GPT-4o-mini','Gemini','DeepSeek'] for s in ['zero-shot','role','dictionary'] if f'{m} few-shot' in preds]
    for fam,pairs in [('classical_vs_llm',fam1),('fewshot',fam2)]:
        ps=[];rows=[]
        for a,b in pairs:
            pa=preds[a].astype(float); pb=preds[b].astype(float); ok=~np.isnan(pa)&~np.isnan(pb)
            n01,n10,p=mcnemar(y[ok],pa[ok].astype(int),pb[ok].astype(int))
            rows.append(dict(family=fam,a=a,b=b,n=int(ok.sum()),f1_a=f1_score(y[ok],pa[ok].astype(int)),f1_b=f1_score(y[ok],pb[ok].astype(int)),
                             a_right_b_wrong=n01,a_wrong_b_right=n10,p=p)); ps.append(p)
        for r,a in zip(rows,holm(ps)): r['p_holm']=a
        comps+=rows
    pd.DataFrame(comps).to_csv(O+f'mcnemar_{ds}.csv',index=False)
    out[ds]['llmset_best_llm']=best_llm
json.dump(out,open(O+'summary.json','w'),indent=1,default=float)
for ds in out:
    print('=====',ds); print(json.dumps({k:v for k,v in out[ds].items()},indent=1,default=float))
    print(pd.read_csv(O+f'llmset_scores_{ds}.csv').round(3).to_string())
    print(pd.read_csv(O+f'mcnemar_{ds}.csv').round(4).to_string())
