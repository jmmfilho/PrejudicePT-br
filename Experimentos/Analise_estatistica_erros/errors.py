import numpy as np, pandas as pd, re, glob, json, sys
from scipy.stats import fisher_exact, chi2_contingency

import os
HERE=os.path.dirname(os.path.abspath(__file__))
R=os.path.join(HERE,'..')+os.sep  # pasta Experimentos/
O=os.path.join(HERE,'resultados')+os.sep
os.makedirs(O,exist_ok=True)
DIC=glob.glob(R+'Dicion*/PrejudicePT-br.dic')[0]
cats={}; exact={}; prefix=[]; inside=False
for line in open(DIC,encoding='utf-8'):
    s=line.strip()
    if s=='%': inside=not inside; continue
    if not s: continue
    if inside:
        a,b=s.split(None,1); cats[a]=b.strip(); continue
    parts=s.split('\t'); w=parts[0]; cs=[cats.get(c,c) for c in parts[1:]]
    if w.endswith('*'): continue  # wildcard stems (e.g. 'nov*', 'dem*') over-match common words; use exact entries only
    exact[w.lower()]=cs
EN={'Capacitismo':'Ableism','Gordofobia':'Fatphobia','Int.Religiosa':'Religious intolerance','LGBTFobia':'LGBTQ+ phobia','Misoginia':'Misogyny','Xenofobia':'Xenophobia','Racismo':'Racism','Etarismo':'Ageism','Prec.Politico':'Political prejudice'}
def tag(text):
    found=set(); words=[]
    for tok in re.findall(r'\w+',str(text).lower(),re.UNICODE):
        cs=exact.get(tok)
        if cs is None:
            for p,c in prefix:
                if tok.startswith(p): cs=c; break
        if cs: found.update(cs); words.append(tok)
    return sorted(found), words
summary={}
for ds,f in [('wpp','Datasets/Correto_whatsapp_rotulado_revisado.csv'),('telegram','Datasets/Telegram_Tratado_Rotulado_Revisado_Final.csv')]:
    import os
    if not os.path.exists(O+f'oof_{ds}.csv') or not os.path.exists(O+'summary.json'): continue
    S=json.load(open(O+'summary.json'))[ds]; best=S['best_classical']; best_llm=S['llmset_best_llm']
    df=pd.read_csv(R+f); df['text']=df['text_content_anonymous'].astype(str)
    oof=pd.read_csv(O+f'oof_{ds}.csv')
    df['pred']=oof[best].values; df['y']=df['preconceito']
    tg=df['text'].apply(tag); df['cats']=tg.apply(lambda x:x[0]); df['dicwords']=tg.apply(lambda x:x[1])
    df['explicit']=df['cats'].apply(len)>0
    df['ntok']=df['text'].str.split().apply(len)
    pos=df[df.y==1]; neg=df[df.y==0]
    res={'best_classical':best}
    # recall on prejudiced messages: explicit vs implicit
    for nm,sub in [('explicit',pos[pos.explicit]),('implicit',pos[~pos.explicit])]:
        res[f'pos_{nm}_n']=len(sub); res[f'pos_{nm}_recall']=float((sub.pred==1).mean())
    tab=[[int(((pos.explicit)&(pos.pred==1)).sum()),int(((pos.explicit)&(pos.pred==0)).sum())],[int(((~pos.explicit)&(pos.pred==1)).sum()),int(((~pos.explicit)&(pos.pred==0)).sum())]]
    res['fisher_p_recall_explicit_vs_implicit']=fisher_exact(tab)[1]
    # false positives: non-prejudiced messages with dictionary words
    for nm,sub in [('with_dicwords',neg[neg.explicit]),('without_dicwords',neg[~neg.explicit])]:
        res[f'neg_{nm}_n']=len(sub); res[f'neg_{nm}_fpr']=float((sub.pred==1).mean())
    tab2=[[int(((neg.explicit)&(neg.pred==1)).sum()),int(((neg.explicit)&(neg.pred==0)).sum())],[int(((~neg.explicit)&(neg.pred==1)).sum()),int(((~neg.explicit)&(neg.pred==0)).sum())]]
    res['fisher_p_fpr_dic_vs_nodic']=fisher_exact(tab2)[1]
    # per category recall
    percat={}
    for c in EN:
        sub=pos[pos.cats.apply(lambda x:c in x)]
        if len(sub)>=10: percat[EN[c]]=dict(n=len(sub),recall=round(float((sub.pred==1).mean()),3))
    res['recall_by_category']=percat
    # length
    err=df[df.pred!=df.y]; ok=df[df.pred==df.y]
    res['median_tokens_errors']=float(err.ntok.median()); res['median_tokens_correct']=float(ok.ntok.median())
    from scipy.stats import mannwhitneyu
    res['length_mwu_p']=float(mannwhitneyu(err.ntok,ok.ntok).pvalue)
    # LLM set: overlap of errors classical vs best LLM
    cl=pd.read_csv(O+f'llmset_classical_{ds}.csv').set_index('id')
    files={'wpp':'deepseek/resultados/wpp/arquivo_combinado_role_prompting_wpp.csv','telegram':'deepseek/resultados/telegram/arquivo_combinado_role_prompting_telegram.csv'}
    llm=pd.read_csv(R+'LLMs/'+files[ds]).set_index('id').loc[cl.index,'rotulo_modelo'].astype(int)
    yy=cl['y']; c_ok=cl[best]==yy; l_ok=llm==yy
    res['llmset']=dict(both_correct=int((c_ok&l_ok).sum()),only_classical_correct=int((c_ok&~l_ok).sum()),only_llm_correct=int((~c_ok&l_ok).sum()),both_wrong=int((~c_ok&~l_ok).sum()))
    sub=df.loc[cl.index]
    for nm,mask in [('explicit',sub.explicit.values),('implicit',~sub.explicit.values)]:
        p1=(yy.values==1)&mask
        res['llmset'][f'recall_{nm}_classical']=float((cl[best].values[p1]==1).mean()); res['llmset'][f'recall_{nm}_llm']=float((llm.values[p1]==1).mean())
        n0=(yy.values==0)&mask
        res['llmset'][f'fpr_{nm}_classical']=float((cl[best].values[n0]==1).mean()); res['llmset'][f'fpr_{nm}_llm']=float((llm.values[n0]==1).mean())
        res['llmset'][f'n_pos_{nm}']=int(p1.sum()); res['llmset'][f'n_neg_{nm}']=int(n0.sum())
    summary[ds]=res
    # export error list for manual qualitative coding
    e=df[df.pred!=df.y][['text','y','pred','cats','dicwords','ntok']].copy(); e['error']=np.where(e.y==1,'FN','FP')
    e['cats']=e['cats'].apply(lambda x:', '.join(EN[c] for c in x)); e['dicwords']=e['dicwords'].apply(', '.join)
    e.to_csv(O+f'errors_{ds}.csv',index_label='id')
    m=pd.DataFrame({'id':cl.index,'text':df.loc[cl.index,'text'].values,'y':yy.values,'classical':cl[best].values,'llm_deepseek_role':llm.values})
    m=m[(m.classical!=m.y)|(m.llm_deepseek_role!=m.y)]; m.to_csv(O+f'errors_llmset_{ds}.csv',index=False)
json.dump(summary,open(O+'errors_summary.json','w'),indent=1,default=float)
print(json.dumps(summary,indent=1,default=float))
