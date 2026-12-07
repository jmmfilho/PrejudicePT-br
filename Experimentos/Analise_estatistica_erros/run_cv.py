import os
HERE=os.path.dirname(os.path.abspath(__file__))
R=os.path.join(HERE,'..')+os.sep  # pasta Experimentos/
O=os.path.join(HERE,'resultados')+os.sep
os.makedirs(O,exist_ok=True)
"""Paired 5-fold CV (StratifiedKFold shuffle rs=42, same folds as the fine-tuned BERT runs)
for the best classical configurations; also out-of-fold predictions, and predictions on the LLM test set."""
import sys, re, string, time, json
import numpy as np, pandas as pd, emoji
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import f1_score, precision_score, recall_score


DIC=[p for p in __import__('glob').glob(R+'Dicion*/PrejudicePT-br.dic')][0]
ds=sys.argv[1]
files={'wpp':'Datasets/Correto_whatsapp_rotulado_revisado.csv','telegram':'Datasets/Telegram_Tratado_Rotulado_Revisado_Final.csv'}
df=pd.read_csv(R+files[ds]); df['text_content_anonymous']=df['text_content_anonymous'].astype(str)
y=df['preconceito'].astype(int).values

# --- same text normalisation as the original notebooks (no preprocessing variant)
emojis_list=[k for k,v in emoji.EMOJI_DATA.items() if 'pt' in v]
emo=set(emojis_list); punct=set(string.punctuation); ep=emo|punct
def proc(text):
    for c in set(text):
        if c in ep: text=text.replace(c,' '+c+' ')
    return text.replace('  ',' ')
texts=[proc(t.lower()) for t in df['text_content_anonymous']]

# --- dictionary word-count features (exact token match, as in the original code)
lex={}; inside=False
for line in open(DIC,encoding='utf-8'):
    line=line.strip()
    if line=='%': inside=not inside; continue
    if inside or not line: continue
    parts=line.split('\t'); lex[parts[0]]=parts[1:]
words=list(lex.keys()); widx={w:i for i,w in enumerate(words)}
rows=[];cols=[];vals=[]
for i,t in enumerate(df['text_content_anonymous']):
    for tok in re.findall(r'\w+',t,re.UNICODE):
        tok=tok.lower()
        if tok in widx: rows.append(i);cols.append(widx[tok]);vals.append(1)
Xdic=csr_matrix((vals,(rows,cols)),shape=(len(df),len(words)))
Xdic.sum_duplicates()

def vec(kind,ng):
    return TfidfVectorizer(ngram_range=ng) if kind=='tfidf' else CountVectorizer(binary=True,ngram_range=ng)
CONF={
 'wpp':[
  ('BoW uni (LR)','bow',(1,1),False,lambda:LogisticRegression(max_iter=1000)),
  ('TF-IDF uni+bi (GB)','tfidf',(1,2),False,lambda:GradientBoostingClassifier(n_estimators=200,random_state=42)),
  ('BoW uni+bi + Dic842 (LR)','bow',(1,2),True,lambda:LogisticRegression(max_iter=1000)),
  ('TF-IDF uni + Dic842 (SGD)','tfidf',(1,1),True,lambda:SGDClassifier(random_state=42)),
  ('Dic842 only (LinearSVC)',None,None,True,lambda:LinearSVC(dual=False)),
 ],
 'telegram':[
  ('BoW uni (GB)','bow',(1,1),False,lambda:GradientBoostingClassifier(n_estimators=200,random_state=42)),
  ('TF-IDF uni+bi (GB)','tfidf',(1,2),False,lambda:GradientBoostingClassifier(n_estimators=200,random_state=42)),
  ('BoW uni + Dic842 (GB)','bow',(1,1),True,lambda:GradientBoostingClassifier(n_estimators=200,random_state=42)),
  ('TF-IDF uni + Dic842 (SGD)','tfidf',(1,1),True,lambda:SGDClassifier(random_state=42)),
  ('Dic842 only (MNB)',None,None,True,lambda:MultinomialNB()),
 ]}[ds]

def build(kind,ng,usedic,tr,te):
    mats_tr=[];mats_te=[]
    if kind:
        v=vec(kind,ng); mats_tr.append(v.fit_transform([texts[i] for i in tr])); mats_te.append(v.transform([texts[i] for i in te]))
    if usedic: mats_tr.append(Xdic[tr]); mats_te.append(Xdic[te])
    return hstack(mats_tr).tocsr(), hstack(mats_te).tocsr()

skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
folds=list(skf.split(df['text_content_anonymous'],y))
fold_rows=[]; oof={}
llm_ids=pd.read_csv(R+f'LLMs/deepseek/resultados/{ds}/arquivo_combinado_role_prompting_{ds}.csv')['id'].values
rest=np.setdiff1d(np.arange(len(df)),llm_ids)
llm_pred={}
for name,kind,ng,usedic,mk in CONF:
    t0=time.time(); pred=np.full(len(df),-1)
    for k,(tr,te) in enumerate(folds,1):
        Xtr,Xte=build(kind,ng,usedic,tr,te); m=mk().fit(Xtr,y[tr]); p=m.predict(Xte); pred[te]=p
        fold_rows.append(dict(dataset=ds,config=name,fold=k,f1=f1_score(y[te],p),precision=precision_score(y[te],p),recall=recall_score(y[te],p)))
    oof[name]=pred
    # LLM protocol: train on the 2400 messages outside the LLM test set, predict the 600
    Xtr,Xte=build(kind,ng,usedic,rest,llm_ids); m=mk().fit(Xtr,y[rest]); llm_pred[name]=m.predict(Xte)
    print(ds,name,'CV F1=%.3f'%np.mean([r['f1'] for r in fold_rows if r['config']==name]),'| LLM-set F1=%.3f'%f1_score(y[llm_ids],llm_pred[name]),'| %.0fs'%(time.time()-t0),flush=True)
pd.DataFrame(fold_rows).to_csv(O+f'cv_folds_{ds}.csv',index=False)
o=pd.DataFrame(oof); o.insert(0,'y',y); o.insert(0,'id',np.arange(len(df))); o.to_csv(O+f'oof_{ds}.csv',index=False)
l=pd.DataFrame(llm_pred); l.insert(0,'y',y[llm_ids]); l.insert(0,'id',llm_ids); l.to_csv(O+f'llmset_classical_{ds}.csv',index=False)
