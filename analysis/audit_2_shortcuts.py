import pandas as pd, numpy as np, re, sys, hashlib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import cosine_similarity
from PIL import Image
P=Path(sys.argv[1]); ROOT=P.parent.parent
tr,va,te=[pd.read_csv(P/f'{s}.csv').fillna('') for s in ['train','val','test']]
for d in (tr,va,te): d['claim']=d.headline+' । '+d.text
TOK=r"[ঀ-৿]+"
def run(col, tr=tr, te=te, analyzer='word', ngr=(1,2), max_feat=None):
    v=TfidfVectorizer(analyzer=analyzer, ngram_range=ngr, token_pattern=TOK if analyzer=='word' else None, sublinear_tf=True, max_features=max_feat)
    m=make_pipeline(v, LogisticRegression(max_iter=2000)); m.fit(tr[col],tr.label)
    return f1_score(te.label,m.predict(te[col]),average='macro'), m
print('=== Macro-F1 of TF-IDF+LR using only ... (test set)')
for col in ['headline','text','evidence','claim']:
    print(f'  {col:10s} {run(col)[0]:.3f}')
for d in (tr,te):
    d['ev3']=d.evidence.str.split().str[:3].str.join(' ')
    d['hl_last']=d.headline.str.split().str[-1:].str.join(' ')
print(f'  first 3 words of evidence  {run("ev3")[0]:.3f}')
print(f'  last word of headline      {run("hl_last")[0]:.3f}')
# style-only features
def style(d):
    h=d.headline
    return np.c_[h.str.len(), h.str.split().str.len(), h.str.count(','), h.str.contains('[‘’"“”]').astype(int),
                 d.text.str.len(), d.text.str.count('।'), d.evidence.str.len(), d.text.str.count('[0-9০-৯]')]
m=LogisticRegression(max_iter=5000).fit(style(tr),tr.label)
print(f'  8 style numbers (no words) {f1_score(te.label,m.predict(style(te)),average="macro"):.3f}')
# keyword rule
rule=(~te.claim.str.contains('ভিডিও|ফেসবুক|ছবি|দাবি')).astype(int)
print(f'  1-line rule: has ভিডিও/ফেসবুক/ছবি/দাবি => fake   {f1_score(te.label,rule,average="macro"):.3f}')
ev_rule=(~te.evidence.str.contains('জানা যায়|অনুসন্ধান|প্রচারিত|প্রকৃতপক্ষে')).astype(int)
print(f'  1-line rule on evidence (জানা যায়/অনুসন্ধান/প্রচারিত/প্রকৃতপক্ষে) {f1_score(te.label,ev_rule,average="macro"):.3f}')
# source id
v=TfidfVectorizer(token_pattern=TOK,ngram_range=(1,2),sublinear_tf=True); m=make_pipeline(v,LogisticRegression(max_iter=2000)).fit(tr.claim,tr.source)
print(f'\n6-way SOURCE prediction from claim text: acc={(m.predict(te.claim)==te.source).mean():.3f}')
# top features
f,m=run('claim'); vec=m[0]; lr=m[1]; names=np.array(vec.get_feature_names_out()); c=lr.coef_[0]
print('top FAKE cues:', ', '.join(names[np.argsort(c)[:20]]))
print('top REAL cues:', ', '.join(names[np.argsort(c)[-20:]]))
# leave-source-pair-out with TF-IDF claim
al=pd.concat([tr,va,te]); al['claim']=al.headline+' । '+al.text
print('\n=== Leave-sources-out (TF-IDF claim) train on rest, test on held-out fake src + real src')
for fs in ['dismislab','rumorscanner']:
    for rs in ['dhakapost','prothomalo','dailystar_bangla']:
        tst=al[al.source.isin([fs,rs])]; trn=al[~al.source.isin([fs,rs])]
        if trn.label.nunique()<2: continue
        print(f'  held-out {fs}+{rs}: {run("claim",trn,tst)[0]:.3f}  (n={len(tst)})')
# near duplicates across splits
v=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5)).fit(al.claim)
S=cosine_similarity(v.transform(te.claim),v.transform(tr.claim)).max(1)
print(f'\nTest items with near-duplicate in train (cos>0.8): {(S>0.8).sum()}, >0.9: {(S>0.9).sum()}')
Se=cosine_similarity(v.transform(te.evidence),v.transform(tr.evidence)).max(1)
print(f'Test evidence near-dup in train (cos>0.8): {(Se>0.8).sum()}')
# images
rows=[]
for d,s in ((tr,'train'),(va,'val'),(te,'test')):
    for _,r in d.iterrows():
        p=ROOT/'data'/r.image_path if not (ROOT/r.image_path).exists() else ROOT/r.image_path
        try:
            im=Image.open(p); w,h=im.size; md5=hashlib.md5(p.read_bytes()).hexdigest()
        except Exception as e: w=h=0; md5='ERR'
        rows.append((s,r.label,w,h,md5))
I=pd.DataFrame(rows,columns=['split','label','w','h','md5'])
print('\nimage size by label:'); print(I.groupby('label')[['w','h']].describe().T.round(0).loc[[('w','mean'),('w','50%'),('h','mean'),('h','50%')]])
print('broken images:',(I.md5=='ERR').sum(),' duplicate image files:',I.md5.duplicated().sum(),
      ' dup across splits:', I.groupby('md5').split.nunique().gt(1).sum())
X=np.c_[I.w,I.h,I.w/I.h.clip(1)]; trm=I.split=='train'; tem=I.split=='test'
from sklearn.ensemble import RandomForestClassifier
m=RandomForestClassifier(300,random_state=0).fit(X[trm],I.label[trm])
print(f'Fake/real from image WIDTH/HEIGHT only (RF): F1={f1_score(I.label[tem],m.predict(X[tem]),average="macro"):.3f}')
