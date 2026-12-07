import pandas as pd, numpy as np, re, sys, json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, confusion_matrix
P=Path(sys.argv[1])
al=pd.concat([pd.read_csv(P/f'{s}.csv').fillna('').assign(split=s) for s in ['train','val','test']])
al['claim']=al.headline+' । '+al.text
TOK=r"[ঀ-৿]+"
def fit(trn,col): return make_pipeline(TfidfVectorizer(token_pattern=TOK,ngram_range=(1,2),sublinear_tf=True),LogisticRegression(max_iter=2000)).fit(trn[col],trn.label)
trn=al[~al.source.isin(['rumorscanner','dhakapost'])]; tst=al[al.source.isin(['rumorscanner','dhakapost'])]
m=fit(trn,'claim'); print('held-out rumorscanner+dhakapost confusion [rows true fake,real]:\n',confusion_matrix(tst.label,m.predict(tst.claim)))
print('train composition:',trn.groupby('source').size().to_dict())
# quotes in fake raw claim
raw=[json.loads(l) for l in open(P.parent/'raw'/'fake_raw.jsonl')]
q=re.compile(r"[‘“\"']([^’”\"']{15,})[’”\"']")
has=[bool(q.search(r.get('raw_claim_text') or '')) for r in raw]
print(f'\nfake raw records: {len(raw)}, with a quoted claim (>=15 chars): {sum(has)} ({np.mean(has)*100:.0f}%)')
print('raw keys:',list(raw[0].keys()))
# symmetric masking
MASK=[r'[০-৯0-9]+', r'(শনি|রবি|সোম|মঙ্গল|বুধ|বৃহস্পতি|শুক্র)বার', r'(জানুয়ারি|ফেব্রুয়ারি|মার্চ|এপ্রিল|মে|জুন|জুলাই|আগস্ট|সেপ্টেম্বর|অক্টোবর|নভেম্বর|ডিসেম্বর)',
      r'ভিডিও\S*', r'ছবি\S*', r'ফেসবুক\S*', r'দাবি\S*', r'এআই', r'ছড়িয়ে\S*', r'ভাইরাল\S*', r'পোস্ট\S*', r'ফটোকার্ড\S*', r'আজ', r'গত']
def mask(s):
    for p in MASK: s=re.sub(p,' ',s)
    return re.sub(r'\s+',' ',s)
al['claim_m']=al.claim.map(mask)
tr,te=al[al.split=='train'],al[al.split=='test']
print(f"\nrandom split  claim F1 = {f1_score(te.label,fit(tr,'claim').predict(te.claim),average='macro'):.3f}  -> masked = {f1_score(te.label,fit(tr,'claim_m').predict(te.claim_m),average='macro'):.3f}")

# the held-out Rumor Scanner runs train on only 178 fakes, so repeat every held-out pair with and without class weights
print('\nheld-out source pairs: macro-F1 and unseen fakes called real, unweighted vs balanced class weights')
for fs in ['dismislab','rumorscanner']:
    for rs in ['dhakapost','prothomalo','dailystar_bangla']:
        trn=al[~al.source.isin([fs,rs])]; tst=al[al.source.isin([fs,rs])]
        row=[f'{fs}+{rs}', f'train fake/real {(trn.label==0).sum()}/{(trn.label==1).sum()}']
        for cw in (None,'balanced'):
            m=make_pipeline(TfidfVectorizer(token_pattern=TOK,ngram_range=(1,2),sublinear_tf=True),LogisticRegression(max_iter=2000,class_weight=cw)).fit(trn.claim,trn.label)
            p=m.predict(tst.claim)
            row.append(f'{cw or "unweighted"}: F1 {f1_score(tst.label,p,average="macro"):.3f}, {((tst.label==0)&(p==1)).sum()}/{(tst.label==0).sum()}')
        print(' | '.join(row))
