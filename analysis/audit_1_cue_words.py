import pandas as pd, re, sys
P=sys.argv[1]
d=pd.read_csv(P+'/dataset.csv')
print(d.shape); print(d.groupby(['label_name','source']).size())
for c in ['headline','text','evidence']:
    d[c]=d[c].fillna('')
print('\nempty fields:', {c:(d[c]=='').groupby(d.label_name).sum().to_dict() for c in ['headline','text','evidence']})
# verdict words
words=['মিথ্যা','ভুয়া','ভুয়া','গুজব','বিভ্রান্তিকর','সত্য নয়','সত্য নয়','রিউমর স্ক্যানার','ডিসমিসল্যাব','ফ্যাক্টচেক','ফ্যাক্ট-চেক','যাচাই','ফেসবুক','প্রচারিত','দাবি','ভিডিও','ছবিটি','অনুসন্ধানে','প্রতিবেদন','বাসস','প্রথম আলো']
for f in ['headline','text','evidence']:
    print(f'\n== {f}: % rows containing word (Fake / Real)')
    for w in words:
        r=d.groupby('label_name')[f].apply(lambda s: s.str.contains(w,regex=False).mean()*100).round(1)
        print(f'  {w:22s} {r.get("Fake",0):6.1f} {r.get("Real",0):6.1f}')
print('\nexamples:')
for lab in ['Fake','Real']:
    for _,r in d[d.label_name==lab].sample(3,random_state=1).iterrows():
        print('---',lab,r.source,'\nH:',r.headline[:150],'\nT:',r.text[:250],'\nE:',r.evidence[:250])
print('\ndate ranges:'); print(d.groupby('source').date.agg(['min','max','count']))
