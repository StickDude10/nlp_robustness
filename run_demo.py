#!/usr/bin/env python3
"""Reproducible multilingual sentiment robustness demonstration.
Run: python run_demo.py --data_dir ./data --output_dir ./outputs
Requires: pandas, scikit-learn, numpy, regex, Unidecode, matplotlib
"""
import argparse, os, re, json, unicodedata, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import regex as reg
from unidecode import unidecode
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

SEED=42

def load_data(d):
    d=Path(d)
    # English TweetEval
    eng={}
    for split, short in [('train','train'),('val','val'),('test','test')]:
        x=(d/f'{short}_text.txt').read_text(encoding='utf-8').splitlines()
        y=(d/f'{short}_labels.txt').read_text(encoding='utf-8').splitlines()
        eng[split]=pd.DataFrame({'text':x,'label':[{'0':'negative','1':'neutral','2':'positive'}[str(v)] for v in y]})
    hin={s:pd.read_csv(d/f'HindiMD_{f}.csv').rename(columns={'tweet':'text'})[['text','label']] for s,f in [('train','train'),('val','dev'),('test','test')]}
    mar={s:pd.read_csv(d/f'tweets-{f}.csv').rename(columns={'tweet':'text'})[['text','label']] for s,f in [('train','train'),('val','valid'),('test','test')]}
    mar_map={-1:'negative',0:'neutral',1:'positive'}
    for frame in mar.values(): frame['label']=frame.label.map(mar_map)
    return {'English':eng,'Hindi':hin,'Marathi':mar}

def norm(s):
    return re.sub(r'\s+',' ',unicodedata.normalize('NFC',str(s))).strip()

def clean_splits(splits):
    """Test > validation > train. Drop empty; drop conflicting exact-text groups; dedupe."""
    prepared={}
    conflicts={}
    for split,df in splits.items():
        x=df.copy(); x['text']=x.text.fillna('').map(norm); x=x[x.text.ne('')]
        counts=x.groupby('text').label.nunique()
        bad=set(counts[counts>1].index)
        conflicts[split]=len(bad)
        x=x[~x.text.isin(bad)].drop_duplicates('text',keep='first').reset_index(drop=True)
        prepared[split]=x
    # Cross-split priority, remove lower-priority occurrence
    test=set(prepared['test'].text)
    val=set(prepared['val'].text)-test
    prepared['val']=prepared['val'][~prepared['val'].text.isin(test)].reset_index(drop=True)
    protected=test|set(prepared['val'].text)
    prepared['train']=prepared['train'][~prepared['train'].text.isin(protected)].reset_index(drop=True)
    return prepared, conflicts

def perturb(text, kind, severity, language, rng):
    words=text.split()
    if not words: return text
    if kind=='romanization':
        # Automatic transliteration proxy; deterministic per token, leave non-Indic/ASCII tokens unchanged.
        eligible=[i for i,w in enumerate(words) if reg.search(r'\p{Devanagari}',w)]
        frac=0.35 if severity==1 else 1.0
        n=max(1,int(np.ceil(len(eligible)*frac))) if eligible else 0
        chosen=set(rng.sample(eligible,min(n,len(eligible))))
        return ' '.join(unidecode(w) if i in chosen else w for i,w in enumerate(words))
    if kind=='spelling':
        # Delete one grapheme from selected words; grapheme-aware to avoid splitting combining marks.
        eligible=[i for i,w in enumerate(words) if len(reg.findall(r'\X',w))>=5 and reg.search(r'\p{L}',w)]
        n=1 if severity==1 else 2
        chosen=rng.sample(eligible,min(n,len(eligible))) if eligible else []
        for i in chosen:
            gs=reg.findall(r'\X',words[i]); pos=rng.randrange(1,len(gs)-1)
            words[i]=''.join(gs[:pos]+gs[pos+1:])
        return ' '.join(words)
    if kind=='repetition':
        eligible=[i for i,w in enumerate(words) if len(reg.findall(r'\X',w))>=2 and reg.search(r'\p{L}',w)]
        n=1 if severity==1 else 2
        chosen=rng.sample(eligible,min(n,len(eligible))) if eligible else []
        for i in chosen:
            gs=reg.findall(r'\X',words[i]); pos=rng.randrange(len(gs)); gs.insert(pos,gs[pos]); words[i]=''.join(gs)
        return ' '.join(words)
    return text

def score(y,p):
    pr,re,f1,_=precision_recall_fscore_support(y,p,average='macro',zero_division=0)
    return {'accuracy':accuracy_score(y,p),'macro_precision':pr,'macro_recall':re,'macro_f1':f1}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data_dir',default='data'); ap.add_argument('--output_dir',default='outputs'); ap.add_argument('--test_cap',type=int,default=100000); ap.add_argument('--train_cap',type=int,default=100000)
    args=ap.parse_args(); out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    all_data=load_data(args.data_dir); rows=[]; audit=[]; start=time.time()
    for lang,splits in all_data.items():
        cleaned,conf=clean_splits(splits)
        for s,df in cleaned.items():
            audit.append({'language':lang,'split':s,'raw_rows':len(splits[s]),'clean_rows':len(df),'removed_rows':len(splits[s])-len(df),'conflicting_text_groups_in_split':conf[s],'class_counts':json.dumps(df.label.value_counts().to_dict(),ensure_ascii=False)})
        tr=cleaned['train']; te=cleaned['test']
        if len(tr)>args.train_cap:
            tr,_=train_test_split(tr,train_size=args.train_cap,random_state=SEED,stratify=tr.label)
        if len(te)>args.test_cap:
            te,_=train_test_split(te,train_size=args.test_cap,random_state=SEED,stratify=te.label)
        vec=TfidfVectorizer(analyzer='char',ngram_range=(2,4),max_features=10000,sublinear_tf=True)
        Xtr=vec.fit_transform(tr.text.astype(str)); Xte=vec.transform(te.text.astype(str))
        model=LinearSVC(class_weight='balanced',random_state=SEED)
        model.fit(Xtr,tr.label.astype(str)); pred=model.predict(Xte); base=score(te.label.astype(str),pred)
        rows.append({'language':lang,'perturbation':'clean','severity':0,'n_test':len(te),**base})
        for kind in (['spelling','repetition']+(['romanization'] if lang!='English' else [])):
            for sev in [1,2]:
                pert=[perturb(t,kind,sev,lang,random.Random(SEED+i*31+sev)) for i,t in enumerate(te.text.astype(str))]
                pp=model.predict(vec.transform(pert)); m=score(te.label.astype(str),pp)
                rows.append({'language':lang,'perturbation':kind,'severity':sev,'n_test':len(te),**m})
        print(f'{lang}: train={len(tr)} test={len(te)} clean_macroF1={base["macro_f1"]:.4f}',flush=True)
    res=pd.DataFrame(rows); res.to_csv(out/'robustness_results.csv',index=False)
    pd.DataFrame(audit).to_csv(out/'dataset_audit.csv',index=False)
    meta={'experiment':'full-split baseline when caps exceed split sizes','seed':SEED,'model':'TF-IDF character n-grams (2,4); class-balanced LinearSVC','test_cap':args.test_cap,'train_cap':args.train_cap,'duration_seconds':round(time.time()-start,1),'notes':['The default caps are larger than the supplied splits, so the default run uses all cleaned training and test rows.','If a user supplies smaller caps, stratified subsets are used.','Romanization uses Unidecode automatic transliteration and is a proxy, not human-validated transliteration.','Perturbations are synthetic and use severity levels 1 and 2.','Only one classical model family and one fixed seed are included.']}
    (out/'run_metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    print('\nRESULTS\n',res.to_string(index=False)); print('\nAUDIT\n',pd.DataFrame(audit).to_string(index=False)); print('\n',meta)
if __name__=='__main__': main()
