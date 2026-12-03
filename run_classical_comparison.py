#!/usr/bin/env python3
"""Full-split comparative robustness experiment: Logistic Regression vs LinearSVC."""
import argparse, random, re, unicodedata, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import regex as reg
from unidecode import unidecode
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from run_demo import load_data, clean_splits, SEED

# Small transparent lexicons for controlled code-mixing / informal spelling.
MIX = {
 "English": {"good":"अच्छा", "bad":"बुरा", "love":"प्यार", "hate":"नफरत",
             "happy":"खुश", "sad":"दुखी", "great":"शानदार", "terrible":"भयानक",
             "not":"नहीं", "and":"और", "is":"है", "very":"बहुत",
             "people":"लोग", "government":"सरकार", "country":"देश", "work":"काम"},
 "Hindi": {"अच्छा":"good", "बुरा":"bad", "प्यार":"love", "नफरत":"hate",
           "खुश":"happy", "दुखी":"sad", "शानदार":"great", "भयानक":"terrible",
           "नहीं":"not", "और":"and", "है":"is", "बहुत":"very",
           "लोग":"people", "सरकार":"government", "देश":"country", "काम":"work"},
 "Marathi": {"चांगला":"good", "चांगली":"good", "चांगले":"good", "वाईट":"bad",
             "प्रेम":"love", "आवडते":"like", "आनंदी":"happy", "दुःखी":"sad",
             "मस्त":"great", "नाही":"not", "आहे":"is", "आहेत":"are",
             "आणि":"and", "खूप":"very", "लोक":"people", "सरकार":"government",
              "देश":"country", "काम":"work", "पक्ष":"party", "हे":"this", "का":"why",
             "पण":"but", "शुभेच्छा":"wishes", "हार्दिक":"warm", "ही":"this",
             "काय":"what", "आता":"now", "म्हणून":"therefore", "म्हणजे":"means",
             "तुम्ही":"you", "मी":"I", "सर्वांना":"everyone", "आपल्या":"our"}
}
INFORMAL = {
 "English": {"you":"u", "your":"ur", "love":"luv", "great":"gr8",
             "please":"pls", "because":"cuz", "really":"rly", "thanks":"thx",
             "people":"ppl", "message":"msg", "before":"b4", "tonight":"2nite"},
 "Hindi": {"नहीं":"नही", "क्यों":"क्यूँ", "हूँ":"हु",
           "बहुत":"बहुत्त", "करता":"krta", "करते":"krte", "रहा":"rha",
           "रही":"rhi", "के":"k", "है":"h", "को":"ko", "की":"ki", "में":"me",
           "से":"se", "और":"aur", "हैं":"hain", "कर":"kr", "किया":"kiya",
           "लिए":"liye"},
 "Marathi": {"नाही":"नाय", "आहे":"हाय", "आणि":"ani",
             "मला":"mala", "करतो":"krto", "करते":"krte",
             "नाहीये":"नाय", "होते":"hote", "लोकांना":"lokanna", "हे":"he",
             "का":"ka", "पण":"pn", "शुभेच्छा":"shubhechha", "हार्दिक":"hardik",
             "आहेत":"ahet", "काय":"kay", "तुम्ही":"tumhi", "खूप":"khup",
             "म्हणून":"mhnun", "मी":"mi", "आता":"ata"}
}
FRACS = {1:0.20, 2:0.45, 3:0.75}
NON_WORD_RE = reg.compile(r"[^\p{L}\p{M}\p{N}_]")
LEAD_PUNCT_RE = reg.compile(r"^[^\p{L}\p{M}\p{N}_]*")
TAIL_PUNCT_RE = reg.compile(r"[^\p{L}\p{M}\p{N}_]*$")
DEV_RUN_RE = reg.compile(r"[\u0900-\u097F]+")

_DEV_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h", "ळ": "l",
    "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z",
    "ड़": "r", "ढ़": "rh", "फ़": "f", "य़": "y",
    "\u0958": "q", "\u0959": "kh", "\u095a": "gh", "\u095b": "z",
    "\u095c": "r", "\u095d": "rh", "\u095e": "f", "\u095f": "y",
}
_DEV_INDEP_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ॲ": "a", "ऑ": "o", "ऍ": "e",
}
_DEV_MATRAS = {
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॅ": "e", "ॉ": "o", "ॆ": "e", "ॊ": "o",
}
_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_DEV_LABIALS = set("पफबभम")


def romanize_devanagari_run(run: str) -> str:
    """Transliterate a contiguous Devanagari substring phonetically (schwa-aware)."""
    run = unicodedata.normalize("NFC", run).translate(_DEV_DIGITS)
    tokens = []
    i, n = 0, len(run)
    while i < n:
        ch = run[i]
        if i + 1 < n and run[i + 1] == "\u093c":
            comp = unicodedata.normalize("NFC", ch + "\u093c")
            ch_key = comp if comp in _DEV_CONSONANTS else ch
            i += 2
        else:
            ch_key = ch
            i += 1
        if ch_key in _DEV_CONSONANTS:
            rom = _DEV_CONSONANTS[ch_key]
            if i < n and run[i] == "\u094d":
                tokens.append({"type": "C_hal", "rom": rom, "has_vowel": False})
                i += 1
            elif i < n and run[i] in _DEV_MATRAS:
                tokens.append({"type": "CV", "rom": rom + _DEV_MATRAS[run[i]], "has_vowel": True})
                i += 1
            else:
                tokens.append({"type": "C_schwa", "rom": rom, "has_vowel": True, "schwa": True})
            while i < n and run[i] in ("\u0902", "\u0901", "\u0903"):
                mark = run[i]
                i += 1
                if mark in ("\u0902", "\u0901"):
                    nxt = run[i] if i < n else ""
                    nasal = "m" if (mark == "\u0902" and nxt in _DEV_LABIALS) else "n"
                    tokens.append({"type": "nasal", "rom": nasal, "has_vowel": False})
                else:
                    tokens.append({"type": "visarga", "rom": "h", "has_vowel": False})
        elif ch_key in _DEV_INDEP_VOWELS:
            tokens.append({"type": "V", "rom": _DEV_INDEP_VOWELS[ch_key], "has_vowel": True})
            while i < n and run[i] in ("\u0902", "\u0901", "\u0903"):
                mark = run[i]
                i += 1
                if mark in ("\u0902", "\u0901"):
                    nxt = run[i] if i < n else ""
                    nasal = "m" if (mark == "\u0902" and nxt in _DEV_LABIALS) else "n"
                    tokens.append({"type": "nasal", "rom": nasal, "has_vowel": False})
                else:
                    tokens.append({"type": "visarga", "rom": "h", "has_vowel": False})
        elif ch_key == "\u093d":
            tokens.append({"type": "other", "rom": "a", "has_vowel": True})
        elif ch_key in ("।", "॥"):
            tokens.append({"type": "other", "rom": ".", "has_vowel": False})
        else:
            tokens.append({"type": "other", "rom": ch_key, "has_vowel": False})

    n_syl = sum(1 for t in tokens if t["has_vowel"])
    out = []
    prev_dropped = False
    for idx, t in enumerate(tokens):
        if t.get("schwa"):
            prev = tokens[idx - 1] if idx > 0 else None
            nxt = tokens[idx + 1] if idx + 1 < len(tokens) else None
            is_final = idx == len(tokens) - 1
            after_halant = prev is not None and prev["type"] == "C_hal"
            if is_final:
                # Keep schwa on monosyllables or terminal semivowel clusters (e.g., satya, mantra).
                keep = n_syl == 1 or (after_halant and t["rom"] in ("y", "r", "v"))
            elif after_halant or prev_dropped or idx == 0 or (nxt and nxt["type"] in ("nasal", "visarga")):
                keep = True
                prev_dropped = False
            else:
                nxt_has_voiced_vowel = False
                if nxt:
                    if nxt["type"] in ("CV", "V"):
                        nxt_has_voiced_vowel = True
                    elif nxt["type"] == "C_schwa":
                        nxt_has_voiced_vowel = (idx + 1) < (len(tokens) - 1)
                keep = not nxt_has_voiced_vowel
                prev_dropped = not keep
            out.append(t["rom"] + ("a" if keep else ""))
        else:
            prev_dropped = False
            out.append(t["rom"])
    return "".join(out)


def phonetic_romanize_token(token: str) -> str:
    """Romanize only Devanagari runs inside a token, preserving emojis and punctuation."""
    return DEV_RUN_RE.sub(lambda m: romanize_devanagari_run(m.group(0)), unicodedata.normalize("NFC", token))

def graphemes(word):
    return reg.findall(r"\X", word)

def word_core(word):
    return NON_WORD_RE.sub("", word).lower()

def perturb_text(text, kind, severity, language, seed):
    rng = random.Random(seed)
    def select(eligible, fraction):
        return [i for i in eligible if rng.random() < fraction]
    words = unicodedata.normalize("NFC", str(text)).split()
    if not words: return str(text)
    if kind == "romanization":
        eligible = [i for i,w in enumerate(words) if reg.search(r"\p{Devanagari}", w)]
        frac = {1:.25, 2:.60, 3:1.0}[severity]
        chosen = set(select(eligible, frac))
        return " ".join(unidecode(w) if i in chosen else w for i,w in enumerate(words))
    if kind == "romanization_phonetic":
        eligible = [i for i,w in enumerate(words) if reg.search(r"\p{Devanagari}", w)]
        frac = {1:.25, 2:.60, 3:1.0}[severity]
        chosen = set(select(eligible, frac))
        return " ".join(phonetic_romanize_token(w) if i in chosen else w for i,w in enumerate(words))
    if kind == "spelling":
        eligible = [i for i,w in enumerate(words) if len(graphemes(w)) >= 5 and reg.search(r"\p{L}",w)]
        chosen = select(eligible, FRACS[severity])
        for i in chosen:
            gs=graphemes(words[i])
            pos=rng.randrange(1,len(gs)-1)
            words[i]="".join(gs[:pos]+gs[pos+1:])
    elif kind == "repetition":
        eligible = [i for i,w in enumerate(words) if len(graphemes(w)) >= 2 and reg.search(r"\p{L}",w)]
        chosen = select(eligible, FRACS[severity])
        for i in chosen:
            gs=graphemes(words[i]); pos=rng.randrange(len(gs))
            gs.insert(pos,gs[pos]); words[i]="".join(gs)
    elif kind in ("code_mixing","informal"):
        lex = MIX[language] if kind=="code_mixing" else INFORMAL[language]
        eligible = [i for i,w in enumerate(words) if word_core(w) in lex]
        chosen = select(eligible, {1:.25,2:.60,3:1.0}[severity])
        for i in chosen:
            raw=words[i]; core=word_core(raw)
            repl=lex[core]
            # preserve simple leading/trailing punctuation without stripping combining marks
            lead=LEAD_PUNCT_RE.match(raw).group(0); tail=TAIL_PUNCT_RE.search(raw).group(0)
            words[i]=lead+repl+tail
    return " ".join(words)

def score(y,p):
    pr,rc,f1,_=precision_recall_fscore_support(y,p,average="macro",zero_division=0)
    return {"accuracy":accuracy_score(y,p),"macro_precision":pr,"macro_recall":rc,"macro_f1":f1}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data_dir",default="data"); ap.add_argument("--output_dir",default="outputs")
    ap.add_argument("--models",default="logreg,svm"); ap.add_argument("--language",default="all")
    args=ap.parse_args()
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    all_data=load_data(args.data_dir)
    models=args.models.split(",")
    results=[]; predictions=[]; audit=[]
    started=time.time()
    for language,splits in all_data.items():
        if args.language != "all" and language != args.language:
            continue
        cleaned, conflicts=clean_splits(splits)
        for split,df in cleaned.items():
            audit.append({"language":language,"split":split,"raw_rows":len(splits[split]),
                          "clean_rows":len(df),"removed_rows":len(splits[split])-len(df),
                          "conflicting_text_groups":conflicts[split]})
        train,test=cleaned["train"],cleaned["test"]
        y=train.label.astype(str).to_numpy()
        ytest=test.label.astype(str).to_numpy()
        vec=TfidfVectorizer(analyzer="char",ngram_range=(2,4),max_features=3000,sublinear_tf=True)
        xtrain=vec.fit_transform(train.text.astype(str))
        xtest=vec.transform(test.text.astype(str))
        conditions=[("clean",0,test.text.astype(str).tolist())]
        kinds=["spelling","repetition","code_mixing","informal"]
        if language!="English": kinds.append("romanization")
        for kind in kinds:
            for severity in (1,2,3):
                altered=[perturb_text(t,kind,severity,language,SEED+i*43+severity*7)
                         for i,t in enumerate(test.text.astype(str))]
                conditions.append((kind,severity,altered))
        for model_name in models:
            if model_name=="logreg":
                clf=OneVsRestClassifier(LogisticRegression(max_iter=300,class_weight="balanced",
                                       solver="liblinear",random_state=SEED))
            elif model_name=="svm":
                clf=LinearSVC(class_weight="balanced",random_state=SEED)
            else:
                raise ValueError("Supported models here: logreg,svm")
            clf.fit(xtrain,y)
            for kind,severity,texts in conditions:
                x=xtest if kind=="clean" else vec.transform(texts)
                pred=clf.predict(x).astype(str)
                m=score(ytest,pred)
                results.append({"model":model_name,"language":language,"perturbation":kind,
                                "severity":severity,"n_train":len(train),"n_test":len(test),**m})
                if kind=="clean":
                    pass
                for i,(gold,pr) in enumerate(zip(ytest,pred)):
                    predictions.append({"model":model_name,"language":language,"perturbation":kind,
                                        "severity":severity,"test_row":i,"gold":gold,
                                        "prediction":pr,"correct":bool(gold==pr)})
            print(f"{model_name:7s} {language:8s} clean={results[-len(conditions)] ['macro_f1']:.4f}",flush=True)
    df=pd.DataFrame(results)
    df.to_csv(out/"classical_comparison_results.csv",index=False)
    pd.DataFrame(audit).to_csv(out/"comparison_dataset_audit.csv",index=False)
    pd.DataFrame(predictions).to_csv(out/"classical_comparison_predictions.csv",index=False)
    # Degradation is defined relative to the matching model-language clean score.
    rows=[]
    for (model,language),g in df.groupby(["model","language"]):
        clean=float(g.loc[g.perturbation=="clean","macro_f1"].iloc[0])
        for _,r in g[g.perturbation!="clean"].iterrows():
            drop=clean-float(r.macro_f1)
            rows.append({"model":model,"language":language,"perturbation":r.perturbation,
                         "severity":int(r.severity),"clean_macro_f1":clean,
                         "perturbed_macro_f1":float(r.macro_f1),
                         "absolute_drop":drop,"relative_drop_percent":100*drop/clean})
    pd.DataFrame(rows).to_csv(out/"classical_comparison_degradation.csv",index=False)
    meta={"models":models,"languages":list(dict.fromkeys(df["language"].tolist())),
          "vectorizer":"character TF-IDF n-grams 2-4, max_features=3000",
          "seed":SEED,"full_cleaned_train_and_test_splits":True,
          "severity_levels":{"1":"mild","2":"moderate","3":"severe"},
          "perturbations":["spelling","repetition","code_mixing","informal","romanization (Hindi/Marathi only)"],
          "duration_seconds":round(time.time()-started,1),
          "limitations":["Synthetic perturbations require native-speaker validation.",
                         "Code-mixing uses a small manually defined sentiment lexicon.",
                         "Informal variants are synthetic proxies, not corpus-derived distributions.",
                         "One seed; no transformer or LSTM in this classical runner.",
                         "Datasets differ in source/domain/annotation and are not directly matched."]}
    (out/"classical_comparison_metadata.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False))
    print("Finished",len(df),"conditions",round(time.time()-started,1),"seconds")

if __name__=="__main__": main()
