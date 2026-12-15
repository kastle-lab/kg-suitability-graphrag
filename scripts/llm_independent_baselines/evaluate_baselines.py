#!/usr/bin/env python3
"""Evaluate adapted TF-IDF and OWL2Vec* KG-selection baselines."""
import argparse, hashlib, json, platform, re, sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from train_owl2vec import KGS, tokenize

METHOD_PROVENANCE = {
    'TF-IDF cosine': 'Adapted NEN-document retrieval baseline; see Oliveira et al. (2019).',
    'OWL2Vec* cosine': 'Adapted ontology-embedding retrieval baseline; see Chen et al. (2021).',
}

def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def save_tfidf_artifact(directory, vectorizer, schema_vectors, schemas):
    """Persist the schema-only fitted vectorizer and an auditable manifest."""
    directory.mkdir(parents=True, exist_ok=True)
    vectorizer_path = directory / 'vectorizer.joblib'
    matrix_path = directory / 'candidate_schema_matrix.npz'
    joblib.dump(vectorizer, vectorizer_path)
    sparse.save_npz(matrix_path, schema_vectors)
    metadata = {
        'artifact_type': 'scikit-learn TfidfVectorizer',
        'candidate_kg_order': KGS,
        'fitted_on': 'The five candidate NEN schema documents only; no CQ text or labels.',
        'schema_nen_sha256': {kg: sha256(schemas / kg / 'nen.txt') for kg in KGS},
        'vectorizer_parameters': {
            'ngram_range': list(vectorizer.ngram_range),
            'sublinear_tf': vectorizer.sublinear_tf,
            'norm': vectorizer.norm,
            'token_pattern': vectorizer.token_pattern,
            'lowercase': vectorizer.lowercase,
        },
        'vocabulary_size': len(vectorizer.vocabulary_),
        'vectorizer_sha256': sha256(vectorizer_path),
        'candidate_schema_matrix_sha256': sha256(matrix_path),
        'candidate_schema_matrix_shape': list(schema_vectors.shape),
        'python_version': sys.version.split()[0],
        'platform': platform.platform(),
        'scikit_learn_version': sklearn.__version__,
        'joblib_version': joblib.__version__,
    }
    (directory / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')

def normalize(t):
    return re.sub(r'[_:/#.-]+',' ',re.sub(r'([a-z0-9])([A-Z])',r'\1 \2',str(t))).lower()
def as_set(x):
    if pd.isna(x) or x in ['no_kg','invalid_prediction']:return set()
    return {z.strip() for z in str(x).split(',')}
def label(s):return ', '.join(sorted(s)) if s else 'no_kg'
def measure(gold,pred):
    tp=len(gold&pred);p=tp/len(pred) if pred else 0.;r=tp/len(gold) if gold else 0.
    return int(gold==pred),p,r,2*p*r/(p+r) if p+r else 0.
def predict(scores,threshold,task,method):
    valid=np.isfinite(scores) & (scores>=threshold)
    if method=='TF-IDF cosine':valid&=scores>0
    if task=='single':
        best=np.argmax(np.where(valid,scores,-np.inf),axis=1)
        return [{KGS[i]} if valid[j,i] else set() for j,i in enumerate(best)]
    return [{k for i,k in enumerate(KGS) if valid[j,i]} for j in range(len(scores))]
def calibrate(task,scores,gold,method):
    grid=np.linspace(0,1,201) if method=='TF-IDF cosine' else np.linspace(-1,1,401)
    def objective(th):
        pred=predict(scores,th,task,method)
        if task=='single':
            a=f1_score([label(x) for x in gold],[label(x) for x in pred],labels=KGS+['no_kg'],average='macro',zero_division=0)
            b=np.mean([g==p for g,p in zip(gold,pred)])
        else:
            m=[measure(g,p) for g,p in zip(gold,pred)]
            a=np.mean([v[0] for v in m]);b=np.mean([v[3] for v in m])
        return a,b,th
    return max(grid,key=objective)
def owl_scores(qs,model,candidates):
    matrices={};ids={}
    for k in KGS:
        ids[k]=[e for e in candidates[k] if e in model.wv]
        if not ids[k]:raise ValueError('No embedded candidate IRIs in '+k)
        matrices[k]=np.stack([model.wv.get_vector(e,norm=True) for e in ids[k]])
    scores=np.full((len(qs),len(KGS)),np.nan)
    meta=[]
    for j,q in enumerate(qs):
        tokens=[w for w in tokenize(q) if w.isalpha() and w not in ENGLISH_STOP_WORDS]
        known=[w for w in tokens if w in model.wv]
        row=dict(content_tokens=len(tokens),in_vocab_tokens=len(known),
                 vocabulary_coverage=len(known)/len(tokens) if tokens else 0.,
                 out_of_vocab_tokens=';'.join(w for w in tokens if w not in model.wv))
        if known:
            v=np.mean([model.wv[w] for w in known],axis=0)
            if np.linalg.norm(v)>0:
                v=v/np.linalg.norm(v)
                for i,k in enumerate(KGS):
                    sim=matrices[k]@v
                    ix=np.argsort(-sim,kind='stable')[:3]
                    scores[j,i]=float(np.mean(sim[ix]))
                    row['top3_'+k]=';'.join(ids[k][ind] for ind in ix)
        meta.append(row)
    return scores,meta
def summarize(task,method,h,temp):
    d=dict(task=task,method=method,temperature=temp,n=len(h),
           exact_match=h.exact_match.mean())
    if task=='single':
        actual=h.expected.eq('no_kg')
        pred=h.predicted.eq('no_kg')
        d.update(answerable_accuracy=h.loc[~actual,'exact_match'].mean(),
                 rejection_recall=h.loc[actual,'exact_match'].mean(),
                 rejection_precision=precision_score(actual,pred,zero_division=0),
                 rejection_f1=f1_score(actual,pred,zero_division=0),
                 single_macro_f1=f1_score(h.expected,h.predicted,labels=KGS+['no_kg'],average='macro',zero_division=0))
    else:
        d.update(partial_match=h.partial_match.mean(),complete_mismatch=h.complete_mismatch.mean(),
                 precision=h.precision.mean(),recall=h.recall.mean(),f1=h.f1.mean())
    return d
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--schemas',type=Path,required=True)
    p.add_argument('--single',type=Path,required=True)
    p.add_argument('--multi',type=Path,required=True)
    p.add_argument('--owl',type=Path,help='Output dir containing trained model and candidate IRIs')
    p.add_argument('--tfidf-artifact',type=Path,default=Path('results/additional/tfidf'),
                   help='Directory for the fitted schema-only TF-IDF vectorizer and metadata')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    for path in [a.single, a.multi]:
        if not path.is_file():
            p.error(f'Input row-result CSV does not exist: {path}')
    for kg in KGS:
        nen = a.schemas / kg / 'nen.txt'
        if not nen.is_file():
            p.error(f'Missing NEN schema for {kg}: {nen}')
    vectorizer=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,norm='l2',token_pattern=r'(?u)\b\w+\b')
    schema_vectors=vectorizer.fit_transform([normalize((a.schemas/k/'nen.txt').read_text()) for k in KGS])
    save_tfidf_artifact(a.tfidf_artifact, vectorizer, schema_vectors, a.schemas)
    rows=[];thresholds=[];summaries=[];group_summaries=[];folds=[]
    if a.owl:
        from gensim.models import Word2Vec
        model=Word2Vec.load(str(a.owl/'joint_owl2vec.model'));candidates=json.loads((a.owl/'candidate_iris.json').read_text())
    for task,path,gcol,stratum in [('single',a.single,'expected_class','cq_complexity'),('multi',a.multi,'expected','num_bridges')]:
        d=pd.read_csv(path);key=['question',gcol,stratum]
        u=d[key].drop_duplicates().sort_values(key).reset_index(drop=True)
        expected_n = 105 if task=='single' else 122
        if len(u) != expected_n:
            raise ValueError(f'Expected {expected_n} unique {task} CQ records, found {len(u)}')
        gold=[as_set(v) for v in u[gcol]]
        groups=u.question.map(lambda x:' '.join(str(x).lower().split()))
        strata=u[gcol].map(lambda x:label(as_set(x)))
        splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=2027)
        splits=list(splitter.split(u,strata,groups))
        for fold,(train,test) in enumerate(splits,1):
            assert not set(groups.iloc[train])&set(groups.iloc[test])
            for i in test:folds.append(dict(task=task,record_id=f'{task}_{i+1:03}',fold=fold,question=u.loc[i,'question'],expected=label(gold[i]),stratum=u.loc[i,stratum]))
        sc=(vectorizer.transform(u.question.map(normalize))@schema_vectors.T).toarray()
        methods=[('TF-IDF cosine',sc,[dict() for _ in range(len(u))])]
        if a.owl:
            osc,ometa=owl_scores(u.question,model,candidates)
            methods.append(('OWL2Vec* cosine',osc,ometa))
        for method,scores,meta in methods:
            method_rows=[]
            for fold,(train,test) in enumerate(splits,1):
                th=calibrate(task,scores[train],[gold[i] for i in train],method)
                thresholds.append(dict(task=task,method=method,fold=fold,train_n=len(train),test_n=len(test),threshold=th))
                for i,pred in zip(test,predict(scores[test],th,task,method)):
                    e,pr,re,f=measure(gold[i],pred)
                    r=dict(task=task,method=method,record_id=f'{task}_{i+1:03}',fold=fold,question=u.loc[i,'question'],
                           stratum=u.loc[i,stratum],expected=label(gold[i]),predicted=label(pred),exact_match=e,precision=pr,recall=re,f1=f,threshold=th)
                    if task=='multi':
                        r.update(partial_match=int(bool(gold[i]&pred) and gold[i]!=pred),
                                 complete_mismatch=int(not gold[i]&pred))
                    r.update({f'score_{k}':scores[i,j] for j,k in enumerate(KGS)})
                    r.update(meta[i]);method_rows.append(r)
            h=pd.DataFrame(method_rows);assert len(h)==len(u) and h.record_id.nunique()==len(u)
            rows+=method_rows;summaries.append(summarize(task,method,h,'not_applicable'))
            for s,b in h.groupby('stratum'):
                group_summaries.append(dict(stratum=s,**summarize(task,method,b,'not_applicable')))
        # Matched existing LLM reference, no retuning. Preserve paper definitions for set metrics.
        z=d[d.representation.eq('nen')&d.prompt_type.eq('0_shot')].copy()
        z['expected']=z[gcol].map(lambda x:label(as_set(x)))
        if task=='single':
            z['predicted']=z.predicted_class.fillna('invalid_prediction').astype(str)
        else:
            z['predicted']=z.got
            z['precision']=z.precision_retrieval_rate;z['recall']=z.recall_hit_rate;z['f1']=z.f1_score
        for model_name,g in z.groupby('model'):
            assert len(g)==2*len(u)
            for t,h in [('pooled',g),*list(g.groupby('temperature_label'))]:
                summaries.append(summarize(task,model_name,h,t))
    result=pd.DataFrame(rows).sort_values(['task','method','record_id'])
    result.to_csv(a.out/'baseline_row_results.csv',index=False)
    pd.DataFrame(thresholds).to_csv(a.out/'baseline_thresholds.csv',index=False)
    pd.DataFrame(folds).sort_values(['task','record_id']).to_csv(a.out/'baseline_folds.csv',index=False)
    pd.DataFrame(summaries).to_csv(a.out/'baseline_summary.csv',index=False)
    pd.DataFrame(group_summaries).to_csv(a.out/'baseline_stratum_summary.csv',index=False)
    confusion=[]; coverage=[]; cardinality=[]
    for (task,method),g in result.groupby(['task','method']):
        if task=='single':
            for expected,h in g.groupby('expected'):
                for predicted,n in h.predicted.value_counts().items():
                    confusion.append(dict(method=method,expected=expected,predicted=predicted,count=n))
        if method.startswith('OWL'):
            coverage.append(dict(task=task,n=len(g),mean_cq_token_coverage=g.vocabulary_coverage.mean(),
                total_content_tokens=int(g.content_tokens.sum()),in_vocab_tokens=int(g.in_vocab_tokens.sum()),
                micro_token_coverage=g.in_vocab_tokens.sum()/g.content_tokens.sum(),
                zero_coverage_questions=int(g.in_vocab_tokens.eq(0).sum())))
        if task=='multi':
            sizes=g.predicted.map(lambda t:0 if t=='no_kg' else len(t.split(',')))
            for k in range(6):cardinality.append(dict(method=method,predicted_set_size=k,count=int((sizes==k).sum())))
    pd.DataFrame(confusion).to_csv(a.out/'single_confusion_counts.csv',index=False)
    if coverage:pd.DataFrame(coverage).to_csv(a.out/'owl2vec_question_coverage.csv',index=False)
    pd.DataFrame(cardinality).to_csv(a.out/'multi_predicted_cardinality.csv',index=False)
    manifest = [
        {'kind': 'single_row_results', 'path': str(a.single), 'sha256': sha256(a.single)},
        {'kind': 'multi_row_results', 'path': str(a.multi), 'sha256': sha256(a.multi)},
    ]
    manifest.extend(
        {'kind': f'{kg}_{suffix}', 'path': str(a.schemas / kg / filename),
         'sha256': sha256(a.schemas / kg / filename)}
        for kg in KGS for suffix, filename in [('nen', 'nen.txt'), ('turtle', 'schema.ttl')]
    )
    pd.DataFrame(manifest).to_csv(a.out/'input_sha256.csv', index=False)
    (a.out/'method_provenance.json').write_text(json.dumps(METHOD_PROVENANCE, indent=2) + '\n')
    print(pd.DataFrame(summaries).query("temperature in ['pooled','not_applicable']").to_string(index=False))
if __name__=='__main__':main()
