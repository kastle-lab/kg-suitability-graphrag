#!/usr/bin/env python3
"""Train an adapted joint OWL2Vec* schema retriever on local schema files."""
import argparse, atexit, json, os, random, re, shutil, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from rdflib import Graph, RDF, RDFS, OWL, URIRef, Literal
from nltk import word_tokenize
from gensim.models import Word2Vec

KGS = ['core_scholar_rich', 'currkg', 'enslaved', 'gmo', 'kwg']
SEED = 42

def tokenize(text):
    # Word-level Treebank tokenization (no sentence model needed).
    return [t.lower() for t in word_tokenize(re.sub(r'https?://\S+', '', str(text)), preserve_line=True)]

def iri_words(iri):
    from owl2vec_star.lib.Label import URI_parse
    if '#' not in iri and iri.rstrip('/').count('/') < 3:
        return [iri.rsplit('/', 1)[-1].lower()]
    return URI_parse(iri.rstrip('/'))

def prepare_upstream(source, dest):
    """Apply one compatibility correction: independent Owlready Worlds."""
    import shutil
    d=dest/'owl2vec_star'
    shutil.copytree(source/'owl2vec_star',d,dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__','*.orig'))
    p=d/'lib/Onto_Access.py'
    s=p.read_text()
    old='self.onto = get_ontology(self.urionto).load()'
    if old not in s:
        raise ValueError('Expected unmodified pinned upstream Onto_Access.py')
    s=s.replace(old,'self.world = World()\n        self.onto = self.world.get_ontology(self.urionto).load()')
    s=s.replace('self.graph = default_world.as_rdflib_graph()','self.graph = self.world.as_rdflib_graph()')
    p.write_text(s)
    sys.path.insert(0,str(dest.resolve()))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--schemas',type=Path,required=True,help='Repo schemas directory')
    p.add_argument('--upstream',type=Path,required=True,
                   help='Path to an unmodified OWL2Vec-Star checkout outside this repository')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    if not (a.upstream / 'owl2vec_star').is_dir():
        p.error(f'Expected an OWL2Vec-Star checkout containing owl2vec_star/: {a.upstream}')
    random.seed(SEED); np.random.seed(SEED)
    compat_dir = Path(tempfile.mkdtemp(prefix='kg-owl2vec-compat-'))
    atexit.register(shutil.rmtree, compat_dir, ignore_errors=True)
    prepare_upstream(a.upstream, compat_dir)
    from owl2vec_star.lib.Onto_Projection import OntologyProjection,Reasoner
    from owl2vec_star.lib.RDF2Vec_Embed import get_rdf2vec_walks
    uridoc=[]; litdoc=[]; mixdoc=[]; audit=[]; candidates={}
    for k in KGS:
        print('PROCESSING',k,flush=True)
        g=Graph().parse(a.schemas/k/'schema.ttl',format='turtle')
        stated=[(s,p,o) for s,p,o in g.triples((None,OWL.imports,None))]
        declared={str(s) for kind in (OWL.Class,RDFS.Class,OWL.ObjectProperty,OWL.DatatypeProperty)
                  for s in g.subjects(RDF.type,kind) if isinstance(s,URIRef)}
        candidates[k]=sorted(declared)
        # Only material supplied with the paper, no external imported ontology expansion.
        for t in stated:g.remove(t)
        owl=a.out/(k+'.owl'); g.serialize(owl,format='xml')
        pr=OntologyProjection(str(owl.resolve()),reasoner=Reasoner.STRUCTURAL,
                              only_taxonomy=False,bidirectional_taxonomy=True,include_literals=True)
        if not pr.loadingSuccessful:raise RuntimeError(f'Failed to load {k}')
        pr.extractEntityURIs(); pr.createManchesterSyntaxAxioms(); pr.indexAnnotations()
        # As upstream: seed classes/individuals. Properties participate in walks/axioms.
        seeds=sorted(pr.getClassURIs()|pr.getIndividualURIs())
        ax=[x.split() for x in sorted(pr.axioms_manchester)]
        pr.extractProjection()
        proj=a.out/(k+'.projection.ttl');pr.saveProjectionGraph(str(proj))
        walks=[list(map(str,w)) for w in sorted(get_rdf2vec_walks(str(proj),'random',4,seeds))]
        uri=walks+ax
        # Use upstream preferred annotations; deterministic first label.
        # Recognize HTTPS as well as HTTP when deriving lexical labels.
        labels={}
        for e in sorted(set(seeds)|declared):
            preferred=sorted(pr.entityToPreferredLabels.get(e,[]))
            if preferred:labels[e]=tokenize(preferred[0])
        def label_item(item):
            if item in labels and labels[item]:return labels[item]
            if item.startswith(('http://www.w3.org/','https://www.w3.org/')):
                return [item.rsplit('#',1)[-1].rsplit('/',1)[-1].lower()]
            if item.startswith(('http://','https://')):return iri_words(item)
            return []
        lit=[]
        for e in seeds:
            for v in sorted(pr.entityToAllLexicalLabels.get(e,[])):
                if v and v not in pr.entityToPreferredLabels.get(e,[]):
                    ws=tokenize(v)
                    if ws:lit.append(label_item(e)+ws)
        for s in uri:
            ls=[w for item in s for w in label_item(item)]
            if ls:lit.append(ls)
        mix=[]
        for s in uri:
            i=random.randrange(len(s))
            ms=[w for j,item in enumerate(s) for w in ([item] if i==j else label_item(item))]
            if ms:mix.append(ms)
        uridoc+=uri;litdoc+=lit;mixdoc+=mix
        audit.append(dict(kg=k,original_triples=len(g)+len(stated),removed_imports=len(stated),
                          seed_classes=len(pr.getClassURIs()),seed_individuals=len(pr.getIndividualURIs()),
                          declared_candidate_iris=len(declared),projection_triples=len(pr.getProjectionGraph()),
                          walks=len(walks),axioms=len(ax),uri_sentences=len(uri),literal_sentences=len(lit),
                          mixture_sentences=len(mix)))
        print(audit[-1],flush=True)
    # Shared model, merged corpus, URI/Lit/Mix as OWL2Vec*. No CQ text or gold used here.
    all_doc=uridoc+litdoc+mixdoc
    random.shuffle(all_doc)
    print(f'TRAINING {len(all_doc)} sentences',flush=True)
    model=Word2Vec(all_doc,vector_size=100,window=5,workers=1,sg=1,epochs=10,
                   negative=25,min_count=1,seed=SEED)
    model.save(str(a.out/'joint_owl2vec.model'))
    for row in audit:
        k=row['kg'];row['embedded_candidate_iris']=sum(e in model.wv for e in candidates[k])
        row['candidate_embedding_coverage']=row['embedded_candidate_iris']/row['declared_candidate_iris']
    pd.DataFrame(audit).to_csv(a.out/'owl2vec_schema_coverage.csv',index=False)
    (a.out/'candidate_iris.json').write_text(json.dumps(candidates,indent=2))
    (a.out/'training_metadata.json').write_text(json.dumps(dict(seed=SEED,workers=1,
        window=5,dimensions=100,epochs=10,negative=25,min_count=1,walker='random',
        walk_depth=4,uri_doc=True,lit_doc=True,mix_doc=True,mix_type='random',
        vocabulary_size=len(model.wv),sentences=len(all_doc)),indent=2))
    print('TRAINING COMPLETE',len(model.wv),'vocabulary terms',flush=True)
if __name__=='__main__': main()
