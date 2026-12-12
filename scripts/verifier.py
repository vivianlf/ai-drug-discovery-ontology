"""Validate OWL and its evidence; print a summary without saving queries or results."""
from pathlib import Path
import csv
import hashlib
import json
import re
from pypdf import PdfReader
from rdflib import Graph,Namespace,URIRef
from rdflib.collection import Collection
from rdflib.namespace import RDF,RDFS,OWL
from owlrl import DeductiveClosure,OWLRL_Semantics
from pyshacl import validate

ROOT=Path(__file__).resolve().parents[1]
D=Namespace('https://example.org/ia03/conception#')
CLASSES=set('DrugDiscoveryTask MolecularDesign MolecularOptimization DesignApproach MolecularRepresentation AIModel GenerativeModel PredictiveModel ComputationalMethod LearningStrategy MolecularProperty OptimizationObjective DesignConstraint Dataset SoftwareTool EvaluationMetric ScientificPublication'.split())
PROPERTIES=set('supportsTask usesMethod usesLearningStrategy usesRepresentation trainedOn evaluatedUsing describedIn usesApproach hasConstraint predictsProperty hasObjective optimizesProperty implementsModel implementsMethod'.split())


def verifier():
    g=Graph().parse(ROOT/'ontologie/conception-moleculaire.owl')
    classes={c for c in g.subjects(RDF.type,OWL.Class) if isinstance(c,URIRef) and c!=OWL.Thing}
    assert classes=={D[c] for c in CLASSES}
    assert set(g.subjects(RDF.type,OWL.ObjectProperty))=={D[p] for p in PROPERTIES}
    parents={D.MolecularDesign:D.DrugDiscoveryTask,D.MolecularOptimization:D.MolecularDesign,
        D.GenerativeModel:D.AIModel,D.PredictiveModel:D.AIModel}
    for c in classes:assert set(g.objects(c,RDFS.subClassOf))=={parents.get(c,OWL.Thing)}
    assert not list(g.triples((None,OWL.disjointWith,None)))
    assert not list(g.subjects(RDF.type,OWL.AllDisjointClasses))
    def typed(node,cls):
        return any(cls in set(g.transitive_objects(t,RDFS.subClassOf)) for t in g.objects(node,RDF.type))
    for prop in g.subjects(RDF.type,OWL.ObjectProperty):
        domains=list(g.objects(prop,RDFS.domain));ranges=list(g.objects(prop,RDFS.range))
        assert len(domains)==len(ranges)==1
        domain=domains[0];allowed=list(Collection(g,g.value(domain,OWL.unionOf))) if g.value(domain,OWL.unionOf) else [domain]
        if prop==D.supportsTask:assert set(allowed)=={D.AIModel,D.SoftwareTool}
        for s,o in g.subject_objects(prop):
            assert any(typed(s,c) for c in allowed),(s,prop,'domain')
            assert typed(o,ranges[0]),(prop,o,'range')
    individuals=set(g.subjects(RDF.type,OWL.NamedIndividual))
    assert not classes&individuals
    for i in individuals:assert g.value(i,RDFS.label) and any(t in classes for t in g.objects(i,RDF.type))
    with (ROOT/'donnees/publications.csv').open(encoding='utf-8-sig',newline='') as f:
        pubs={r['identifiant']:r for r in csv.DictReader(f) if r['etat']=='disponible'}
    assert len(pubs)==5 and set(g.subjects(RDF.type,D.ScientificPublication))=={D[id] for id in pubs}
    readers={}
    for id,pub in pubs.items():
        path=ROOT/pub['fichier'];assert path.resolve().is_relative_to((ROOT/'articles').resolve())
        assert hashlib.sha256(path.read_bytes()).hexdigest()==pub['sha256']
        assert str(g.value(D[id],D.catalogSHA256))==pub['sha256']
        readers[id]=PdfReader(path);assert len(readers[id].pages)==int(pub['pages'])
    pages={};supported=set();passages=set();sources=set()
    for ax in g.subjects(RDF.type,OWL.Axiom):
        triple=tuple(g.value(ax,p) for p in (OWL.annotatedSource,OWL.annotatedProperty,OWL.annotatedTarget))
        assert triple in g
        assert str(g.value(ax,D.evidenceStatus))=='SUPPORTED'
        source=str(g.value(ax,D.evidenceSource)).removeprefix(str(D));assert source in pubs
        page=int(g.value(ax,D.evidencePage));chunk=str(g.value(ax,D.evidenceChunk));quote=str(g.value(ax,D.evidenceQuote))
        assert chunk.startswith(source+'::')
        match=re.search(r'::(\d+)-(\d+)::([0-9a-f]{10})$',chunk);assert match,chunk
        key=(source,page)
        if key not in pages:pages[key]=' '.join((readers[source].pages[page-1].extract_text() or '').split())
        a,b=int(match[1]),int(match[2]);assert pages[key][a:b]==quote,chunk
        digest=hashlib.sha256(json.dumps([pubs[source]['sha256'],quote],ensure_ascii=False,sort_keys=True).encode()).hexdigest()[:10]
        assert digest==match[3],chunk
        supported.add(triple);passages.add(chunk);sources.add(source)
    assert sources==set(pubs)
    for s,p,o in g:
        if p in {D[x] for x in PROPERTIES}:assert (s,p,o) in supported
        if p==RDF.type and s in individuals and o in classes and o!=D.ScientificPublication:assert (s,p,o) in supported
        for node in (s,p,o):
            if isinstance(node,URIRef) and str(node).startswith(str(D)):assert (node,RDF.type,None) in g,node
    shapes=Graph().parse(ROOT/'ontologie/contraintes.ttl')
    ok,_,report=validate(g,shacl_graph=shapes,inference='rdfs');assert ok,report
    negative=Graph();negative+=g
    negative.remove((next(g.subjects(RDF.type,OWL.Axiom)),D.evidenceSource,None))
    assert not validate(negative,shacl_graph=shapes,inference='rdfs')[0]
    inferred=Graph();inferred+=g;DeductiveClosure(OWLRL_Semantics).expand(inferred)
    assert not list(inferred.subjects(RDF.type,OWL.Nothing))
    assert (D.MolDQN,RDF.type,D.GenerativeModel) in g and (D.MolDQN,RDF.type,D.AIModel) in inferred
    assert (D.REINVENT4,RDF.type,D.AIModel) not in inferred
    counts={c:len({i for i in individuals if (i,RDF.type,D[c]) in inferred}) for c in ['GenerativeModel','PredictiveModel','MolecularDesign','MolecularOptimization','ScientificPublication']}
    summary=dict(classes=len(classes),object_properties=len(PROPERTIES),individuals=len(individuals),triples=len(g),
        publications=sorted(pubs),supported_assertions=len(supported),evidence_passages=len(passages),
        instances_inferred=counts,shacl='PASS',owlrl='PASS',negative_missing_source='PASS')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    return summary


if __name__=='__main__':
    verifier()
