"""Regenerate the three Mermaid graphs from OWL without saved queries or reports."""
from collections import defaultdict
from html import escape
from pathlib import Path
from rdflib import Graph, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import RDF, RDFS, OWL

ROOT=Path(__file__).resolve().parents[1]
D=Namespace('https://example.org/ia03/conception#')


def local(node):
    return str(node).removeprefix(str(D))


def text(value):
    return escape(str(value),quote=True).replace('|','&#124;').replace('\n',' ')


def typed(g,node,cls):
    return any(cls in set(g.transitive_objects(t,RDFS.subClassOf)) for t in g.objects(node,RDF.type))


def diagram(g,sid):
    objects=set(g.subjects(RDF.type,OWL.ObjectProperty))
    proof=defaultdict(set)
    for ax in g.subjects(RDF.type,OWL.Axiom):
        triple=tuple(g.value(ax,p) for p in (OWL.annotatedSource,OWL.annotatedProperty,OWL.annotatedTarget))
        proof[triple].add((local(g.value(ax,D.evidenceSource)),int(g.value(ax,D.evidencePage))))
    def evidence(triple):
        bysource=defaultdict(set)
        for source,page in proof[triple]:bysource[source].add(page)
        return '; '.join(source+' p.'+','.join(map(str,sorted(pages))) for source,pages in sorted(bysource.items()))
    relations=set()
    if sid==1:
        tasks=set(g.subjects(D.usesApproach,D.StructureBasedDesign))
        models={s for s,o in g.subject_objects(D.supportsTask) if o in tasks}
        allowed={D.usesMethod,D.usesRepresentation,D.trainedOn,D.describedIn}
    else:
        tasks=set(g.subjects(D.hasObjective,None))
        models={s for s,o in g.subject_objects(D.supportsTask) if o in tasks}
        models|={s for s in g.subjects(D.predictsProperty,None) if typed(g,s,D.PredictiveModel)}
        allowed={D.usesMethod,D.usesLearningStrategy,D.usesRepresentation,D.describedIn,D.predictsProperty}
    for model in models:
        relations|={(model,p,o) for p,o in g.predicate_objects(model) if p in allowed}
        relations|={(model,D.supportsTask,t) for t in g.objects(model,D.supportsTask) if t in tasks}
    for task in tasks:
        relations|={(task,p,o) for p,o in g.predicate_objects(task) if p in {D.usesApproach,D.hasConstraint,D.hasObjective}}
    for task in tasks:
        for goal in g.objects(task,D.hasObjective):
            relations|={(goal,D.optimizesProperty,p) for p in g.objects(goal,D.optimizesProperty)}
    if sid==2:
        relations|={(tool,D.implementsModel,model) for tool,model in g.subject_objects(D.implementsModel) if model in models}
    assert all(t in g and t[1] in objects for t in relations)
    nodes={n for s,p,o in relations for n in (s,o)}
    classes={c for c in g.subjects(RDF.type,OWL.Class) if isinstance(c,URIRef)}
    groups={'models':[],'tasks':[],'data':[],'sources':[]}
    for node in sorted(nodes):
        types=sorted(t for t in g.objects(node,RDF.type) if t in classes)
        label=text(g.value(node,RDFS.label) or local(node))+'<br/>['+' + '.join(local(t) for t in types)+']'
        if typed(g,node,D.ScientificPublication):
            label=local(node)+'<br/>'+text(g.value(node,RDFS.label))+'<br/>[ScientificPublication]'
        pages='; '.join(sorted({evidence((node,RDF.type,t)) for t in types}-{''}))
        if pages:label+='<br/>'+pages
        entry='        '+local(node)+'["'+label+'"]'
        if typed(g,node,D.ScientificPublication):group='sources'
        elif typed(g,node,D.AIModel) or typed(g,node,D.SoftwareTool):group='models'
        elif typed(g,node,D.DrugDiscoveryTask):group='tasks'
        else:group='data'
        groups[group].append(entry)
    title={1:'Scenario 1: structure-based molecular design',2:'Scenario 2: property-driven molecular optimization'}[sid]
    lines=['flowchart LR','    %% '+title,'    %% Nodes are actual individuals; classes appear in brackets. Pxx p.N denotes OWL axiom evidence annotations.']
    for group,label in [('sources','Example publications'),('models','Models and software tools'),('tasks','Tasks and case studies'),('data','Methods, representations, objectives and properties')]:
        if groups[group]:lines+=['    subgraph '+group+'["'+label+'"]',*groups[group],'    end']
    for s,p,o in sorted(relations):
        label=local(p)
        if evidence((s,p,o)):label+='<br/>'+evidence((s,p,o))
        lines.append('    '+local(s)+' -->|"'+label+'"| '+local(o))
    lines+=['    legend["Solid edges are object properties asserted in OWL.<br/>Classes and page references in labels summarize types and evidence annotations.<br/>The graphs summarize computational evidence, not new experimental validation."]']
    lines+=['    classDef source fill:#e8eefb,stroke:#4267a4;','    classDef model fill:#e8f4ec,stroke:#39734b;','    classDef case fill:#fff3db,stroke:#9b7626;']
    for group,style in [('sources','source'),('models','model'),('tasks','case')]:
        ids=[local(n) for n in nodes if ('sources' if typed(g,n,D.ScientificPublication) else 'models' if typed(g,n,D.AIModel) or typed(g,n,D.SoftwareTool) else 'tasks' if typed(g,n,D.DrugDiscoveryTask) else 'data')==group]
        if ids:lines.append('    class '+','.join(sorted(ids))+' '+style)
    return '\n'.join(lines)+'\n'


def desenhar():
    g=Graph().parse(ROOT/'ontologie/conception-moleculaire.owl')
    classes=sorted(c for c in g.subjects(RDF.type,OWL.Class) if isinstance(c,URIRef) and str(c).startswith(str(D)))
    schema=['classDiagram','    direction LR','    class Thing["owl:Thing"]']+['    class '+local(c) for c in classes]
    for c in classes:
        parent=g.value(c,RDFS.subClassOf)
        schema.append('    '+('Thing' if parent==OWL.Thing else local(parent))+' <|-- '+local(c))
    for p in sorted(g.subjects(RDF.type,OWL.ObjectProperty)):
        domain=g.value(p,RDFS.domain);target=g.value(p,RDFS.range)
        domains=list(Collection(g,g.value(domain,OWL.unionOf))) if g.value(domain,OWL.unionOf) else [domain]
        schema += ['    '+local(d)+' --> '+local(target)+' : '+local(p) for d in domains]
    schema+=['    note for AIModel "supportsTask has domain AIModel UNION SoftwareTool. Generative and predictive models may overlap."']
    out=ROOT/'graphe';out.mkdir(exist_ok=True)
    (out/'schema.mmd').write_text('\n'.join(schema)+'\n')
    for sid,name in [(1,'scenario-01-conception-3d'),(2,'scenario-02-optimisation-proprietes')]:
        (out/(name+'.mmd')).write_text(diagram(g,sid))
    print('Updated schema.mmd and both scenarios using only OWL assertions and evidence.')


if __name__=='__main__':
    desenhar()
