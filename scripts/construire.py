"""Construit l’OWL et son schéma à partir des propositions et des constats."""
from pathlib import Path
import csv
import json
from rdflib import Graph, Namespace, Literal, URIRef, BNode
from rdflib.namespace import RDF, RDFS, OWL, XSD
from rdflib.collection import Collection

RACINE = Path(__file__).resolve().parents[1]
DD = Namespace('https://example.org/ia03/conception#')


def construire(revisee=False):
    resultat = json.loads((RACINE/'resultats/rag/generation.json').read_text())
    contextes = json.loads((RACINE/'resultats/rag/contextes.json').read_text())
    with (RACINE/'donnees/publications.csv').open(encoding='utf-8-sig', newline='') as f:
        publications = {p['identifiant']: p for p in csv.DictReader(f) if p['etat'] == 'disponible'}
    # Fonctions originales du professeur conservées dans scripts/enseignant/.
    import sys
    sys.path.insert(0, str(RACINE/'scripts/enseignant'))
    from rag_complet import ingenierie
    from rag_complet.pipeline import digest
    assert resultat['empreinte_contextes'] == digest(contextes), 'Le contexte a changé : refaire la génération et sa relecture.'
    from generer import verifier_candidats, Candidats
    schema = json.loads((RACINE/'donnees/schema.json').read_text())
    verifier_candidats({k: resultat[k] for k in Candidats.model_fields}, contextes, schema)
    if resultat['origine']['canal'] != 'API Gemini':
        raise ValueError('Une réponse réelle de l’API Gemini est requise.')
    with (RACINE/'resultats/rag/decisions.csv').open(encoding='utf-8-sig', newline='') as f:
        decisions = list(csv.DictReader(f))
    if revisee:
        elements = resultat['propositions']+[{'id': c['id']} for c in resultat['constats']]
        erreurs = ingenierie.controler_decisions(elements, decisions)
        if any(d['decision'] == 'a_revoir' or not d.get('auteur', '').strip() for d in decisions):
            erreurs.append('Résoudre chaque décision et renseigner son auteur avant la version révisée.')
        if erreurs:
            raise ValueError('\n'.join(erreurs))
        acceptes = {d['proposition'] for d in decisions if d['decision'] == 'accepter'}
        statut = 'Version révisée selon les décisions explicites du fichier decisions.csv.'
    else:
        rejetes = {d['proposition'] for d in decisions if d['decision'] == 'rejeter'}
        acceptes = ({p['id'] for p in resultat['propositions']} | {c['id'] for c in resultat['constats']}) - rejetes
        statut = 'Brouillon : propositions en attente de validation scientifique.'
    requis = set(schema['classes']) | set(schema['proprietes'])
    if not requis <= acceptes:
        raise ValueError('Un élément du gabarit a été rejeté : adapter le gabarit, les contraintes et les consultations.')
    propositions = [p for p in resultat['propositions'] if p['id'] in acceptes]
    classes = {p['id']: p for p in propositions if p['nature'] == 'classe'}
    proprietes = {p['id']: p for p in propositions if p['nature'] == 'relation'}
    individus = {i['id']: i for i in resultat['individus']}
    g = Graph()
    for prefixe, espace in [('dd', DD), ('owl', OWL), ('rdfs', RDFS), ('xsd', XSD)]:
        g.bind(prefixe, espace)
    iri = URIRef(str(DD).rstrip('#'))
    g.add((iri, RDF.type, OWL.Ontology))
    g.add((iri, RDFS.label, Literal('Conception moléculaire par IA — construction avec RAG', lang='fr')))
    g.add((iri, OWL.versionInfo, Literal('0.2 — '+resultat['origine']['date']+' — '+('révisée' if revisee else 'brouillon Gemini'))))
    g.add((iri, RDFS.comment, Literal(statut, lang='fr')))
    for identifiant, c in classes.items():
        g.add((DD[identifiant], RDF.type, OWL.Class))
        g.add((DD[identifiant], RDFS.label, Literal(c['terme'], lang='fr')))
        g.add((DD[identifiant], RDFS.comment, Literal(c['definition'], lang='fr')))
    if 'DisjonctionCategories' in acceptes:
        disjoints, membres = BNode(), BNode()
        g.add((disjoints, RDF.type, OWL.AllDisjointClasses))
        g.add((disjoints, OWL.members, membres))
        Collection(g, membres, [DD[c] for c in classes])
    for identifiant, p in proprietes.items():
        objet = p['type'] == 'objet'
        assert p['domaine'] in classes and (not objet or p['portee'] in classes)
        g.add((DD[identifiant], RDF.type, OWL.ObjectProperty if objet else OWL.DatatypeProperty))
        g.add((DD[identifiant], RDFS.label, Literal(p['terme'], lang='fr')))
        g.add((DD[identifiant], RDFS.comment, Literal(p['definition'], lang='fr')))
        g.add((DD[identifiant], RDFS.domain, DD[p['domaine']]))
        g.add((DD[identifiant], RDFS.range, DD[p['portee']] if objet else XSD[p['portee']]))

    def individu(identifiant, classe, libelle):
        assert classe in classes
        g.add((DD[identifiant], RDF.type, OWL.NamedIndividual))
        g.add((DD[identifiant], RDF.type, DD[classe]))
        g.add((DD[identifiant], RDFS.label, Literal(libelle, lang='fr')))

    def donnee(identifiant, propriete, valeur):
        p = proprietes[propriete]
        assert p['type'] == 'donnee'
        g.add((DD[identifiant], DD[propriete], Literal(valeur, datatype=XSD[p['portee']])))

    for identifiant, p in publications.items():
        individu(identifiant, 'Publication', p['libelle_francais'])
        donnee(identifiant, 'annee', p['annee'])
        donnee(identifiant, 'fichierPDF', p['fichier'])
        g.add((DD[identifiant], RDFS.seeAlso, URIRef(p['url'])))
        g.add((DD[identifiant], RDFS.comment, Literal(p['nature']+' ; '+p['note'], lang='fr')))
    for i in individus.values():
        individu(i['id'], i['classe'], i['libelle'])
    constats_retenus = [c for c in resultat['constats'] if c['id'] in acceptes]
    for c in constats_retenus:
        preuve = c['preuve']
        h = next(h for h in contextes[c['contexte']]['hits'] if h['chunk_id'] == preuve['chunk_id'])
        assert c['source'] == h['source_id'] and c['source'] in publications
        assert preuve['extrait'].strip() and preuve['extrait'] in h['text'], c['id']
        individu(c['id'], 'ConstatBibliographique', c['id']+' — '+c['source'])
        g.add((DD[c['id']], RDFS.comment, Literal(c['resume'], lang='fr')))
        g.add((DD[c['id']], DD.source, DD[c['source']]))
        for p, valeur in dict(pagePDF=h['page'], idPassage=h['chunk_id'], citation=preuve['extrait'], **c['attributs']).items():
            donnee(c['id'], p, valeur)
        for propriete, valeurs in c['relations'].items():
            p = proprietes[propriete]
            assert p['type'] == 'objet' and p['domaine'] == 'ConstatBibliographique'
            for cible in valeurs:
                assert individus[cible]['classe'] == p['portee'], (c['id'], propriete, cible)
                g.add((DD[c['id']], DD[propriete], DD[cible]))
    (RACINE/'ontologie').mkdir(exist_ok=True)
    (RACINE/'graphe').mkdir(exist_ok=True)
    g.serialize(RACINE/'ontologie/conception-moleculaire.owl', format='xml')
    # Schéma des classes et des propriétés objet.
    schema = ['flowchart LR']+[f'    {i}["{c["terme"]}"]' for i, c in classes.items()]
    schema += [f'    {p["domaine"]} -->|{i}| {p["portee"]}' for i, p in proprietes.items() if p['type'] == 'objet']
    (RACINE/'graphe/schema.mmd').write_text('\n'.join(schema)+'\n')
    print(f'{len(classes)} classes ; {len(proprietes)} propriétés ; {len(publications)} publications ; {len(constats_retenus)} constats ; {len(g)} triplets.')
    print(statut)
    return g


if __name__ == '__main__':
    construire()
