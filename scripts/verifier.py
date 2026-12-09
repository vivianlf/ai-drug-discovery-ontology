"""Contrôle les sources, les citations, SHACL et les consultations SPARQL."""
from itertools import combinations
import csv
import hashlib
import json
from pypdf import PdfReader
from rdflib import Graph
from rdflib.namespace import RDF, RDFS, OWL
from pyshacl import validate
from owlrl import DeductiveClosure, OWLRL_Semantics
from construire import RACINE, DD


def illustrer_scenario(g, lignes, nom):
    constats = sorted({ligne.asdict()['constat'] for ligne in lignes})[:3]
    selection = set(constats)
    for c in constats:
        selection.update(o for _,o in g.predicate_objects(c) if (o, RDF.type, OWL.NamedIndividual) in g)
    sortie = ['flowchart LR']
    for sujet in sorted(selection):
        libelle = str(g.value(sujet, RDFS.label))
        if sujet in constats:
            libelle += ' · PDF p. '+str(g.value(sujet, DD.pagePDF))
            validation = g.value(sujet, DD.validation)
            if validation:
                libelle += ' · '+str(validation)
        libelle = libelle.replace('"', "'").replace('<', '&lt;').replace('>', '&gt;').replace('\n',' ')
        sortie.append(f'    {str(sujet).split("#")[-1]}["{libelle}"]')
    for c in constats:
        for p,o in sorted(g.predicate_objects(c)):
            if o in selection:
                sortie.append(f'    {str(c).split("#")[-1]} -->|{str(p).split("#")[-1]}| {str(o).split("#")[-1]}')
    (RACINE/'graphe'/f'{nom}.mmd').write_text('\n'.join(sortie)+'\n')


def verifier():
    g = Graph().parse(RACINE/'ontologie/conception-moleculaire.owl', format='xml')
    resultat = json.loads((RACINE/'resultats/rag/generation.json').read_text())
    ctx = json.loads((RACINE/'resultats/rag/contextes.json').read_text())
    with (RACINE/'donnees/publications.csv').open(encoding='utf-8-sig', newline='') as f:
        pubs = {p['identifiant']: p for p in csv.DictReader(f) if p['etat'] == 'disponible'}
    lecteurs = {}
    for identifiant, p in pubs.items():
        fichier = RACINE/p['fichier']
        assert fichier.resolve().is_relative_to((RACINE/'articles').resolve())
        assert hashlib.sha256(fichier.read_bytes()).hexdigest() == p['sha256'], identifiant
        lecteurs[identifiant] = PdfReader(fichier)
        assert len(lecteurs[identifiant].pages) == int(p['pages']), identifiant
    constats = [c for c in resultat['constats'] if (DD[c['id']], RDF.type, DD.ConstatBibliographique) in g]
    if not constats:
        raise ValueError('Aucun constat représenté dans le graphe.')
    pages = {}
    for c in constats:
        preuve = c['preuve']
        h = next(h for h in ctx[c['contexte']]['hits'] if h['chunk_id'] == preuve['chunk_id'])
        assert h['source_id'] == c['source'] and h['document_sha256'] == pubs[c['source']]['sha256']
        cle = c['source'], h['page']
        if cle not in pages:
            pages[cle] = ' '.join((lecteurs[c['source']].pages[h['page']-1].extract_text() or '').split())
        assert pages[cle][h['char_start']:h['char_end']] == h['text'], c['id']
        empreinte = hashlib.sha256(json.dumps([h['document_sha256'], h['text']], ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:10]
        assert h['chunk_id'].endswith('::'+empreinte), c['id']
        assert preuve['extrait'].strip() and preuve['extrait'] in h['text'], c['id']
        assert str(g.value(DD[c['id']], DD.citation)) == preuve['extrait']
        assert str(g.value(DD[c['id']], DD.idPassage)) == h['chunk_id']
        assert int(g.value(DD[c['id']], DD.pagePDF)) == h['page']
        assert g.value(DD[c['id']], DD.source) == DD[c['source']]
    formes = Graph().parse(RACINE/'ontologie/contraintes.ttl')
    conforme, _, rapport = validate(g, shacl_graph=formes, inference='rdfs')
    assert conforme, rapport
    negatif = Graph(); negatif += g
    negatif.remove((DD[constats[0]['id']], DD.source, None))
    assert not validate(negatif, shacl_graph=formes, inference='rdfs')[0], 'Source manquante non détectée.'
    infere = Graph(); infere += g
    source_exemple = DD[constats[0]['source']]
    infere.remove((source_exemple, RDF.type, DD.Publication))
    DeductiveClosure(OWLRL_Semantics).expand(infere)
    assert (source_exemple, RDF.type, DD.Publication) in infere, 'Inférence depuis la portée de source attendue.'
    classes = [DD[p['id']] for p in resultat['propositions'] if p['nature'] == 'classe']
    for a, b in combinations(classes, 2):
        assert not (set(infere.subjects(RDF.type, a)) & set(infere.subjects(RDF.type, b))), (a, b)
    bilan = [f'{len(pubs)} PDF : empreintes et pagination vérifiées.',
             f'{len(constats)} constats : passages, offsets, citations et provenance vérifiés dans les PDF.',
             'SHACL conforme ; contrôle négatif sans source refusé.',
             'Inférence OWL 2 RL depuis la portée de source vérifiée ; catégories disjointes sans recoupement.']
    sortie = RACINE/'resultats/sparql'; sortie.mkdir(parents=True, exist_ok=True)
    for fichier in sorted((RACINE/'requetes').glob('*.rq')):
        reponse = g.query(fichier.read_text()); lignes = list(reponse)
        if fichier.stem.startswith('scenario-') and not lignes:
            raise ValueError(f'Scénario sans données : {fichier.name}. Revoir les passages et la génération.')
        with (sortie/(fichier.stem+'.csv')).open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.writer(f); w.writerow(str(v) for v in reponse.vars)
            w.writerows([[str(v).removeprefix(str(DD)) if v is not None else '' for v in ligne] for ligne in lignes])
        bilan.append(f'{fichier.name} : {len(lignes)} lignes.')
        if fichier.stem.startswith('scenario-'):
            illustrer_scenario(g, lignes, fichier.stem)
    bilan += [f'{len(g)} triplets ; résultats SPARQL dans resultats/sparql/.',
              'Une absence dans ce graphe signifie non documenté ici, pas impossible dans le monde.',
              'Le brouillon technique ne constitue pas une validation scientifique humaine.']
    (RACINE/'documentation/validation.txt').write_text('\n'.join(bilan)+'\n')
    print('\n'.join(bilan))


if __name__ == '__main__':
    verifier()
