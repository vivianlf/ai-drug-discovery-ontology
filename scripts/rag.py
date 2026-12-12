"""Existing RAG pipeline: retrieve evidence in memory; only models and indexes use a local cache."""
from pathlib import Path
import csv
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts/enseignant'))
from rag_complet import pipeline as p


def retrieve():
    cache = ROOT/'.cache-rag'
    cache.mkdir(exist_ok=True)
    os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    with (ROOT/'donnees/publications.csv').open(encoding='utf-8-sig', newline='') as f:
        pubs = [r for r in csv.DictReader(f) if r['etat']=='disponible']
    assert len(pubs)==5, 'The example catalog must contain exactly the five selected articles.'
    sources = [dict(source_id=r['identifiant'],title=r['titre_original'],
        location='../'+r['fichier'],format='pdf',document_date=r['annee'],
        text_status='PDF local fourni ; texte extrait automatiquement',url=r['url']) for r in pubs]
    (cache/'sources.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2)+'\n')
    extraction = p.acquerir(cache/'sources.json',cache,reseau=False)
    hashes = {r['identifiant']:r['sha256'] for r in pubs}
    assert all(d['document_sha256']==hashes[d['source_id']] for d in extraction['documents'])
    texts = p.nettoyer(extraction)
    model,info = p.charger_modele(cache,reseau=not (cache/'modele.json').exists(),
        revision='e8f8c211226b894fcb81acc59f3b34ba3efd5f42')
    chunks = p.decouper_tokens(texts,model,taille=90,chevauchement=20)
    vectors,signature = p.encoder(chunks,model,info,cache)
    client,collection = p.index_persistant(chunks,vectors,signature,cache)
    lexical = p.lexical_index(chunks)
    runs = {}
    for spec in p.lire(ROOT/'donnees/scenarios.json'):
        contexts = {}
        searches = [('question',spec['question'],None,8)]
        searches += [(s['id'],s['query'],s['sources'],s.get('k',5)) for s in spec['searches']]
        for name,question,source_ids,k in searches:
            hits = p.rechercher(question,model,collection,chunks,lexical,k=k,
                mode='hybride',source_ids=source_ids,candidats=40)
            for h in hits:
                for key in ('raw_file','acquired_at','copied_at'):
                    h.pop(key,None)
            contexts[name] = p.contexte(dict(id=name,question=question,
                objectif_ontologique=spec['question']),hits,budget_mots=1800)
        runs[spec['id']] = dict(id=spec['id'],question=spec['question'],contexts=contexts,
            retrieved_sources=sorted({h['source_id'] for c in contexts.values() for h in c['hits']}))
    return runs


if __name__=='__main__':
    for sid,run in retrieve().items():
        print(sid,run['question'])
        print('Retrieved sources:',', '.join(run['retrieved_sources']))
