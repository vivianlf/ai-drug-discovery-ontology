"""Contrôles pédagogiques des propositions et preuves ; ne construit aucun schéma."""
import re
import json
import unicodedata
from rdflib import RDF


def lire_json_llm(texte):
    """Accepter un objet nu ou un unique bloc Markdown ; ne jamais réparer son contenu."""
    contenu = texte.strip()
    balise = chr(96) * 3
    bloc = re.fullmatch(re.escape(balise) + r"(?:json)?\s*\n(.*?)\n" +
                        re.escape(balise), contenu, flags=re.DOTALL | re.IGNORECASE)
    if bloc:
        contenu = bloc.group(1)
    try:
        valeur = json.loads(contenu)
    except json.JSONDecodeError as e:
        return None, [f"JSON invalide, ligne {e.lineno}, colonne {e.colno} : {e.msg}. "
                      "Coller un objet JSON seul (ou un unique bloc Markdown json), sans commentaire."]
    if not isinstance(valeur, dict):
        return None, ["Objet JSON requis ; une liste ou une chaîne ne convient pas."]
    return valeur, []


def indice_typographique(extrait, texte):
    """Indication seulement : aucune citation n'est acceptée après normalisation."""
    def normaliser(s):
        return " ".join(unicodedata.normalize("NFKC", s).translate(
            str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})).split())
    if isinstance(extrait, str) and extrait.strip() and normaliser(extrait) in normaliser(texte):
        return (" Correspondance typographique possible (apostrophe ou espace insécable). "
                "Recopier l'extrait exact du passage indiqué, puis relire son sens ; "
                "cette indication ne valide pas la citation.")
    return ""


def controler_propositions(payload, contextes):
    """La présence d'une citation ne valide ni la définition ni un axiome proposé."""
    erreurs = []
    if not isinstance(payload, dict) or not isinstance(payload.get("propositions"), list):
        return ["Objet JSON avec une liste propositions requis."]
    if not payload["propositions"]:
        return ["Liste propositions vide : proposer au moins un candidat avant de construire le modèle."]
    ids = set()
    for proposition in payload["propositions"]:
        if not isinstance(proposition, dict):
            erreurs.append("Chaque proposition doit être un objet.")
            continue
        identifiant = proposition.get("id")
        if not isinstance(identifiant, str) or not identifiant or identifiant in ids:
            erreurs.append("Identifiant de proposition absent ou dupliqué.")
        else:
            ids.add(identifiant)
        for champ, message in (("terme", "terme requis"), ("definition", "définition requise")):
            if not isinstance(proposition.get(champ), str) or not proposition[champ].strip():
                erreurs.append(f"{identifiant} : {message}.")
        if proposition.get("nature") not in ("classe", "individu", "relation", "valeur", "axiome"):
            erreurs.append(f"{identifiant} : nature inconnue.")
        if proposition.get("origine") not in ("document", "conception"):
            erreurs.append(f"{identifiant} : origine document ou conception requise.")
        cqs = proposition.get("cqs")
        if not isinstance(cqs, list) or not cqs or any(not isinstance(c, str) or c not in contextes for c in cqs):
            erreurs.append(f"{identifiant} : CQs inconnues ou absentes.")
            continue
        passages = {h["chunk_id"]: h for cq in cqs for h in contextes[cq]["hits"]}
        preuves = proposition.get("preuves", [])
        if not isinstance(preuves, list):
            erreurs.append(f"{identifiant} : preuves doit être une liste.")
            continue
        if proposition.get("origine") == "document" and not preuves:
            erreurs.append(f"{identifiant} : constat documentaire sans preuve.")
        for preuve in preuves:
            if not isinstance(preuve, dict):
                erreurs.append(f"{identifiant} : preuve invalide.")
                continue
            chunk_id = preuve.get("chunk_id")
            h = passages.get(chunk_id) if isinstance(chunk_id, str) else None
            extrait = preuve.get("extrait")
            if h is None or not isinstance(extrait, str) or not extrait.strip() or extrait not in h["text"]:
                indice = indice_typographique(extrait, h["text"]) if h else ""
                erreurs.append(f"{identifiant} : citation absente du contexte de ses CQs." + indice)
    return erreurs


def controler_decisions(propositions, decisions):
    """Un candidat n'est pas accepté par défaut, y compris après un contrôle technique."""
    attendu = {p["id"] for p in propositions}
    if not isinstance(decisions, list):
        return ["Liste de décisions requise."]
    vus, erreurs = set(), []
    for d in decisions:
        if not isinstance(d, dict):
            erreurs.append("Décision invalide.")
            continue
        identifiant = d.get("proposition")
        if not isinstance(identifiant, str):
            erreurs.append("Identifiant de proposition textuel requis dans la décision.")
            continue
        if identifiant not in attendu or identifiant in vus:
            erreurs.append("Proposition inconnue ou décision dupliquée.")
        vus.add(identifiant)
        if d.get("decision") not in ("accepter", "rejeter", "a_revoir"):
            erreurs.append(f"{identifiant} : décision inconnue.")
        if not isinstance(d.get("justification"), str) or not d["justification"].strip():
            erreurs.append(f"{identifiant} : justification requise.")
    if vus != attendu:
        erreurs.append("Une décision explicite est nécessaire pour chaque proposition.")
    return erreurs


def exiger_conception_valide(payload, contextes, decisions, justification, personnelle):
    """Recontrôler avant construction/export, même si l'étudiant saute une cellule."""
    erreurs = controler_propositions(payload, contextes)
    if not erreurs:
        erreurs += controler_decisions(payload["propositions"], decisions)
    if not erreurs and any(d["decision"] == "a_revoir" for d in decisions):
        erreurs.append("Résoudre les décisions a_revoir.")
    if personnelle and not justification.strip():
        erreurs.append("Adapter les catalogues puis renseigner JUSTIFICATION_ADAPTATION_UTC.")
    if erreurs:
        raise ValueError("Construction/export suspendu : reprendre N18.2–19.1. " + " ; ".join(erreurs))


def preuve_retrouvee(contextes, cq_id, source_id, extrait):
    """Pas de secours par les annotations : chercher dans le contexte effectivement transmis."""
    candidats = [h for h in contextes[cq_id]["hits"]
                 if h["source_id"] == source_id and extrait in h["text"]]
    if not candidats:
        raise ValueError(f"{cq_id} : preuve absente du contexte. Revoir recherche/budget avant le peuplement.")
    # Parmi les fenêtres déjà transmises, conserver davantage de contexte autour de l'ancre.
    h = max(candidats, key=lambda c: len(c["text"]))
    return {"cq": cq_id, "chunk_id": h["chunk_id"], "extrait": extrait,
            "source_id": source_id, "locator": h["locator"], "document_sha256": h["document_sha256"]}


def verifier_provenance(graphe, contextes, vocabulaire, proprietes_factuelles):
    """Contrôle des triplets, des sources et des extraits, pas de leur implication sémantique."""
    passages = {h["chunk_id"]: h for ctx in contextes.values() for h in ctx["hits"]}
    couverts = set()
    assertions = list(graphe.subjects(RDF.type, RDF.Statement))
    for assertion in assertions:
        def unique(pred):
            valeurs = list(graphe.objects(assertion, pred))
            if len(valeurs) != 1:
                raise ValueError(f"{assertion} : une valeur attendue pour {pred}.")
            return valeurs[0]
        sujet, predicat, objet = (unique(p) for p in (RDF.subject, RDF.predicate, RDF.object))
        triplet = sujet, predicat, objet
        if triplet not in graphe:
            raise ValueError("Une assertion réifiée n'a pas son triplet affirmé.")
        passage = passages.get(str(unique(vocabulaire.chunkId)))
        extrait = str(unique(vocabulaire.extraitFiche))
        if passage is None or not extrait.strip() or extrait not in passage["text"]:
            raise ValueError("Citation absente des contextes.")
        if unique(vocabulaire.selonDocument) != vocabulaire[passage["source_id"]]:
            raise ValueError("Document et passage incohérents.")
        if not str(unique(vocabulaire.justification)).strip():
            raise ValueError("Justification absente.")
        couverts.add(triplet)
    attendus = {triple for prop in proprietes_factuelles for triple in graphe.triples((None, prop, None))}
    if attendus - couverts:
        raise ValueError("Un fait attendu ne possède pas d'assertion sourcée.")
    return len(assertions)


def verifier_catalogue(classes, relations):
    """Éviter les IRI dupliquées, définitions manquantes et extrémités indéfinies."""
    noms = [c["iri"] for c in classes]
    props = [r["iri"] for r in relations]
    if len(set(noms + props)) != len(noms + props):
        raise ValueError("IRI de classe/propriété dupliquée dans le catalogue.")
    for entree in classes + relations:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", entree["iri"]):
            raise ValueError("Nom local d'IRI invalide.")
        if not all(str(entree.get(c, "")).strip() for c in ("definition", "decision")):
            raise ValueError("Définition et décision de conception requises.")
    for relation in relations:
        if relation["domaine"] not in noms:
            raise ValueError("Domaine inconnu.")
        if relation["type"] == "objet" and relation["portee"] not in noms:
            raise ValueError("Portée objet inconnue.")
        if relation["type"] not in ("objet", "donnees"):
            raise ValueError("Type de propriété inconnu.")
        if relation["type"] == "donnees" and relation["portee"] not in ("decimal", "string"):
            raise ValueError("Type de données non pris en charge dans ce prototype.")
