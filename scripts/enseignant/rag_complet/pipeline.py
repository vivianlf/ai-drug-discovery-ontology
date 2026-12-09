"""Petites fonctions lisibles du notebook RAG complet. Aucun appel à un LLM."""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from rag_pas_a_pas import rag

MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def digest(value):
    data = value if isinstance(value, bytes) else json.dumps(
        value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def lire(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sauver(path, value):
    """Versionner les productions ; ne pas écraser un essai précédent."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    target, n = path, 2
    while target.exists():
        target = path.with_name(f"{path.stem}_{n}{path.suffix}")
        n += 1
    text = value if isinstance(value, str) else json.dumps(
        value, ensure_ascii=False, indent=2) + "\n"
    with target.open("x", encoding="utf-8") as f:
        f.write(text)
    return target


def acquerir(registre, cache, reseau=True, preferer_archives=True):
    """Copies de référence, URL ou fichiers locaux ; octets vérifiés, sans crawl.

    Une archive déclarée est prioritaire par défaut. Le mode web doit être
    demandé explicitement ; il ne se rabat jamais silencieusement sur l'archive.
    """
    registre, cache = Path(registre), Path(cache)
    sources = lire(registre)
    if not isinstance(sources, list) or not sources:
        raise ValueError("Registre de sources non vide requis.")
    ids = [s["source_id"] for s in sources]
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r"[A-Za-z][\w-]*", s) for s in ids):
        raise ValueError("Identifiants de sources uniques et simples requis.")
    docs = []
    for source in sources:
        location = source["location"]
        remote = urlparse(location).scheme in ("https", "http")
        archive = source.get("archive") if preferer_archives else None
        key = digest(source)[:20]
        manifest = cache / "acquisitions" / f"{key}.json"
        if remote and not archive and manifest.exists():
            m = lire(manifest)
            raw = cache / m["raw_relative"]
            data = raw.read_bytes()
            if digest(data) != m["document_sha256"]:
                raise ValueError(f"Cache modifié : {raw}. Utiliser un nouveau cache.")
        else:
            if archive:
                original = (registre.parent / archive["location"]).resolve()
                if not original.is_file():
                    raise FileNotFoundError(f"Archive de référence absente : {original}. "
                                            "Réextraire la distribution complète.")
                data = original.read_bytes()
                if digest(data) != archive["sha256"]:
                    raise ValueError(f"Archive de référence modifiée : {original}. "
                                     "Réextraire la distribution ; aucun téléchargement de remplacement.")
                final_url = archive.get("resolved_url", location)
            elif remote:
                if not reseau:
                    raise FileNotFoundError(f"{source['source_id']} absent du cache ; activer RESEAU.")
                req = Request(location, headers={"User-Agent": "UTC-Ontology-Tutorial/2.0"})
                with urlopen(req, timeout=60) as response:
                    data = response.read(32 * 1024 * 1024 + 1)
                    final_url = response.url
            else:
                data = (registre.parent / location).resolve().read_bytes()
                final_url = None
            if len(data) > 32 * 1024 * 1024:
                raise ValueError("Document supérieur à 32 Mo ; préparer un extrait local.")
            sha = digest(data)
            relative = f"originaux/{source['source_id']}_{sha[:12]}.{source['format']}"
            raw = cache / relative
            raw.parent.mkdir(parents=True, exist_ok=True)
            if not raw.exists():
                raw.write_bytes(data)
            if digest(raw.read_bytes()) != sha:
                raise ValueError(f"Collision de cache : {raw}.")
            m = {**source, "url": location if remote else source.get("url", ""),
                 "resolved_url": final_url, "document_sha256": sha,
                 "raw_relative": relative,
                 "mode_acquisition": "archive_reference" if archive else ("web" if remote else "fichier_local"),
                 "acquired_at": archive["acquired_at"] if archive else datetime.now(timezone.utc).isoformat()}
            if archive:
                m["copied_at"] = datetime.now(timezone.utc).isoformat()
            if remote and not archive:
                sauver(manifest, m)
        m.setdefault("mode_acquisition", "web" if remote else "fichier_local")
        selected = data
        if source.get("css_selector"):
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(data, "html.parser")
            nodes = soup.select(source["css_selector"])
            if not nodes:
                raise ValueError(f"Sélecteur HTML absent pour {source['source_id']} ; inspecter la page.")
            selected = ("<main>" + "".join(map(str, nodes)) + "</main>").encode("utf-8")
        units, warnings = rag.extraire_texte(selected, source["format"])
        for i, u in enumerate(units, 1):
            u["unit_id"] = f"{source['source_id']}::u{i:04d}"
        # Empreinte de la séquence des textes extraits AVANT nettoyage (pas un hash « sémantique »).
        texte_sha256 = digest([u["text"] for u in units])
        docs.append({**m, "texte_sha256": texte_sha256,
                     "raw_file": str(raw.resolve()), "units": units, "warnings": warnings})
    return {"documents": docs}


def nettoyer(extraction, min_caracteres=45):
    """Retirer seulement les doublons exacts par document et blocs très courts."""
    documents, journal = [], []
    for doc in extraction["documents"]:
        seen, units = set(), []
        for unit in doc["units"]:
            text = unit["text"]
            motif = "doublon exact" if text in seen else (
                "bloc court à examiner" if len(text) < min_caracteres else None)
            seen.add(text)
            if motif:
                journal.append({"source_id": doc["source_id"], "unit_id": unit["unit_id"],
                                "locator": unit["locator"], "motif": motif, "text": text})
            else:
                units.append(unit)
        documents.append({**doc, "units": units,
                          "texte_retenu_sha256": digest([u["text"] for u in units])})
    if not any(d["units"] for d in documents):
        raise ValueError("Aucun texte après nettoyage.")
    return {"documents": documents, "journal": journal}


def charger_modele(cache, reseau=True, revision=None):
    """Figer le commit public la première fois, réutiliser le snapshot local ensuite."""
    from huggingface_hub import HfApi
    from sentence_transformers import SentenceTransformer
    from importlib.metadata import version
    cache = Path(cache)
    manifest = cache / "modele.json"
    if manifest.exists() and revision is None:
        info = lire(manifest)
    else:
        if revision is None:
            if not reseau:
                raise FileNotFoundError("Modèle absent. Première exécution avec RESEAU=True.")
            revision = HfApi().model_info(MODEL_ID).sha
        info = {"model_id": MODEL_ID, "revision": revision}
    model = SentenceTransformer(info["model_id"], revision=info["revision"],
                               cache_folder=str(cache / "modeles"), device="cpu",
                               local_files_only=not reseau)
    info = {**info, "max_seq_length": model.max_seq_length,
            "dimensions": (model.get_embedding_dimension() if hasattr(model, "get_embedding_dimension")
                           else model.get_sentence_embedding_dimension()),
            "sentence_transformers": version("sentence-transformers"),
            "transformers": version("transformers"), "normalisation": "L2"}
    if not manifest.exists():
        sauver(manifest, info)
    return model, info


def decouper_tokens(extraction, model, taille=90, chevauchement=20):
    """Fenêtres du tokenizer réel ; garder les sous-chaînes et offsets du texte extrait."""
    tokenizer = model.tokenizer
    limite = model.max_seq_length - tokenizer.num_special_tokens_to_add(pair=False)
    if not tokenizer.is_fast:
        raise ValueError("Tokenizer rapide nécessaire pour les offsets de caractères.")
    if not 0 <= chevauchement < taille <= limite:
        raise ValueError(f"Exiger 0 <= chevauchement < taille <= {limite}.")
    chunks = []
    for doc in extraction["documents"]:
        meta = {k: v for k, v in doc.items() if k not in ("units", "warnings")}
        for unit in doc["units"]:
            text = unit["text"]
            offsets = tokenizer(text, add_special_tokens=False, truncation=False, verbose=False,
                                return_offsets_mapping=True)["offset_mapping"]
            debut = 0
            while debut < len(offsets):
                fin = min(debut + taille, len(offsets))
                a, b = offsets[debut][0], offsets[fin - 1][1]
                morceau = text[a:b]
                # Le début au milieu d'un mot peut modifier la tokenisation : le vérifier.
                while len(tokenizer(morceau, add_special_tokens=True, verbose=False)["input_ids"]) > model.max_seq_length:
                    fin -= 1
                    b = offsets[fin - 1][1]
                    morceau = text[a:b]
                chunk_id = f"{unit['unit_id']}::{a}-{b}::{digest([doc['document_sha256'], morceau])[:10]}"
                chunks.append({**meta, "chunk_id": chunk_id, "unit_id": unit["unit_id"],
                               "locator": unit["locator"], "page": unit.get("page", 0),
                               "char_start": a, "char_end": b, "text": morceau,
                               "n_tokens": len(tokenizer(morceau, verbose=False)["input_ids"])})
                if fin == len(offsets):
                    break
                debut = max(debut + 1, fin - chevauchement)
    if not chunks:
        raise ValueError("Corpus vide.")
    return chunks


def encoder(chunks, model, info, cache):
    import numpy as np
    signature = digest({"modele": info, "passages": [(c["chunk_id"], c["text"]) for c in chunks]})
    target = Path(cache) / "vecteurs" / f"{signature}.npy"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        vectors = np.load(target, allow_pickle=False)
    else:
        vectors = model.encode([c["text"] for c in chunks], batch_size=32,
                               normalize_embeddings=True, show_progress_bar=True)
        np.save(target, vectors, allow_pickle=False)
    if vectors.shape != (len(chunks), info["dimensions"]) or not np.isfinite(vectors).all():
        raise ValueError("Cache de vecteurs incompatible.")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError("Vecteurs non normalisés.")
    return vectors, signature


def index_persistant(chunks, vectors, signature, cache):
    import chromadb
    from chromadb.config import Settings
    client = chromadb.PersistentClient(path=str(Path(cache) / "chroma"),
                                      settings=Settings(anonymized_telemetry=False))
    collection = client.get_or_create_collection(
        name="utc_" + signature[:40], embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"signature": signature})
    if collection.metadata.get("signature") != signature:
        raise ValueError("Signature de collection incompatible.")
    if collection.count() != len(chunks):
        for start in range(0, len(chunks), 1000):
            batch = chunks[start:start + 1000]
            collection.upsert(
                ids=[c["chunk_id"] for c in batch],
                documents=[c["text"] for c in batch],
                embeddings=vectors[start:start + 1000].tolist(),
                metadatas=[{k: c[k] for k in ("source_id", "unit_id", "page",
                           "document_sha256", "locator", "char_start", "char_end")} for c in batch])
    if collection.count() != len(chunks):
        raise ValueError("Nombre de passages incompatible.")
    return client, collection


def lexical_index(chunks):
    return rag.indexer({"chunks": chunks, "warnings": []})


def rechercher(question, model, collection, chunks, lexical, k=5, mode="hybride",
               source_ids=None, candidats=20):
    """TF-IDF, cosinus dense ou fusion des rangs RRF ; aucune évaluation injectée."""
    import numpy as np
    if not question.strip() or k < 1:
        raise ValueError("Question non vide et k >= 1 requis.")
    if mode not in ("lexical", "dense", "hybride"):
        raise ValueError("Mode de recherche inconnu.")
    verifier_filtres(chunks, source_ids)
    admissibles = [c for c in chunks if source_ids is None or c["source_id"] in source_ids]
    if not admissibles:
        return []
    byid = {c["chunk_id"]: c for c in admissibles}
    n = min(max(k, candidats), len(admissibles))
    dense, sparse = [], []
    if mode in ("dense", "hybride"):
        if len(model.tokenizer(question, verbose=False)["input_ids"]) > model.max_seq_length:
            raise ValueError("Requête trop longue pour ce modèle ; formuler des sous-requêtes.")
        q = model.encode([question], normalize_embeddings=True)
        where = None if source_ids is None else {"source_id": {"$in": source_ids}}
        result = collection.query(query_embeddings=q.tolist(), n_results=n,
                                  where=where, include=["distances"])
        dense = [(sid, float(np.clip(1 - d, -1, 1)))
                 for sid, d in zip(result["ids"][0], result["distances"][0])]
    if mode in ("lexical", "hybride"):
        q = rag.vectoriser(question, lexical["idf"])
        for c, vector in zip(lexical["chunks"], lexical["vectors"]):
            if c["chunk_id"] in byid:
                score = sum(value * vector.get(term, 0) for term, value in q.items())
                if score > 0:
                    sparse.append((c["chunk_id"], score))
        sparse = sorted(sparse, key=lambda x: (-x[1], x[0]))[:n]
    if mode == "hybride":
        scores = defaultdict(float)
        for ranking in (dense, sparse):
            for rank, (sid, _) in enumerate(ranking, 1):
                scores[sid] += 1 / (60 + rank)
        selected = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]
    else:
        selected = (dense if mode == "dense" else sparse)[:k]
    return [{**byid[sid], "score": score, "mode": mode,
             "rang_dense": next((i for i, (s, _) in enumerate(dense, 1) if s == sid), None),
             "rang_lexical": next((i for i, (s, _) in enumerate(sparse, 1) if s == sid), None)}
            for sid, score in selected]


def contexte(cq, hits, budget_mots=650):
    """Budget des seuls passages en mots ; jamais présenté comme tokens du LLM."""
    kept, dropped, total = [], [], 0
    for hit in hits:
        n = len(hit["text"].split())
        if total + n <= budget_mots:
            kept.append(hit)
            total += n
        else:
            dropped.append(hit["chunk_id"])
    return {"cq": {k: cq[k] for k in ("id", "question", "objectif_ontologique")},
            "hits": kept, "budget_mots": budget_mots, "mots_passages": total,
            "passages_ecartes": dropped}


def verifier_filtres(chunks, source_ids):
    """Un filtre périmé est une erreur de configuration, pas une absence de preuve."""
    if source_ids is None:
        return
    disponibles = {c["source_id"] for c in chunks}
    if (not isinstance(source_ids, (list, tuple)) or not source_ids
            or any(not isinstance(s, str) for s in source_ids)):
        raise ValueError("Filtre : liste non vide d'identifiants requise ; None désactive le filtre.")
    absentes = set(source_ids) - disponibles
    if absentes:
        raise ValueError(f"Filtre documentaire invalide : {sorted(absentes)} absent(s) du corpus indexé. "
                         f"Sources disponibles : {sorted(disponibles)}. Adapter FILTRES_CQ (N1 et N24) "
                         "ou vérifier le nettoyage si la source ne contient plus aucun passage.")


def evaluer(hits, gold, chunks, k=5):
    """Rappel des preuves annotées, précision des passages, rang du premier pertinent."""
    # Une preuve est un court extrait humain indépendant du découpage.
    # Seul un passage contenant cet extrait entier compte : ne pas confondre page et preuve.
    def couvre(c, preuve):
        return c["source_id"] == preuve["source_id"] and preuve["extrait"] in c["text"]
    if k < 1 or len(hits) > k:
        raise ValueError("Préciser le k demandé au moteur, supérieur ou égal au nombre de résultats.")
    base = {"k": k, "nombre_retourne": len(hits), "precision_a_k": None,
            "precision_max_a_k": None, "passages_pertinents_corpus": None,
            "toutes_preuves_retrouvees": None}
    if not gold["preuves"]:
        return {**base, "statut": "absence attendue — examiner l'abstention", "precision": None,
                "rappel_preuves": None, "reciprocal_rank": None,
                "nombre_retourne": len(hits)}
    if not all(any(couvre(c, p) for c in chunks) for p in gold["preuves"]):
        return {**base, "statut": "annotation absente du corpus découpé — revoir extraction ou découpage",
                "precision": None, "rappel_preuves": None, "reciprocal_rank": None}
    pertinent = [any(couvre(h, p) for p in gold["preuves"]) for h in hits]
    recalled = sum(any(couvre(h, p) for h in hits) for p in gold["preuves"])
    nombre_pertinents = sum(any(couvre(c, p) for p in gold["preuves"]) for c in chunks)
    return {**base, "statut": "évaluable", "precision": sum(pertinent) / len(hits) if hits else 0,
            "precision_a_k": sum(pertinent) / k,
            "precision_max_a_k": min(k, nombre_pertinents) / k,
            "passages_pertinents_corpus": nombre_pertinents,
            "toutes_preuves_retrouvees": recalled == len(gold["preuves"]),
            "rappel_preuves": recalled / len(gold["preuves"]),
            "reciprocal_rank": next((1 / i for i, ok in enumerate(pertinent, 1) if ok), 0)}


def erreurs_decisions(reponse, ctx, decisions):
    """Aucune décision implicite. La justification du sens reste humaine."""
    rapport = rag.controler_reponse(reponse, ctx)
    errors = list(rapport["erreurs"])
    expected = set(range(len(reponse.get("affirmations", []))))
    indices = [d.get("affirmation") for d in decisions]
    if len(indices) != len(set(indices)) or set(indices) != expected:
        errors.append("Une décision unique pour chaque affirmation est requise.")
    for d in decisions:
        if d.get("decision") not in ("accepter", "rejeter", "a_revoir"):
            errors.append("Décision inconnue.")
        if not str(d.get("justification", "")).strip():
            errors.append("Justification humaine requise.")
    return errors
