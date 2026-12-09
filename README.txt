IA03 — Conception moléculaire par IA : RAG et API Gemini

Le pipeline est décrit dans pipeline.ipynb : PDF → passages → recherche → Gemini →
brouillon OWL rempli → consultations SPARQL et deux scénarios d’utilisation.

Installation et configuration

  python3 -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt

Copier .env.example vers .env, puis renseigner GEMINI_API_KEY et GEMINI_MODEL.
Création d’une clé API : https://aistudio.google.com/apikey.
Le fichier .env contient la configuration locale et est ignoré par Git.
Le modèle .env.example ne contient aucune clé.
Sous Windows, remplacer .venv/bin/python par .venv\Scripts\python.exe.

  .venv/bin/python -m jupyter lab pipeline.ipynb

Exécuter les cellules dans l’ordre avec le Python de cet environnement.
Les poids MiniLM sont téléchargés au premier lancement. Les passages choisis
sont envoyés à Gemini ; extraction, embeddings, index et SPARQL restent locaux.
Une nouvelle génération consomme le quota de la clé configurée.

Pour réinitialiser l’exécution, définir NETTOYER=True dans la cellule dédiée,
l’exécuter une fois, puis rétablir False. Cette opération supprime les sorties,
dont les décisions de révision, et l’index calculé. Les PDF, la configuration
locale et les poids du modèle sont conservés.
Une réponse Gemini peut être réutilisée lorsque le modèle, le prompt et le
contexte sont identiques. Une réponse invalide doit être examinée avant tout
nouvel appel.

Organisation

  articles/          31 PDF retenus.
  donnees/           Catalogue, cinq questions, annotations et gabarit du modèle.
  resultats/rag/     Contextes, prompt, réponse brute Gemini, candidats et décisions.
  resultats/sparql/  Réponses CSV aux cinq CQs et aux deux scénarios.
  ontologie/         Un OWL rempli et les contraintes SHACL.
  graphe/            Schéma et deux scénarios remplis en Mermaid.
  requetes/          Consultations SPARQL.
  scripts/           Appel Gemini, conversion OWL et vérifications.
  documentation/    Rapport, scénarios, validation et tutoriel original.

Stockage et scénarios

Le fichier OWL conserve les classes, propriétés et individus ; il s’ouvre dans
Protégé. RDFLib charge ce fichier et exécute les consultations SPARQL.
Les fichiers JSON et CSV conservent la provenance de la génération.

1. Choisir une approche à partir des représentations 3D décrites.
2. Examiner les applications et leurs validations expérimentales rapportées.

Chaque scénario a une consultation, un CSV, un graphe Mermaid et une description
avec les résultats effectivement trouvés dans documentation/scenarios-utilisation.txt.

Brouillon et relecture

Gemini propose des définitions et des constats associés à des références de
passages. Les citations sont copiées depuis les textes indexés ; les contrôles
vérifient la structure, les sources et les relations. Le résultat initial porte
le statut de brouillon, soumis à validation scientifique. Chaque proposition
et constat est marqué a_revoir dans resultats/rag/decisions.csv.

Après relecture : renseigner décision, justification et auteur, puis mettre
VERSION_REVISEE=True dans la cellule de construction. Les rejets d’éléments du
gabarit nécessitent d’adapter les contraintes et consultations. Cette distinction
reprend la séparation du tutoriel entre proposition du LLM et décision humaine.

Après exécution du notebook, reconstruire le brouillon et vérifier avec :

  .venv/bin/python scripts/construire.py
  .venv/bin/python scripts/verifier.py

Documentation officielle de l’API utilisée :
https://ai.google.dev/gemini-api/docs/quickstart
https://ai.google.dev/gemini-api/docs/structured-output
