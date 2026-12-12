IA03 — AI-driven molecular design ontology

The current ontology contains 17 domain classes and 14 object properties.
ModelArchitecture, the Molecule hierarchy and BiologicalTarget are temporarily
excluded. MolecularDesign already expresses the general design task;
OptimizationObjective represents concrete goals such as improving QED or
synthetic accessibility. No separate research-objective class is introduced.

The populated examples use five articles:
  P10 REINVENT4; P17 MolGAN; P18 MolDQN; P19 TargetDiff; P20 DiffLinker.
The complete library of 31 PDFs remains available in articles/.

  ontologie/  Main OWL file and SHACL constraints; the project's data source.
  graphe/     Class diagram and two scenarios, with individuals and source pages.
  articles/   Complete article library, preserved.
  donnees/    Five-article example catalog and RAG questions.
  scripts/    RAG, optional Gemini, graph generation and OWL validation.

The scenario graphs show assertions present in OWL. Classes appear in node
labels; Pxx p.N identifies evidence recorded in axiom annotations. Scenario 1
connects structure-based design tasks to models, methods, representations and
datasets. Scenario 2 connects reinforcement learning and molecular optimization
to objectives, properties and constraints. The ontology retains source quotes
and page references. Scientific interpretation remains a draft for human review.

Setup and usage:

  python3 -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
  .venv/bin/python -m jupyter lab pipeline.ipynb

  .venv/bin/python scripts/rag.py
  .venv/bin/python scripts/desenhar.py
  .venv/bin/python scripts/verifier.py

Edit the ontology in Protege and run draw_diagram.py to update the three graphs.
The existing MiniLM/Chroma RAG returns passages in memory. Only the local model,
extraction and index cache is written; no query, report or result files are
created. The example catalog selects five articles without removing other PDFs.

Gemini remains optional. Configure .env from .env.example and explicitly run
scripts/generer.py to call the API. It returns an answer in memory and does not
modify the ontology. The default workflow does not call Gemini.

On Windows, use .venv\Scripts\python.exe. The first run downloads MiniLM;
subsequent runs reuse the local cache, which is ignored by Git.
