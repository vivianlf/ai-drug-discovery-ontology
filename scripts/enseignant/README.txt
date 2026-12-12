Original teacher-provided RAG modules, reused without modification:

  rag_complet/pipeline.py — extraction, embeddings, Chroma and hybrid retrieval.
  rag_pas_a_pas/rag.py    — normalization, PDF extraction and lexical retrieval.

The current workflow uses scripts/rag.py and pipeline.ipynb. Passages are returned
in memory; extraction, model weights and indexes use only the local Git-ignored
cache. Original French comments are retained.
