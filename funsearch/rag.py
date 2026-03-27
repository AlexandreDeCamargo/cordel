"""RAG module for XC functional discovery.

Ingests DFT/XC papers (PDFs), extracts and chunks text, builds a local
vector database, and retrieves relevant context for FunSearch prompts.

Usage (standalone — preview what the LLM would see):

    # 1. Ingest papers into the knowledge base
    python -m funsearch.rag ingest papers/

    # 2. Preview retrieved chunks for a query
    python -m funsearch.rag query "exchange correlation functional rho^(1/3)"

    # 3. Preview what would be injected into a FunSearch prompt
    python -m funsearch.rag preview

    # 4. Show all chunks from a specific paper
    python -m funsearch.rag show papers/perdew_pbe_1996.pdf
"""
import argparse
import glob
import json
import os
import re
import textwrap
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

_DEFAULT_DB_DIR = os.path.join(os.path.dirname(__file__), '..', 'xc_papers_db')
_DEFAULT_PAPERS_DIR = os.path.join(os.path.dirname(__file__), '..', 'papers')

# Keywords that signal a chunk is about functional forms / equations
_XC_KEYWORDS = [
    r'rho\^',
    r'\\rho',
    r'exchange.correlation',
    r'xc\s',
    r'e_xc',
    r'functional\sform',
    r'energy\sdensity',
    r'local\sdensity\sapprox',
    r'LDA',
    r'GGA',
    r'meta.GGA',
    r'gradient\sexpansion',
    r'Dirac\sexchange',
    r'Slater\sexchange',
    r'VWN',
    r'PBE',
    r'B88',
    r'Becke',
    r'LYP',
    r'SCAN',
    r'correlation\senergy',
    r'exchange\senergy',
    r'Wigner.Seitz',
    r'r_s',
    r'Lieb.Oxford',
    r'uniform\selectron\sgas',
    r'homogeneous\selectron\sgas',
    r'kinetic\senergy\sdensity',
    r'reduced\sgradient',
]

_XC_PATTERN = re.compile('|'.join(_XC_KEYWORDS), re.IGNORECASE)


# ---------------------------------------------------------------------------
# PDF text extraction
# ---------------------------------------------------------------------------

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract all text from a PDF file."""
    try:
        import pymupdf
    except ImportError:
        raise ImportError(
            'pymupdf is required for PDF extraction. '
            'Install it with: pip install pymupdf'
        )

    doc = pymupdf.open(pdf_path)
    pages = []
    for page in doc:
        text = page.get_text()
        if text.strip():
            pages.append(text)
    doc.close()
    return '\n\n'.join(pages)


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_text(
    text: str,
    chunk_size: int = 400,
    overlap: int = 80,
) -> list[str]:
    """Split text into overlapping word-based chunks."""
    words = text.split()
    if not words:
        return []

    chunks = []
    step = max(chunk_size - overlap, 1)
    for i in range(0, len(words), step):
        chunk = ' '.join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def score_chunk(chunk: str) -> int:
    """Score a chunk by how many XC-relevant keywords it contains."""
    return len(_XC_PATTERN.findall(chunk))


def filter_chunks(
    chunks: list[str],
    min_score: int = 2,
) -> list[tuple[str, int]]:
    """Keep only chunks with enough XC-relevant content.

    Returns list of (chunk_text, relevance_score).
    """
    scored = [(c, score_chunk(c)) for c in chunks]
    return [(c, s) for c, s in scored if s >= min_score]


# ---------------------------------------------------------------------------
# Embedding + Vector DB
# ---------------------------------------------------------------------------

class KnowledgeBase:
    """Local vector database for XC functional knowledge.

    Uses sentence-transformers for embeddings and ChromaDB for storage.
    Falls back to a simple numpy-based store if ChromaDB is not available.
    """

    def __init__(self, db_dir: str = _DEFAULT_DB_DIR):
        self._db_dir = os.path.abspath(db_dir)
        os.makedirs(self._db_dir, exist_ok=True)
        self._use_chroma = False
        self._model = None
        self._collection = None

        # Fallback: numpy-based store
        self._np_store_path = os.path.join(self._db_dir, 'store.json')
        self._np_embeddings_path = os.path.join(self._db_dir, 'embeddings.npy')
        self._np_docs: list[dict] = []
        self._np_embeddings: np.ndarray | None = None

    def _load_model(self):
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                'sentence-transformers is required. '
                'Install with: pip install sentence-transformers'
            )
        print('Loading embedding model (all-MiniLM-L6-v2)...')
        self._model = SentenceTransformer('all-MiniLM-L6-v2')

    def _init_db(self):
        """Try ChromaDB, fall back to numpy store."""
        if self._collection is not None or self._np_docs:
            return

        try:
            import chromadb
            client = chromadb.PersistentClient(path=self._db_dir)
            self._collection = client.get_or_create_collection(
                'xc_papers',
                metadata={'hnsw:space': 'cosine'},
            )
            self._use_chroma = True
        except ImportError:
            # Fall back to numpy-based store
            self._use_chroma = False
            if os.path.exists(self._np_store_path):
                with open(self._np_store_path) as f:
                    self._np_docs = json.load(f)
                if os.path.exists(self._np_embeddings_path):
                    self._np_embeddings = np.load(self._np_embeddings_path)

    def _save_np_store(self):
        with open(self._np_store_path, 'w') as f:
            json.dump(self._np_docs, f)
        if self._np_embeddings is not None:
            np.save(self._np_embeddings_path, self._np_embeddings)

    def ingest_pdf(self, pdf_path: str, chunk_size: int = 400, min_score: int = 2):
        """Extract, chunk, filter, embed, and store a single PDF."""
        self._load_model()
        self._init_db()

        pdf_path = os.path.abspath(pdf_path)
        paper_name = Path(pdf_path).stem

        print(f'  Extracting text from {Path(pdf_path).name}...')
        text = extract_text_from_pdf(pdf_path)
        if not text.strip():
            print(f'    No text found in {pdf_path}')
            return 0

        print(f'    {len(text.split())} words extracted')

        chunks = chunk_text(text, chunk_size=chunk_size)
        print(f'    {len(chunks)} chunks created')

        filtered = filter_chunks(chunks, min_score=min_score)
        print(f'    {len(filtered)} chunks pass relevance filter '
              f'(min_score={min_score})')

        if not filtered:
            return 0

        texts = [c for c, _ in filtered]
        scores = [s for _, s in filtered]
        embeddings = self._model.encode(texts)

        if self._use_chroma:
            ids = [f'{paper_name}_{i}' for i in range(len(texts))]
            metadatas = [
                {'source': paper_name, 'score': s, 'pdf': pdf_path}
                for s in scores
            ]
            # ChromaDB doesn't allow duplicate IDs, so delete first
            try:
                self._collection.delete(ids=ids)
            except Exception:
                pass
            self._collection.add(
                documents=texts,
                embeddings=embeddings.tolist(),
                ids=ids,
                metadatas=metadatas,
            )
        else:
            for i, (txt, sc) in enumerate(zip(texts, scores)):
                self._np_docs.append({
                    'id': f'{paper_name}_{i}',
                    'text': txt,
                    'source': paper_name,
                    'score': sc,
                    'pdf': pdf_path,
                })
            if self._np_embeddings is not None:
                self._np_embeddings = np.vstack(
                    [self._np_embeddings, embeddings])
            else:
                self._np_embeddings = embeddings
            self._save_np_store()

        print(f'    Stored {len(texts)} chunks from {paper_name}')
        return len(texts)

    def ingest_directory(self, papers_dir: str, **kwargs):
        """Ingest all PDFs in a directory."""
        papers_dir = os.path.abspath(papers_dir)
        pdfs = sorted(glob.glob(os.path.join(papers_dir, '*.pdf')))
        if not pdfs:
            print(f'No PDFs found in {papers_dir}')
            return

        print(f'Found {len(pdfs)} PDFs in {papers_dir}\n')
        total = 0
        for pdf in pdfs:
            n = self.ingest_pdf(pdf, **kwargs)
            total += n
            print()

        print(f'Total: {total} chunks stored in {self._db_dir}')

    def query(
        self,
        query_text: str,
        n_results: int = 5,
    ) -> list[dict]:
        """Retrieve the most relevant chunks for a query.

        Returns list of dicts with keys: text, source, score, distance.
        """
        self._load_model()
        self._init_db()

        query_emb = self._model.encode([query_text])

        if self._use_chroma:
            if self._collection.count() == 0:
                return []
            results = self._collection.query(
                query_embeddings=query_emb.tolist(),
                n_results=min(n_results, self._collection.count()),
            )
            out = []
            for i in range(len(results['documents'][0])):
                out.append({
                    'text': results['documents'][0][i],
                    'source': results['metadatas'][0][i].get('source', '?'),
                    'relevance': results['metadatas'][0][i].get('score', 0),
                    'distance': results['distances'][0][i],
                })
            return out
        else:
            if not self._np_docs or self._np_embeddings is None:
                return []
            # Cosine similarity
            query_norm = query_emb / (np.linalg.norm(query_emb) + 1e-10)
            db_norm = self._np_embeddings / (
                np.linalg.norm(self._np_embeddings, axis=1, keepdims=True) + 1e-10
            )
            similarities = (db_norm @ query_norm.T).flatten()
            top_idx = np.argsort(similarities)[::-1][:n_results]

            out = []
            for idx in top_idx:
                doc = self._np_docs[idx]
                out.append({
                    'text': doc['text'],
                    'source': doc['source'],
                    'relevance': doc['score'],
                    'distance': float(1 - similarities[idx]),
                })
            return out

    def get_all_from_source(self, source_name: str) -> list[dict]:
        """Get all chunks from a specific paper."""
        self._init_db()

        if self._use_chroma:
            results = self._collection.get(
                where={'source': source_name},
                include=['documents', 'metadatas'],
            )
            out = []
            for i in range(len(results['documents'])):
                out.append({
                    'text': results['documents'][i],
                    'source': results['metadatas'][i].get('source', '?'),
                    'relevance': results['metadatas'][i].get('score', 0),
                })
            return out
        else:
            return [
                {'text': d['text'], 'source': d['source'], 'relevance': d['score']}
                for d in self._np_docs
                if d['source'] == source_name
            ]

    def stats(self) -> dict:
        """Return basic stats about the knowledge base."""
        self._init_db()
        if self._use_chroma:
            count = self._collection.count()
        else:
            count = len(self._np_docs)

        sources = set()
        if self._use_chroma and count > 0:
            all_data = self._collection.get(include=['metadatas'])
            sources = {m.get('source', '?') for m in all_data['metadatas']}
        elif self._np_docs:
            sources = {d['source'] for d in self._np_docs}

        return {
            'total_chunks': count,
            'n_papers': len(sources),
            'papers': sorted(sources),
            'backend': 'chromadb' if self._use_chroma else 'numpy',
            'db_dir': self._db_dir,
        }


# ---------------------------------------------------------------------------
# Context formatting (what gets injected into the FunSearch prompt)
# ---------------------------------------------------------------------------

def format_context(
    results: list[dict],
    max_chars: int = 2000,
) -> str:
    """Format retrieved chunks into a context block for the LLM prompt.

    This is what the LLM will see before the function to evolve.
    """
    if not results:
        return ''

    lines = [
        '# Reference: known XC functional forms from the literature',
        '# Use these as inspiration — combine, modify, or invent new forms.',
        '',
    ]

    total = 0
    for i, r in enumerate(results):
        snippet = r['text'].strip()
        # Truncate individual snippets if too long
        if len(snippet) > 600:
            snippet = snippet[:600] + '...'

        if total + len(snippet) > max_chars:
            break

        lines.append(f'# --- Excerpt {i+1} (from {r["source"]}) ---')
        # Wrap in comments so it doesn't interfere with code
        for line in snippet.split('\n'):
            lines.append(f'# {line}')
        lines.append('')
        total += len(snippet)

    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def cli():
    parser = argparse.ArgumentParser(
        description='RAG knowledge base for XC functional discovery')
    sub = parser.add_subparsers(dest='command')

    # --- ingest ---
    p_ingest = sub.add_parser('ingest', help='Ingest PDFs into the knowledge base')
    p_ingest.add_argument('path', help='PDF file or directory of PDFs')
    p_ingest.add_argument('--db-dir', default=_DEFAULT_DB_DIR,
                          help='Knowledge base directory')
    p_ingest.add_argument('--chunk-size', type=int, default=400)
    p_ingest.add_argument('--min-score', type=int, default=2,
                          help='Min keyword hits to keep a chunk')

    # --- query ---
    p_query = sub.add_parser('query', help='Query the knowledge base')
    p_query.add_argument('text', help='Query text')
    p_query.add_argument('-n', type=int, default=5, help='Number of results')
    p_query.add_argument('--db-dir', default=_DEFAULT_DB_DIR)

    # --- preview ---
    p_preview = sub.add_parser(
        'preview',
        help='Preview the context block that would be injected into a FunSearch prompt')
    p_preview.add_argument('--query', default='exchange correlation energy density functional rho',
                           help='Query to retrieve context for')
    p_preview.add_argument('-n', type=int, default=5)
    p_preview.add_argument('--db-dir', default=_DEFAULT_DB_DIR)

    # --- show ---
    p_show = sub.add_parser('show', help='Show all chunks from a paper')
    p_show.add_argument('source', help='Paper name (filename stem) or PDF path')
    p_show.add_argument('--db-dir', default=_DEFAULT_DB_DIR)

    # --- stats ---
    p_stats = sub.add_parser('stats', help='Show knowledge base statistics')
    p_stats.add_argument('--db-dir', default=_DEFAULT_DB_DIR)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    kb = KnowledgeBase(db_dir=args.db_dir)

    if args.command == 'ingest':
        path = os.path.abspath(args.path)
        if os.path.isdir(path):
            kb.ingest_directory(path, chunk_size=args.chunk_size,
                                min_score=args.min_score)
        elif os.path.isfile(path):
            kb.ingest_pdf(path, chunk_size=args.chunk_size,
                          min_score=args.min_score)
        else:
            print(f'Path not found: {path}')

    elif args.command == 'query':
        results = kb.query(args.text, n_results=args.n)
        if not results:
            print('No results found. Have you ingested any papers?')
            return
        for i, r in enumerate(results):
            print(f'\n{"="*60}')
            print(f'Result {i+1}  |  source: {r["source"]}  |  '
                  f'relevance: {r["relevance"]}  |  distance: {r["distance"]:.4f}')
            print(f'{"="*60}')
            print(textwrap.fill(r['text'], width=80))

    elif args.command == 'preview':
        results = kb.query(args.query, n_results=args.n)
        if not results:
            print('No results found. Have you ingested any papers?')
            return
        context = format_context(results)
        print('=' * 60)
        print('CONTEXT BLOCK (this is what the LLM sees in the prompt)')
        print('=' * 60)
        print()
        print(context)
        print()
        print('=' * 60)
        print(f'Total length: {len(context)} chars')

    elif args.command == 'show':
        source = Path(args.source).stem
        chunks = kb.get_all_from_source(source)
        if not chunks:
            print(f'No chunks found for source: {source}')
            return
        print(f'Found {len(chunks)} chunks from {source}\n')
        for i, c in enumerate(chunks):
            print(f'--- Chunk {i+1} (relevance={c["relevance"]}) ---')
            print(textwrap.fill(c['text'], width=80))
            print()

    elif args.command == 'stats':
        s = kb.stats()
        print(f'Backend:       {s["backend"]}')
        print(f'DB directory:  {s["db_dir"]}')
        print(f'Total chunks:  {s["total_chunks"]}')
        print(f'Papers:        {s["n_papers"]}')
        for p in s['papers']:
            print(f'  - {p}')


if __name__ == '__main__':
    cli()
