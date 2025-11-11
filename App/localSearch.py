# pip install sentence-transformers faiss-cpu rank-bm25 nltk pypdf python-docx python-pptx xlrd openpyxl chardet
# Optional: pip install watchdog streamlit

import os, re, json, time, glob, math, chardet, pathlib, datetime, traceback
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
from sentence_transformers import SentenceTransformer, CrossEncoder
import numpy as np
import faiss, json
from rank_bm25 import BM25Okapi
from pypdf import PdfReader
import docx
from pptx import Presentation

# ---------------------------
# Config
# ---------------------------
ROOTS = [r"C:\Test\Documents"]   # folders to index
EMB_MODEL = "intfloat/e5-base-v2"
RERANK_MODEL = "BAAI/bge-reranker-base"
CHUNK_TOKENS = 450
CHUNK_OVERLAP = 60
TOPK_DENSE = 40
TOPK_SPARSE = 40
FUSION_K = 50       # fused candidates sent to reranker
FINAL_K = 12

# ---------------------------
# Helpers: text extraction
# ---------------------------

def read_txt(path):
    try:
        with open(path, "rb") as f:
            raw = f.read()
        enc = chardet.detect(raw)["encoding"] or "utf-8"
        return raw.decode(enc, errors="ignore")
    except Exception:
        print(f"[EXTRACT][txt] fail: {path}\n{traceback.format_exc(limit=1)}")
        return ""


def read_pdf(path):
    try:
        reader = PdfReader(path)
        txt = []
        for p in reader.pages:
            txt.append(p.extract_text() or "")
        return "\n".join(txt)
    except Exception:
        print(f"[EXTRACT][pdf] fail: {path}\n{traceback.format_exc(limit=1)}")
        return ""


def read_docx(path):
    try:
        d = docx.Document(path)
        return "\n".join(p.text for p in d.paragraphs)
    except Exception:
        print(f"[EXTRACT][docx] fail: {path}\n{traceback.format_exc(limit=1)}")
        return ""

def read_pptx(path):
    prs = Presentation(path)
    text = []
    for s in prs.slides:
        for shp in s.shapes:
            if hasattr(shp, "text"):
                text.append(shp.text)
    return "\n".join(text)

def read_file(path):
    ext = pathlib.Path(path).suffix.lower()
    try:
        if ext in {".txt", ".md", ".csv", ".log", ".html", ".json", ".xml"}:
            return read_txt(path)
        if ext == ".pdf":
            return read_pdf(path)
        if ext == ".docx":
            return read_docx(path)
        if ext in {".pptx"}:
            return read_pptx(path)
        if ext in {".xlsx", ".xls"}:  # quick + dirty (first sheet concatenation)
            import openpyxl
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            txt = []
            for ws in wb.worksheets:
                for row in ws.iter_rows(values_only=True):
                    txt.append(" ".join([str(c) if c is not None else "" for c in row]))
            return "\n".join(txt)
    except Exception:
        return ""
    return ""  # unsupported types silently ignored

# ---------------------------
# Chunking (token-approx via words)
# For E5, we keep chunks ~450 tokens (roughly words here)
# ---------------------------
def sentence_split(text: str):
    # lightweight split; swap for spaCy sentencizer if you prefer
    parts = re.split(r"(?<=[\.\!\?])\s+\n?|[\r\n]{2,}", text)
    return [p.strip() for p in parts if p and p.strip()]

def chunk_sentences(sentences, max_words=CHUNK_TOKENS, overlap_words=CHUNK_OVERLAP):
    chunks, cur, count = [], [], 0
    for s in sentences:
        w = s.split()
        if count + len(w) > max_words and cur:
            chunks.append(" ".join(cur))
            # overlap
            cur_words = " ".join(cur).split()
            cur = cur_words[-overlap_words:] if overlap_words else []
            count = len(cur)
        cur.extend(w)
        count += len(w)
    if cur:
        chunks.append(" ".join(cur))
    return chunks

@dataclass
class Chunk:
    text: str
    meta: Dict[str, Any]

# ---------------------------
# Crawl & build corpus
# ---------------------------
def crawl_files(roots: List[str]) -> List[str]:
    patterns = ["**/*.txt","**/*.md","**/*.pdf","**/*.docx","**/*.pptx","**/*.json","**/*.xml","**/*.html","**/*.csv","**/*.xlsx","**/*.xls","**/*.log"]
    files = []
    for r in roots:
        for p in patterns:
            files.extend(glob.glob(os.path.join(r, p), recursive=True))
    return sorted(list({os.path.abspath(f) for f in files if os.path.getsize(f) < 50*1024*1024}))

def build_chunks(files: List[str]) -> List[Chunk]:
    out = []
    for f in files:
        txt = read_file(f)
        if not txt or len(txt) < 40:
            continue
        sents = sentence_split(txt)
        for i, ch in enumerate(chunk_sentences(sents)):
            out.append(Chunk(
                text=ch,
                meta={
                    "path": f,
                    "chunk_id": i,
                    "mtime": int(os.path.getmtime(f)),
                    "ext": pathlib.Path(f).suffix.lower()
                }
            ))
    return out

# ---------------------------
# Build indices: Dense (FAISS) + Sparse (BM25)
# ---------------------------


class HybridIndex:

    def __init__(self, emb_model_name: str = "intfloat/e5-base-v2", rerank_model_name: str = "BAAI/bge-reranker-base"):
        # Always set clean repo ids on construction
        self.emb_model_name = emb_model_name
        self.rerank_model_name = rerank_model_name

        self.encoder = SentenceTransformer(self.emb_model_name)
        self.cross = CrossEncoder(self.rerank_model_name)

        self.faiss = None
        self.emb = None
        self.bm25 = None
        self.corpus_tokens = None
        self.chunks = []

    def fit(self, chunks: List[Chunk]):
        if not chunks:
            raise ValueError("No chunks to index. Check your crawl filters and extraction.")

        self.chunks = chunks
        passages = [f"passage: {c.text}" for c in chunks]

        emb = self.encoder.encode(
            passages,
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True
        )
        emb = np.asarray(emb)

        # Handle single-item edge case: (dim,) -> (1, dim)
        if emb.ndim == 1:
            emb = emb.reshape(1, -1)

        # Guard: empty or malformed embedding array
        if emb.size == 0 or emb.ndim != 2:
            raise ValueError(f"Encoder returned unexpected shape {emb.shape} for {len(passages)} passages.")

        # FAISS expects float32
        self.emb = emb.astype(np.float32)
        dim = self.emb.shape[1]

        # Dense index
        self.faiss = faiss.IndexFlatIP(dim)
        if self.emb.shape[0] > 0:
            self.faiss.add(self.emb)

        # Sparse index (BM25)
        tokenized = [c.text.split() for c in chunks]
        self.bm25 = BM25Okapi(tokenized)
        self.corpus_tokens = tokenized

    def fitOld(self, chunks: List[Chunk]):
        self.chunks = chunks
        # E5 wants "passage: " prefix
        passages = [f"passage: {c.text}" for c in chunks]
        self.emb = self.encoder.encode(passages, show_progress_bar=True, normalize_embeddings=True, batch_size=64)
        dim = self.emb.shape[1]
        self.faiss = faiss.IndexFlatIP(dim)
        self.faiss.add(self.emb.astype(np.float32))

        # Sparse
        tokenized = [c.text.split() for c in chunks]
        self.bm25 = BM25Okapi(tokenized)
        self.corpus_tokens = tokenized

    def _dense_search(self, query: str, topk=TOPK_DENSE):
        qv = self.encoder.encode([f"query: {query}"], normalize_embeddings=True)
        D, I = self.faiss.search(qv.astype(np.float32), topk)
        return [(int(i), float(d)) for i, d in zip(I[0], D[0])]

    def _sparse_search(self, query: str, topk=TOPK_SPARSE):
        scores = self.bm25.get_scores(query.split())
        # topk indices
        idxs = np.argsort(scores)[::-1][:topk]
        return [(int(i), float(scores[i])) for i in idxs if scores[i] > 0]

    def _rrf(self, dense, sparse, k=60):
        # Reciprocal Rank Fusion; combine two ranked lists by rank
        # build rank maps
        def rank_map(pairs):
            return {idx: r for r, (idx, _) in enumerate(pairs, start=1)}
        d_rank = rank_map(dense)
        s_rank = rank_map(sparse)
        all_ids = set(d_rank) | set(s_rank)
        fused = []
        for i in all_ids:
            rd = d_rank.get(i, 10**9)
            rs = s_rank.get(i, 10**9)
            score = 1/(k+rd) + 1/(k+rs)
            fused.append((i, score))
        fused.sort(key=lambda x: x[1], reverse=True)
        return fused

    def search(self, query: str, final_k=FINAL_K, fusion_k=FUSION_K) -> List[Tuple[Chunk, float]]:
        dense = self._dense_search(query, topk=TOPK_DENSE)
        sparse = self._sparse_search(query, topk=TOPK_SPARSE)
        fused = self._rrf(dense, sparse, k=60)[:fusion_k]

        # Cross-encoder re-rank
        pairs = [(query, self.chunks[i].text) for i, _ in fused]
        if not pairs:
            return []
        scores = self.cross.predict(pairs)  # higher is better
        ranked = sorted(zip([i for i,_ in fused], scores), key=lambda x: x[1], reverse=True)[:final_k]
        return [(self.chunks[i], float(s)) for i, s in ranked]
    
    # store/load index methods can be added here
    # store index to disk

    # --- Back-compat guard: fill in model names if missing/empty ---
    def _ensure_model_names(self):
        # If attributes don’t exist (older objects), or are falsy, infer sensible defaults
        if not hasattr(self, "emb_model_name") or not self.emb_model_name:
            name = getattr(self.encoder, "name_or_path", None)
            # If repr leaked in, fall back to a known good model id
            if not name or "SentenceTransformer(" in str(name):
                name = "intfloat/e5-base-v2"
            self.emb_model_name = str(name)

        if not hasattr(self, "rerank_model_name") or not self.rerank_model_name:
            name = getattr(self.cross, "model_name_or_path", None)
            if not name or "SentenceTransformer(" in str(name):
                name = "BAAI/bge-reranker-base"
            self.rerank_model_name = str(name)


# ---- inside class HybridIndex ---------------------------------------------
    def save_index(self, dir_path: str):
        """
        Persist FAISS index, chunk store, and metadata to disk.
        - <dir>/index.faiss
        - <dir>/chunks.jsonl  (one JSON per line: {"text":..., "meta": {...}})
        - <dir>/meta.json     (model names, dim, counts, timestamp)
        """
        p = pathlib.Path(dir_path)
        p.mkdir(parents=True, exist_ok=True)

        if self.faiss is None or self.chunks is None:
            raise RuntimeError("Nothing to save: build the index first (fit()).")

        # Save FAISS
        faiss_path = p / "index.faiss"
        faiss.write_index(self.faiss, str(faiss_path))

        # Save chunks
        chunks_path = p / "chunks.jsonl"
        with open(chunks_path, "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps({"text": c.text, "meta": c.meta}, ensure_ascii=False) + "\n")

        # Metadata

        meta = {
            "version": 2,
            "created_at": int(time.time()),
            "emb_model": self.emb_model_name,        # <-- clean repo id
            "rerank_model": self.rerank_model_name,  # <-- clean repo id
            "faiss_type": type(self.faiss).__name__,
            "vector_count": int(self.faiss.ntotal),
            "dim": int(self.faiss.d) if hasattr(self.faiss, "d") else None,
            "notes": "BM25 is rebuilt on load."
        }

        with open(p / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    def load_index(self, dir_path: str):
        import json, pathlib, re, faiss
        p = pathlib.Path(dir_path)

        ok, info = self.verify_index_on_disk(dir_path, return_details=True)
        if not ok:
            raise FileNotFoundError(f"Incomplete index at {dir_path}: missing {info.get('missing')}")

        with open(p / "meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)

        emb_name = meta.get("emb_model") or self.emb_model_name
        rr_name  = meta.get("rerank_model") or self.rerank_model_name

        # If someone saved a repr by mistake, detect and replace with defaults
        bad_pattern = r"SentenceTransformer\(|Pooling\(|Normalize\("
        if re.search(bad_pattern, str(emb_name) or ""):
            emb_name = self.emb_model_name
        if re.search(bad_pattern, str(rr_name) or ""):
            rr_name = self.rerank_model_name

        # Recreate models only if names differ
        if getattr(self, "emb_model_name", None) != emb_name:
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(emb_name)
            self.emb_model_name = emb_name

        if getattr(self, "rerank_model_name", None) != rr_name:
            from sentence_transformers import CrossEncoder
            self.cross = CrossEncoder(rr_name)
            self.rerank_model_name = rr_name

        # Load FAISS + chunks
        self.faiss = faiss.read_index(str(p / "index.faiss"))
        chunks = []
        with open(p / "chunks.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                chunks.append(Chunk(text=obj["text"], meta=obj["meta"]))
        self.chunks = chunks

        # Rebuild BM25
        from rank_bm25 import BM25Okapi
        tokenized = [c.text.split() for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized)
        self.corpus_tokens = tokenized

        return {
            "emb_model": emb_name,
            "rerank_model": rr_name,
            "vectors": int(self.faiss.ntotal),
            "chunks": len(self.chunks),
            "dim": meta.get("dim")
        }

    @staticmethod
    def verify_index_on_disk(dir_path: str, return_details: bool = False):
        """
        Check presence and basic sanity of required files.
        Returns True/False (and details if requested).
        """
        p = pathlib.Path(dir_path)
        required = ["index.faiss", "chunks.jsonl", "meta.json"]
        missing = [name for name in required if not (p / name).exists()]
        ok = len(missing) == 0
        if not return_details:
            return ok
        details = {"missing": missing}
        # Extra: small sanity check (non-empty files)
        sizes = {}
        for name in required:
            fp = p / name
            sizes[name] = fp.stat().st_size if fp.exists() else 0
        details["sizes"] = sizes
        return ok, details
# ---- end HybridIndex additions ---------------------------------------------

    # load index from disk
    
# ---------------------------
 

def main():
    t0 = time.time()
    # Build once
    idx = HybridIndex()
    files = crawl_files(ROOTS)
    chunks = build_chunks(files)
    idx.fit(chunks)

    # Save to disk
    idx.save_index("./index_store")

    # Verify later
    print(HybridIndex.verify_index_on_disk("./index_store"))
    
    print("Index built and saved to disk.")
    sResult = idx.verify_index_on_disk
    
    # Test loading
    # Load later (fresh process)
    idx2 = HybridIndex()
    info = idx2.load_index("./index_store")
    print("Loaded:", info)
    res = idx2.search("Teamcenter ACL policy troubleshooting", final_k=8)

    print("Index verification:", sResult)
    while True:
        q = input("\nQuery (blank to exit): ").strip()
        if not q:
            break
        results = idx.search(q)
        for r, (chunk, score) in enumerate(results, 1):
            print(f"\n[{r}] {chunk.meta['path']}  (chunk {chunk.meta['chunk_id']}, score={score:.3f})")
            print(chunk.text[:800].replace("\n"," "))   


# ---------------------------
# Build index & query (demo)
# ---------------------------


if __name__ == "__main__":
    main()
    