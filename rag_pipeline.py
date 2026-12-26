import json, os
from pathlib import Path
import faiss, numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from prompts import SYSTEM_PROMPT, build_qa_prompt

class EnterpriseRAGPipeline:
    def __init__(self, embedding_model=None, index_dir=None, chunk_size=800, chunk_overlap=120):
        self.embedder = SentenceTransformer(embedding_model or os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
        self.index_dir = Path(index_dir or os.getenv("INDEX_DIR", "faiss_store"))
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.index, self.metadata = None, []
        self._load_if_exists()

    def _load_if_exists(self):
        idx_p, meta_p = self.index_dir / "docs.index", self.index_dir / "metadata.json"
        if idx_p.exists() and meta_p.exists():
            self.index = faiss.read_index(str(idx_p))
            self.metadata = json.loads(meta_p.read_text(encoding="utf-8"))

    def _save(self):
        if self.index is not None:
            faiss.write_index(self.index, str(self.index_dir / "docs.index"))
            (self.index_dir / "metadata.json").write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")

    def ingest_pdf(self, pdf_path, source_name=None):
        path = Path(pdf_path)
        reader = PdfReader(str(path))
        source = source_name or path.name
        chunks = []
        for pno, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                for piece in self.splitter.split_text(text):
                    chunks.append({"source": source, "page": pno, "text": piece})
        if not chunks:
            return 0
        vecs = np.asarray(self.embedder.encode([c["text"] for c in chunks], normalize_embeddings=True), dtype="float32")
        if self.index is None:
            self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)
        self.metadata.extend(chunks)
        self._save()
        return len(chunks)

    def retrieve(self, question, top_k=4):
        if self.index is None or not self.metadata:
            return []
        q_vec = np.asarray(self.embedder.encode([question], normalize_embeddings=True), dtype="float32")
        scores, idxs = self.index.search(q_vec, top_k)
        return [{**self.metadata[int(i)], "score": round(float(s), 4)} for s, i in zip(scores[0], idxs[0]) if 0 <= i < len(self.metadata)]

    def answer(self, question, top_k=4):
        chunks = self.retrieve(question, top_k=top_k)
        if not chunks:
            return {"answer": "No indexed documents available. Upload a PDF via POST /ingest first.", "sources": []}
        if os.getenv("OPENAI_API_KEY"):
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
            ans = llm.invoke([("system", SYSTEM_PROMPT), ("user", build_qa_prompt(question, chunks))]).content
        else:
            top = chunks[0]
            ans = f"[Retrieval-only mode] Top match ({top['source']}, p. {top['page']}): {top['text']}"
        return {"answer": ans, "sources": [{"source": c["source"], "page": c["page"], "score": c["score"]} for c in chunks]}
