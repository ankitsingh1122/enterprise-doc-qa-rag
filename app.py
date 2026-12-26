import tempfile
from pathlib import Path
from dotenv import load_dotenv
from flask import Flask, jsonify, request
from werkzeug.utils import secure_filename
from rag_pipeline import EnterpriseRAGPipeline

load_dotenv()
app = Flask(__name__)
pipeline = EnterpriseRAGPipeline()

@app.get("/health")
def health():
    return jsonify({"status": "ok", "indexed_chunks": len(pipeline.metadata)})

@app.post("/ingest")
def ingest():
    if "file" not in request.files:
        return jsonify({"error": "Missing multipart form field 'file' (PDF)."}), 400
    f = request.files["file"]
    name = secure_filename(f.filename or "document.pdf")
    if not name.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files are supported."}), 400
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        f.save(tmp.name)
        tmp_path = Path(tmp.name)
    try:
        added = pipeline.ingest_pdf(tmp_path, source_name=name)
    finally:
        tmp_path.unlink(missing_ok=True)
    return jsonify({"filename": name, "chunks_indexed": added})

@app.post("/query")
def query():
    data = request.get_json(silent=True) or {}
    q = (data.get("question") or "").strip()
    if not q:
        return jsonify({"error": "Provide a non-empty 'question' in JSON body."}), 400
    return jsonify(pipeline.answer(q, top_k=int(data.get("top_k", 4))))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
