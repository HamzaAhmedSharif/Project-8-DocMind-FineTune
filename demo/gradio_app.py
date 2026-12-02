"""Local Gradio demo for DocMind-FT (Project 8).

Upload a PDF, ask a question: the app chunks the document with the
Project 7 chunker, retrieves the top-10 chunks with MiniLM embeddings,
and answers with the fine-tuned model through the local Ollama
deployment (docmind-ft), citing chunks or abstaining.

Run (from the repo root, docmind-ft env, Ollama serving docmind-ft):
    pip install -r demo/requirements.txt
    python demo/gradio_app.py
Then open http://127.0.0.1:7860

Localhost only; do not expose publicly without auth.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import gradio as gr  # noqa: E402

from docmind_ft.generate import OllamaBackend  # noqa: E402
from docmind_ft.prompts import build_prompt_variant  # noqa: E402
from docmind_ft.vendor.chunking import chunk_pages  # noqa: E402
from docmind_ft.vendor.domain import RetrievedChunk  # noqa: E402

PROMPT_FILE = REPO / "evaluation" / "baselines" / "b1_frozen.txt"
BACKEND = OllamaBackend(model="docmind-ft")
EMBEDDER = None


def _embedder():
    global EMBEDDER
    if EMBEDDER is None:
        from fastembed import TextEmbedding

        EMBEDDER = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return EMBEDDER


def answer(pdf_path: str, question: str) -> str:
    if not pdf_path or not question.strip():
        return "Upload a PDF and enter a question."
    from pypdf import PdfReader

    pages = [page.extract_text() or "" for page in PdfReader(pdf_path).pages]
    chunks = chunk_pages(pages)
    if not chunks:
        return "No text could be extracted from that PDF."
    import numpy as np

    emb = _embedder()
    q_vec = np.array(next(iter(emb.embed([question]))))
    c_vecs = np.array(list(emb.embed([c.text for c in chunks])))
    scores = c_vecs @ q_vec / (np.linalg.norm(c_vecs, axis=1) * np.linalg.norm(q_vec) + 1e-9)
    top = np.argsort(-scores)[:10]
    from uuid import NAMESPACE_URL, uuid5

    doc_id = uuid5(NAMESPACE_URL, "docmind-ft-demo-upload")
    retrieved = [
        RetrievedChunk(
            chunk_id=f"c{i + 1}",
            document_id=doc_id,
            page=chunks[j].page,
            text=chunks[j].text,
            score=float(scores[j]),
        )
        for i, j in enumerate(top)
    ]
    prompt = build_prompt_variant(PROMPT_FILE, question, retrieved, "P8-demo00000001")
    result = BACKEND.generate(prompt)
    shown = "\n".join(
        f"- [c{i + 1}] score {r.score:.3f}: {r.text[:140]}..." for i, r in enumerate(retrieved)
    )
    return f"{result.text}\n\n---\nRetrieved chunks:\n{shown}"


demo = gr.Interface(
    fn=answer,
    inputs=[
        gr.File(label="PDF", file_types=[".pdf"], type="filepath"),
        gr.Textbox(label="Question"),
    ],
    outputs=gr.Textbox(label="Answer (with citations)"),
    title="DocMind-FT — citation-grounded answers over your PDF",
    description="QLoRA fine-tune of Llama 3.2 3B. Answers cite retrieved chunks or abstain.",
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
