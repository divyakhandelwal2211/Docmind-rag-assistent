from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import shutil
import os
import uuid

from src.stt import speech_to_text
from src.tts import text_to_speech
from src.llm import generate_answer
from src.loader import load_pdf
from src.chunking import chunk_data
from src.embedding import embed_texts
from src.vector_store import FAISSStore
from src.retriver import HybridRetriever
from src.reranker import rerank

app = FastAPI()

# ── Globals ───────────────────────────────────────────────────────────────────
_retriever: HybridRetriever | None = None
AUDIO_DIR = "audio_files"
os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs("uploads", exist_ok=True)

# ── Serve audio files ─────────────────────────────────────────────────────────
@app.get("/audio/{filename}")
def serve_audio(filename: str):
    path = os.path.join(AUDIO_DIR, filename)
    if os.path.isfile(path):
        return FileResponse(path, media_type="audio/mpeg", headers={
            "Cache-Control": "no-cache",
            "Accept-Ranges": "bytes",
        })
    return {"error": "Audio not found"}

# ── Static frontend ───────────────────────────────────────────────────────────
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def home():
    return FileResponse("static/index.html")


# ── PDF Upload ────────────────────────────────────────────────────────────────
@app.post("/upload-pdf/")
async def upload_pdf(file: UploadFile = File(...)):
    global _retriever

    pdf_path = os.path.join("uploads", file.filename)
    with open(pdf_path, "wb") as buf:
        shutil.copyfileobj(file.file, buf)

    try:
        docs       = load_pdf(pdf_path)
        chunks     = chunk_data(docs)
        texts      = [c.page_content for c in chunks]
        embeddings = embed_texts(texts)

        store = FAISSStore(embeddings.shape[1])
        store.add(embeddings, texts)
        _retriever = HybridRetriever(texts, store)

        return {"success": True, "filename": file.filename,
                "pages": len(docs), "chunks": len(chunks)}
    except Exception as e:
        return {"success": False, "error": str(e)}


# ── Ask  (RAG — answer only, NO TTS here for speed) ──────────────────────────
@app.post("/ask/")
async def ask_api(query: str):
    if _retriever is None:
        return {"error": "No document loaded. Please upload a PDF first."}

    try:
        candidates = _retriever.retrieve(query, k=10)
        ranked     = rerank(query, candidates, top_n=5)

        if not ranked:
            return {
                "answer": "I could not find relevant information in the document.",
                "input_tokens": 0, "output_tokens": 0, "cost": 0,
            }

        context = "\n\n---\n\n".join(ranked[:3])
        result  = generate_answer(query, context)

        if isinstance(result, tuple) and len(result) == 4:
            answer, in_tok, out_tok, cost = result
        else:
            answer, in_tok, out_tok, cost = result, 0, 0, 0

        return {"answer": answer, "input_tokens": in_tok,
                "output_tokens": out_tok, "cost": cost}

    except Exception as e:
        return {"error": str(e)}


# ── TTS  (called SEPARATELY by frontend after answer is shown) ────────────────
@app.post("/text-to-speech/")
async def tts_api(text: str):
    try:
        # unique filename so multiple tabs don't collide
        fname    = f"tts_{uuid.uuid4().hex[:8]}.mp3"
        fullpath = os.path.join(AUDIO_DIR, fname)      # e.g. audio_files/tts_abc123.mp3

        # tts.py: text_to_speech(text, filename) — filename is the FULL path
        text_to_speech(text, filename=fullpath)

        if os.path.isfile(fullpath):
            return {"audio_url": f"/audio/{fname}"}
        else:
            return {"error": "TTS file not created"}

    except Exception as e:
        return {"error": str(e)}


# ── STT ───────────────────────────────────────────────────────────────────────
@app.post("/speech-to-text/")
async def stt_api(file: UploadFile = File(...)):
    tmp = f"tmp_stt_{uuid.uuid4().hex[:6]}_{file.filename}"
    with open(tmp, "wb") as buf:
        shutil.copyfileobj(file.file, buf)
    try:
        text = speech_to_text(tmp)
        return {"transcription": text}
    finally:
        try: os.remove(tmp)
        except: pass