# import streamlit as st
# import tempfile
# import requests
# import re


# from src.loader import load_pdf
# from src.chunking import chunk_data
# from src.embedding import embed_texts
# from src.vector_store import FAISSStore
# from src.retriver import HybridRetriever
# from src.reranker import rerank
# from src.llm import generate_answer

# # ✅ NEW IMPORTS
# from src.stt import speech_to_text
# from src.tts import text_to_speech


# # ── Page config ───────────────────────────────────────────────────────────────
# st.set_page_config(page_title="CakeWorld RAG", layout="wide")
# st.title("🍰 CakeWorld AI Assistant")

# PDF_PATH = "data/Cake_Bakery_FAQ.pdf"
# RETRIEVER_KEY = "retriever"
# HISTORY_KEY = "history"

# # ── Sidebar: PDF processing ───────────────────────────────────────────────────
# with st.sidebar:
#     st.header("📂 Document Setup")

#     if st.button("Process PDF", use_container_width=True):
#         with st.spinner("Loading & indexing PDF…"):
#             try:
#                 docs = load_pdf(PDF_PATH)
#                 chunks = chunk_data(docs)

#                 texts = [c.page_content for c in chunks]
#                 embeddings = embed_texts(texts)

#                 store = FAISSStore(embeddings.shape[1])
#                 store.add(embeddings, texts)

#                 st.session_state[RETRIEVER_KEY] = HybridRetriever(texts, store)
#                 st.session_state[HISTORY_KEY] = []

#                 st.success(f"✅ Indexed {len(chunks)} chunks from {len(docs)} pages.")
#             except FileNotFoundError:
#                 st.error(f"PDF not found at `{PDF_PATH}`. Please place the file there.")
#             except Exception as e:
#                 st.error(f"Processing failed: {e}")

#     if RETRIEVER_KEY in st.session_state:
#         st.info("📗 Document is loaded and ready.")
#     else:
#         st.warning("⚠️ No document loaded yet.")

#     if st.button("🗑️ Clear chat history", use_container_width=True):
#         st.session_state[HISTORY_KEY] = []
#         st.rerun()

# # ── Chat history ──────────────────────────────────────────────────────────────
# if HISTORY_KEY not in st.session_state:
#     st.session_state[HISTORY_KEY] = []

# for turn in st.session_state[HISTORY_KEY]:
#     with st.chat_message(turn["role"]):
#         st.write(turn["content"])


# # ── 🎤 AUDIO INPUT (MIC) ──────────────────────────────────────────────────────
# st.subheader("🎤 Speak your question")

# query = None  # default

# audio = st.audio_input("🎤 Click and speak")

# if audio is not None:
#     with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
#         tmp.write(audio.read())
#         audio_path = tmp.name

#     # query = speech_to_text(audio_path)
#     files = {"file": open(audio_path, "rb")}
#     res = requests.post("http://127.0.0.1:8000/speech-to-text/", files=files)

#     query = res.json()["transcription"]
#     st.success(f"🗣️ Transcribed: {query}")

# # ── 💬 TEXT INPUT (EXISTING) ──────────────────────────────────────────────────
# text_query = st.chat_input("Ask a question about the document…")

# # Priority: text > audio
# if text_query:
#     query = text_query

# # ── MAIN LOGIC ────────────────────────────────────────────────────────────────
# if query:
#     # Show user message
#     st.session_state[HISTORY_KEY].append({"role": "user", "content": query})
#     with st.chat_message("user"):
#         st.write(query)

#     if RETRIEVER_KEY not in st.session_state:
#         with st.chat_message("assistant"):
#             st.warning("⚠️ Please process the PDF first using the sidebar.")
#     else:
#         with st.chat_message("assistant"):
#             with st.spinner("Retrieving and reasoning…"):
#                 retriever = st.session_state[RETRIEVER_KEY]

#                 # Retrieve → rerank → answer
#                 candidates = retriever.retrieve(query, k=10)
#                 ranked_docs = rerank(query, candidates, top_n=5)

#                 if not ranked_docs:
#                     answer = "I could not find relevant information in the document for your question."
#                     input_tokens, output_tokens, cost = 0, 0, 0
#                 else:
#                     context = "\n\n---\n\n".join(ranked_docs[:3])
#                     # answer, input_tokens, output_tokens, cost = generate_answer(query, context)
#                     res = requests.post(
#                     "http://127.0.0.1:8000/ask/",
#                      params={"query": query, "context": context}
#                      )

#                     data = res.json()
#                     answer = data["answer"]
#                     # input_tokens = data["input_tokens"]
#                     # output_tokens = data["output_tokens"]
#                     # cost = data["cost"]
#                     input_tokens = data.get("input_tokens", 0)
#                     output_tokens = data.get("output_tokens", 0)
#                     cost = data.get("cost", 0)
#             # ✅ Show answer
#             st.write(answer)

#             # 🔊 TTS (NEW)
            


#             def clean_text_for_tts(text):
#                 text = re.sub(r"\*", "", text)   # remove *
#                 text = re.sub(r"-", "", text)    # remove -
#                 text = re.sub(r"•", "", text)    # remove bullets
#                 text = text.replace("\n", ", ")  # natural speech
#                 return text

#             clean_answer = clean_text_for_tts(answer)

#             res = requests.post(
#                 "http://127.0.0.1:8000/text-to-speech/",
#                 params={"text": clean_answer}
#             )

#             audio_path = res.json()["audio_path"]
#             st.audio(audio_path)

#             st.caption(f"🧾 Tokens → Input: {input_tokens} | Output: {output_tokens}")
#             st.caption(f"💰 Estimated Cost: ${cost:.6f}")

#             # Show source context
#             if ranked_docs:
#                 with st.expander("🔍 Source context used", expanded=False):
#                     for i, doc in enumerate(ranked_docs[:3], start=1):
#                         st.markdown(f"**Chunk {i}**")
#                         st.caption(doc[:400] + ("…" if len(doc) > 400 else ""))
#                         st.divider()

#         st.session_state[HISTORY_KEY].append({"role": "assistant", "content": answer})




