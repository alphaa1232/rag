import streamlit as st
import numpy as np
import faiss
from openai import OpenAI
from pypdf import PdfReader

# -----------------------------
# CONFIG
# -----------------------------
st.set_page_config(page_title="📄 PDF RAG Chatbot", layout="wide")

client = OpenAI(api_key="sk-proj-M03QqpFRTMkX0F28f9iuVNP-E-VsKZ6vH3JTqH3TTtXWi-eqdBKzDNvYkHmt-nTCSGyTuT3BlbkFJv96J9rjXihgLmbVZtX9fP-4iSvBSCTVy5hPP0LvJVT3Wnolv7xa11uP7o68rTj2VGyKIpc8rgA")



# -----------------------------
# 1. LOAD PDF (FIXED)
from pdf2image import convert_from_bytes
import pytesseract

def load_pdf(file):
    reader = PdfReader(file)
    text = ""

    # First try normal extraction
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    # 🔥 If no text → use OCR
    if len(text.strip()) == 0:
        st.warning("⚠️ No text found, using OCR...")

        images = convert_from_bytes(file.read())

        for img in images:
            ocr_text = pytesseract.image_to_string(img)
            text += ocr_text + "\n"

    return text.strip()

# -----------------------------
# 2. CHUNK TEXT (SAFE)
# -----------------------------
def chunk_text(text, chunk_size=300):
    if not text:
        return []

    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)

    return chunks


# -----------------------------
# 3. EMBEDDINGS
# -----------------------------
def get_embedding(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return np.array(response.data[0].embedding, dtype=np.float32)


# -----------------------------
# 4. BUILD INDEX (FIXED)
# -----------------------------
def build_index(chunks):
    if not chunks:
        raise ValueError("❌ No chunks found. PDF may be empty or unreadable.")

    embeddings_list = []

    for chunk in chunks:
        emb = get_embedding(chunk)
        embeddings_list.append(emb)

    embeddings = np.array(embeddings_list)

    # ✅ Validate shape
    if len(embeddings.shape) != 2:
        raise ValueError(f"❌ Invalid embedding shape: {embeddings.shape}")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return index


# -----------------------------
# 5. RETRIEVE
# -----------------------------
def retrieve(query, index, chunks, k=3):
    query_embedding = get_embedding(query).reshape(1, -1)
    distances, indices = index.search(query_embedding, k)

    return [chunks[i] for i in indices[0]]


# -----------------------------
# 6. GENERATE ANSWER
# -----------------------------
def generate_answer(query, index, chunks):
    retrieved_chunks = retrieve(query, index, chunks)

    context = "\n\n".join(retrieved_chunks)

    prompt = f"""
    Answer ONLY using the context below.

    Context:
    {context}

    Question:
    {query}
    """

    response = client.responses.create(
        model="gpt-4.1",
        input=prompt
    )

    return response.output[0].content[0].text, retrieved_chunks


# -----------------------------
# UI
# -----------------------------
st.title("📄 Chat with your PDF (RAG)")

uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

if uploaded_file:

    st.success("✅ PDF uploaded")

    if "index" not in st.session_state:

        with st.spinner("🔄 Processing PDF..."):

            text = load_pdf(uploaded_file)

            # 🔍 DEBUG
            st.write("📊 Text length:", len(text))

            if len(text) == 0:
                st.error("❌ This PDF has no readable text (possibly scanned).")
                st.stop()

            chunks = chunk_text(text)

            st.write("📦 Number of chunks:", len(chunks))

            if len(chunks) == 0:
                st.error("❌ Chunking failed.")
                st.stop()

            try:
                index = build_index(chunks)
            except Exception as e:
                st.error(str(e))
                st.stop()

            st.session_state.index = index
            st.session_state.chunks = chunks

        st.success("✅ Ready! Ask your question.")

    # -----------------------------
    # QUERY
    # -----------------------------
    query = st.text_input("Ask a question about your PDF")

    if query:
        with st.spinner("🤖 Thinking..."):

            answer, sources = generate_answer(
                query,
                st.session_state.index,
                st.session_state.chunks
            )

        st.write("### 💡 Answer:")
        st.write(answer)

        # 🔥 Show sources
        with st.expander("📚 Source Chunks"):
            for i, src in enumerate(sources):
                st.write(f"Chunk {i+1}:")
                st.write(src)
                st.write("---")