
import os
import io
import numpy as np
import streamlit as st

from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types
import faiss


# -----------------------------------------
# 1. APPLICATION CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="AI PDF Query System",
    page_icon="📚",
    layout="wide"
)

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash"
)

st.title("📚 AI-Powered PDF Query System")
st.write(
    "Upload a PDF and ask questions about its content "
    "using Retrieval-Augmented Generation (RAG)."
)


# -----------------------------------------
# 2. LOAD EMBEDDING MODEL
# -----------------------------------------

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


# -----------------------------------------
# 3. EXTRACT TEXT FROM PDF
# -----------------------------------------

def extract_text_from_pdf(pdf_file):

    pdf_bytes = io.BytesIO(pdf_file.getvalue())
    reader = PdfReader(pdf_bytes)

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        if text.strip():
            documents.append({
                "page": page_number,
                "text": text
            })

    return documents


# -----------------------------------------
# 4. SPLIT TEXT INTO CHUNKS
# -----------------------------------------

def split_text_into_chunks(
    documents,
    chunk_size=800,
    overlap=150
):

    chunks = []

    for document in documents:

        text = document["text"]

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunk = text[start:end].strip()

            if chunk:
                chunks.append({
                    "text": chunk,
                    "page": document["page"]
                })

            if end >= len(text):
                break

            start = end - overlap

    return chunks


# -----------------------------------------
# 5. GENERATE TEXT EMBEDDINGS
# -----------------------------------------

def create_embeddings(chunks, embedding_model):

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return np.asarray(embeddings, dtype="float32")


# -----------------------------------------
# 6. STORE EMBEDDINGS IN FAISS
# -----------------------------------------

def create_faiss_index(embeddings):

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


# -----------------------------------------
# 7. RETRIEVE RELEVANT DOCUMENT CHUNKS
# -----------------------------------------

def retrieve_relevant_chunks(
    question,
    index,
    chunks,
    embedding_model,
    top_k=4
):

    question_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    question_embedding = np.asarray(
        question_embedding,
        dtype="float32"
    )

    k = min(top_k, len(chunks))

    scores, indices = index.search(
        question_embedding,
        k
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx != -1:
            results.append({
                "text": chunks[idx]["text"],
                "page": chunks[idx]["page"],
                "score": float(score)
            })

    return results


# -----------------------------------------
# 8. GENERATE ANSWER USING GEMINI
# -----------------------------------------

def generate_answer(question, retrieved_chunks):

    if not API_KEY:
        raise ValueError(
            "Gemini API key is missing. "
            "Please add GEMINI_API_KEY to your .env file."
        )

    client = genai.Client(api_key=API_KEY)

    context = "\n\n".join(
        [
            f"[Page {item['page']}]\n{item['text']}"
            for item in retrieved_chunks
        ]
    )

    prompt = f"""
You are an AI document assistant.

Answer the user's question using ONLY the
information provided in the document context.

Instructions:
1. Give a clear and accurate answer.
2. Do not invent information.
3. If the answer is not present in the context,
   clearly say that it was not found in the PDF.
4. Explain the answer in simple language.
5. Mention relevant PDF page numbers.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2
        )
    )

    if not response.text:
        raise ValueError(
            "The AI model did not return an answer."
        )

    return response.text


# -----------------------------------------
# 9. SESSION STATE
# -----------------------------------------

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "index" not in st.session_state:
    st.session_state.index = None

if "history" not in st.session_state:
    st.session_state.history = []

if "document_name" not in st.session_state:
    st.session_state.document_name = None


# -----------------------------------------
# 10. PDF UPLOAD INTERFACE
# -----------------------------------------

st.sidebar.header("Upload your document")

uploaded_file = st.sidebar.file_uploader(
    "Choose a PDF file",
    type=["pdf"]
)

if uploaded_file is not None:

    if st.session_state.document_name != uploaded_file.name:

        with st.spinner("Processing your PDF..."):

            try:

                documents = extract_text_from_pdf(
                    uploaded_file
                )

                if not documents:
                    st.error(
                        "No readable text found. "
                        "The PDF may be scanned or image-based."
                    )

                else:

                    chunks = split_text_into_chunks(
                        documents
                    )

                    embedding_model = load_embedding_model()

                    embeddings = create_embeddings(
                        chunks,
                        embedding_model
                    )

                    index = create_faiss_index(
                        embeddings
                    )

                    st.session_state.chunks = chunks
                    st.session_state.index = index
                    st.session_state.history = []
                    st.session_state.document_name = (
                        uploaded_file.name
                    )

                    st.success("PDF processed successfully!")

            except Exception as error:

                st.error(f"PDF processing error: {error}")


# -----------------------------------------
# 11. DISPLAY DOCUMENT INFORMATION
# -----------------------------------------

if st.session_state.index is not None:

    st.sidebar.success("Document ready")

    st.sidebar.write(
        f"Document: {st.session_state.document_name}"
    )

    st.sidebar.write(
        f"Total text chunks: {len(st.session_state.chunks)}"
    )

    if st.sidebar.button("Clear document"):

        st.session_state.chunks = []
        st.session_state.index = None
        st.session_state.history = []
        st.session_state.document_name = None

        st.rerun()


# -----------------------------------------
# 12. QUESTION AND ANSWER INTERFACE
# -----------------------------------------

if st.session_state.index is None:

    st.info(
        "Please upload a PDF document from the sidebar "
        "to start asking questions."
    )

else:

    st.subheader("Ask questions about your PDF")

    # Display previous conversations

    for chat in st.session_state.history:

        with st.chat_message("user"):
            st.write(chat["question"])

        with st.chat_message("assistant"):
            st.markdown(chat["answer"])

            st.caption(
                "Source pages: " +
                ", ".join(
                    str(p) for p in chat["pages"]
                )
            )

    question = st.chat_input(
        "Ask something about your PDF..."
    )

    if question:

        st.session_state.history.append({
            "question": question,
            "answer": "Generating answer...",
            "pages": []
        })

        try:

            with st.spinner(
                "Searching your document and generating answer..."
            ):

                embedding_model = load_embedding_model()

                retrieved_chunks = retrieve_relevant_chunks(
                    question,
                    st.session_state.index,
                    st.session_state.chunks,
                    embedding_model
                )

                answer = generate_answer(
                    question,
                    retrieved_chunks
                )

                source_pages = sorted(
                    set(
                        item["page"]
                        for item in retrieved_chunks
                    )
                )

                st.session_state.history[-1] = {
                    "question": question,
                    "answer": answer,
                    "pages": source_pages
                }

                st.rerun()

        except Exception as error:

            st.session_state.history.pop()

            st.error(
                f"Unable to generate answer: {error}"
            )
