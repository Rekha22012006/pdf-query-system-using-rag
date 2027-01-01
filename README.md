
# AI-Powered PDF Query System Using RAG

## Project Overview

This project is an AI-powered document question-answering
system that allows users to upload PDF documents and ask
questions using natural language.

It uses Retrieval-Augmented Generation (RAG) to retrieve
relevant information from PDF documents and generate
context-aware answers using Google's Gemini LLM.

## Technologies Used

- Python
- Streamlit
- PyPDF
- Sentence Transformers
- FAISS
- Gemini API
- NumPy

## System Architecture

PDF Upload
    |
Text Extraction
    |
Text Chunking
    |
Embedding Generation
    |
FAISS Vector Database
    |
Semantic Retrieval
    |
Gemini LLM
    |
Generated Answer

## Features

- Upload PDF documents.
- Extract text from PDF pages.
- Split documents into smaller chunks.
- Generate text embeddings.
- Perform semantic similarity search.
- Generate answers using Gemini.
- Display source page references.
- Interactive Streamlit interface.

## Installation

1. Clone the repository.

2. Install the required libraries:

   pip install -r requirements.txt

3. Create a .env file.

4. Add your Gemini API key:

   GEMINI_API_KEY=your_api_key

5. Run the application:

   streamlit run app.py

## Future Enhancements

- Support multiple PDF documents.
- Add conversation memory.
- Support scanned PDFs using OCR.
- Improve retrieval accuracy.
- Add answer evaluation.

## Author

G.Rekha vinaya veni
B.Tech - Computer Science and Artificial Intelligence
