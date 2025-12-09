# Multimodal RAG System

A multimodal RAG (Retrieval-Augmented Generation) system for Mercedes-Benz dashboard warning lights.

Supports:
- 📝 Pure text queries
- 🖼️ Image-based queries  
- 🔄 Text + image hybrid queries

## Architecture

```
PDF Document
     │
     ▼
┌─────────────────────────────────────┐
│  1. PDF Parser (pdfplumber+PyMuPDF) │
│     Extract text + images           │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  2. Chunker (LangChain)             │
│     Split by semantic units         │
│     Associate images with text      │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  3. Embedder (OpenAI)               │
│     GPT-4o: Generate image desc     │
│     text-embedding-3: Embed text    │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  4. Vector Store (Chroma)           │
│     Store embeddings + metadata     │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  5. Retriever + Generator (GPT-4o) │
│     Retrieve relevant chunks        │
│     Generate answer with images     │
└─────────────────────────────────────┘
```

## Quick Start

### 1. Install Dependencies

```bash
python -m venv venv
source .venv/bin/activate  # Linux/Mac

pip install -r requirements.txt
```

### 2. Set OpenAI API Key

```bash
export OPENAI_API_KEY=your_api_key_here
```

### 3. Add PDF Files

```bash
cp /path/to/your/document.pdf data/pdfs/
```

### 4. Run Full Pipeline

```bash
python main.py all
```

Or run steps individually:

```bash
# Step 1: Parse PDFs
python main.py parse

# Step 2: Chunk documents  
python main.py chunk

# Step 3: Generate embeddings (requires API key)
python main.py embed

# Step 4: Query interface
python main.py query
```

## Project Structure

```
multimodal-chatbot-rag/
├── config/
│   └── config.yaml              # Configuration
├── data/
│   ├── pdfs/                    # Input PDF files
│   ├── parsed/                  # Parsed content + images
│   ├── chunks.json              # Chunked documents
│   ├── chunks_with_descriptions.json  # With image descriptions
│   └── vectorstore/             # Chroma vector database
├── src/
│   ├── pdf_parser.py            # PDF parsing module
│   ├── chunker.py               # Document chunking
│   ├── embedder.py              # Embedding generation
│   └── retriever.py             # RAG retrieval + generation
├── main.py                      # Main entry point
├── requirements.txt
└── README.md
```

## Usage Examples

### Text Query

```bash
python main.py query
# Then ask: "What does the ABS warning light mean?"
```

### Programmatic Usage

```python
from src.retriever import MultimodalRetriever

retriever = MultimodalRetriever()

# Text query
result = retriever.query("What should I do if my engine overheating light comes on?")
print(result["answer"])

# Image query (user uploads a photo)
result = retriever.query_with_image(
    "What is this warning light?",
    "path/to/user_photo.jpg"
)
print(result["answer"])
```

## API Costs

Estimated costs per document (22 chunks with images):
- Image descriptions (GPT-4o): ~$0.10-0.20
- Text embeddings: ~$0.001
- Queries: ~$0.01-0.03 per query

## Dependencies

- Python >= 3.9
- pdfplumber, pymupdf (PDF parsing)
- langchain, langchain-openai (RAG framework)
- chromadb (Vector database)
- openai (API client)
