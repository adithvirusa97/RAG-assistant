# Document & YouTube RAG Assistant

A Django-based Retrieval-Augmented Generation (RAG) application that allows users to upload PDF and TXT documents, ingest English YouTube transcripts, and ask questions about their content.

The application uses Sentence Transformers to generate text embeddings, FAISS for similarity-based retrieval, and Groq-hosted LLM inference to generate context-grounded answers with source references.

## Features

- Upload and index PDF and TXT documents.
- Ingest English YouTube transcripts using a video URL.
- Split documents and transcripts into overlapping text chunks.
- Generate embeddings using `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional embeddings).
- Store and retrieve embeddings using a persistent FAISS index.
- Perform similarity-based retrieval with a configurable threshold.
- Generate context-grounded answers using the Groq API.
- Return structured source references separately from generated answers.
- Display source filenames, relevant page numbers, document IDs, and URLs where available.
- Detect duplicate uploaded files using SHA-256 content hashes.
- Prevent duplicate document and YouTube transcript ingestion.
- List and delete indexed documents.
- Maintain conversation history.
- Support conversation renaming and deletion.
- Handle empty vector stores without preventing application startup.

## Technology Stack

| Component | Technology |
|---|---|
| Backend / Web Framework | Python, Django |
| Document Loading | LangChain Community Loaders, PyMuPDF |
| Text Splitting | RecursiveCharacterTextSplitter |
| Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| Similarity Search | IndexFlatIP |
| LLM | Groq API |
| Default LLM Model | openai/gpt-oss-120b |
| YouTube Transcripts | YouTube Transcript API |
| Relational Database | PostgreSQL |
| Containerization | Docker |

## Architecture

```mermaid
flowchart TD
    U[User] --> UI[Django Web Interface]
    UI --> V[Django Views and Services]

    V -->|Upload PDF / TXT| L[Document Loaders]
    V -->|YouTube URL| Y[YouTube Transcript Loader]

    L --> S[Text Chunking]
    Y --> S

    S --> E[Sentence Transformers Embeddings]
    E --> F[(FAISS Vector Store)]
    F --> FS[(Persistent FAISS Index and Metadata)]

    UI -->|Question| V
    V --> Q[Query Embedding]
    Q --> F

    F -->|Relevant Chunks| C[Context Construction]
    C --> G[Groq LLM]
    G --> A[Answer and Structured Sources]
    A --> UI

    V <--> DB[(PostgreSQL)]
    DB --- H[Conversation and Message History]
```

## RAG Query Flow

1. The user submits a question through the Django web interface.
2. The question is converted into an embedding using the same Sentence Transformers model used during document ingestion.
3. FAISS searches the vector index and retrieves the nearest matching chunks.
4. Retrieved chunks are filtered using the configured `MIN_SIMILARITY` threshold.
5. The remaining relevant text chunks are combined into a context.
6. The context and question are passed to the Groq LLM.
7. The LLM generates an answer using only the supplied context.
8. If the available context does not contain the answer, the application returns an appropriate "I don't know" response.
9. The application returns the generated answer and structured source references separately.

Source references can contain:
- Source filename or URL.
- Relevant page numbers, where available.
- Document ID.
- Source URL, for YouTube content.

## Document Ingestion Flow

### PDF and TXT Documents

1. The user uploads a supported document.
2. The application validates the file and checks for duplicates using SHA-256 content hashing.
3. The document loader extracts the content.
4. The extracted content is split into overlapping chunks.
5. Sentence Transformers generates embeddings for the chunks.
6. The embeddings and associated metadata are added to FAISS.
7. The updated vector index and metadata are persisted.

### YouTube Transcripts

1. The user submits a YouTube video URL.
2. The application extracts the video ID.
3. The YouTube Transcript API retrieves the available English transcript.
4. The transcript is split into overlapping chunks.
5. Embeddings are generated for the transcript chunks.
6. The embeddings and metadata are stored in FAISS.
7. Duplicate video ingestion is prevented.

## Empty-Store Behavior

The application supports startup even when no documents have been indexed.

When an existing FAISS index is available, the application loads the persisted index and its metadata.

When the index is missing, the application initializes an empty vector store. Existing documents in the configured data directory can be loaded during initial indexing.

Files inside `data/uploads/` are excluded from bulk directory indexing because uploaded documents are handled separately through the upload workflow.

The first successful document or YouTube ingestion creates and persists the FAISS index and metadata.

Questions submitted before any content is indexed return an appropriate no-relevant-results response rather than preventing the application from starting.

## Project Structure

```text
.
├── app.py                  # Optional command-line RAG entry point
├── src/
│   ├── config.py           # RAG configuration and paths
│   ├── data_loader.py      # PDF, TXT, CSV and YouTube loaders
│   ├── embedding.py        # Text splitting and embedding generation
│   ├── search.py           # Similarity retrieval and Groq answer generation
│   └── vector_store.py     # FAISS operations and metadata persistence
├── webapp/
│   ├── config/             # Django project configuration
│   └── rag/                # Django application, views, services and models
├── data/                   # Local source documents (not committed)
│   └── uploads/            # Uploaded documents
├── faiss_store/            # Persistent FAISS index and metadata
├── env/
│   ├── .env                # Application environment variables
│   └── docker.env          # Docker environment variables
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Configuration

The application uses environment variables for API credentials and database configuration.

Create the environment directory:

```bash
mkdir -p env
```

### Groq API Configuration

Create `env/.env`:

```dotenv
GROQ_API_KEY=your_groq_api_key
```

### Local PostgreSQL Configuration

For a local development setup, export the following environment variables:

```bash
export POSTGRES_DB=rag_chat
export POSTGRES_USER=rag_user
export POSTGRES_PASSWORD=your_database_password
export DB_HOST=localhost
export DB_PORT=5432
```

### Docker PostgreSQL Configuration

For Docker Compose, create `env/docker.env` with the following environment variables:

```dotenv
POSTGRES_DB=rag_chat
POSTGRES_USER=rag_user
POSTGRES_PASSWORD=your_database_password
DB_HOST=db
DB_PORT=5432
```

Docker Compose loads these environment variables into the respective containers.

Keep actual database passwords and API keys out of source control. The `env/`, `data/`, and `faiss_store/` directories contain environment-specific or runtime data and should be excluded from Git.

## Running Locally

### Requirements

- Python 3.12
- PostgreSQL
- Groq API key

### Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create the required directories:

```bash
mkdir -p data faiss_store
```

Apply database migrations:

```bash
python webapp/manage.py migrate
```

Start the Django development server:

```bash
python webapp/manage.py runserver
```

Open the application:

```text
http://127.0.0.1:8000/
```

## Running with Docker Compose

Create the required environment files:

- `env/.env`
- `env/docker.env`

Build and start the application:

```bash
docker compose up --build
```

Run database migrations:

```bash
docker compose exec web python webapp/manage.py makemigrations
docker compose exec web python webapp/manage.py migrate
```

Replace `web` with your Django service name if it is different in `docker-compose.yml`.

The Django application is exposed on port `8000`.

PostgreSQL data is stored in the named Docker volume `postgres_data`. The application mounts the local `data/` and `faiss_store/` directories so source documents and vector index data persist between container restarts.

## Configuration Options

The main RAG configuration settings are defined in `src/config.py`.

| Setting | Default | Description |
|---|---|---|
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence Transformers embedding model |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Groq-hosted LLM model |
| `DEFAULT_TOP_K` | `5` | Maximum number of nearest chunks retrieved |
| `CHUNK_SIZE` | `1000` | Target chunk size |
| `CHUNK_OVERLAP` | `100` | Overlap between consecutive chunks |
| `MIN_SIMILARITY` | `0.30` | Minimum similarity score for retrieved chunks |

### Similarity Search

The application uses FAISS `IndexFlatIP` for vector similarity search.

Embeddings are normalized before indexing, allowing inner product similarity to behave like cosine similarity.

The `MIN_SIMILARITY` setting controls which retrieved chunks are considered relevant enough to include in the LLM context.

## Current Scope and Limitations

- PDF and TXT uploads are supported through the web application.
- CSV loading is available through the document-loading pipeline.
- YouTube transcript ingestion currently supports English transcripts.
- The application requires a valid Groq API key when answer generation is needed.
- Answer quality depends on document content, retrieval relevance, chunking, and the selected LLM.
- The FAISS index and metadata are stored locally.
- The Docker Compose configuration currently runs Django's development server.

## Future Improvements

Potential areas for further development include:

- Automated evaluation of retrieval quality and answer relevance.
- More advanced retrieval strategies.
- Support for additional document formats.
- Improved document processing and ingestion monitoring.
- Production deployment with a dedicated application server.
- Authentication and user-level document management.