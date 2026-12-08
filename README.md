# Document & YouTube RAG Assistant

A Django-based Retrieval-Augmented Generation (RAG) application for asking questions about your own documents and English YouTube video transcripts.

This project started as a hands-on exploration of RAG: understanding document ingestion, chunking, embeddings, vector search and LLM-based answer generation. I then integrated the pipeline into a Django application so it could be used through an interactive web interface rather than only through scripts or notebooks.

The application uses Sentence Transformers to create embeddings, FAISS for similarity-based retrieval, Groq for LLM inference, and PostgreSQL to persist chat conversations and messages.

## Features

### RAG and document ingestion
- Upload PDF and TXT files through the Django interface.
- Ingest English YouTube transcripts using a YouTube video URL.
- Load PDF, TXT and CSV files from the local data directory through the document-loading pipeline.
- Split content into overlapping chunks before embedding.
- Generate 384-dimensional embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
- Store embeddings and metadata in a persistent FAISS index.
- Retrieve relevant chunks using similarity search and a configurable score threshold.
- Generate context-grounded answers with the Groq API.
- Return source references separately from the generated answer.

### Document management
- List indexed documents.
- View document details and associated metadata.
- Delete indexed documents.
- Detect duplicate uploaded files using SHA-256 content hashes.
- Prevent duplicate YouTube video ingestion.

### Chat interface
- Ask questions through the Django web UI.
- Create and manage multiple conversations.
- Rename and delete conversations.
- Persist conversation messages and source references in PostgreSQL.
- Retrieve previous conversation history.

### Application behavior
- Start with an empty vector store when no FAISS index exists.
- Load existing persisted FAISS data on startup.
- Return a no-relevant-context response when the indexed content cannot answer a question.

## Technology Stack

| Area | Technology |
|---|---|
| Programming language | Python 3.12 |
| Web framework | Django |
| Application server | Gunicorn |
| Document loaders | LangChain Community, PyMuPDF |
| CSV loading | LangChain CSVLoader |
| Text splitting | RecursiveCharacterTextSplitter |
| Embeddings | Sentence Transformers |
| Embedding model | `all-MiniLM-L6-v2` |
| Vector store | FAISS (`faiss-cpu`) |
| Similarity search | FAISS `IndexFlatIP` |
| LLM integration | LangChain Groq |
| LLM provider/model | Groq API / `openai/gpt-oss-120b` |
| YouTube transcripts | `youtube-transcript-api` |
| Relational database | PostgreSQL |
| Containerization | Docker |

## Architecture

```mermaid
flowchart TD
    U[User] --> UI[Django Web Interface]
    UI --> V[Django Views and Services]

    V -->|PDF / TXT upload| DL[Document Loaders]
    V -->|YouTube URL| YT[YouTube Transcript Loader]

    DL --> CH[Text Chunking]
    YT --> CH
    CH --> EM[Sentence Transformers]
    EM --> VS[(FAISS Vector Store)]
    VS --> FS[(Persistent Index and Metadata)]

    UI -->|Question| V
    V --> QE[Query Embedding]
    QE --> VS
    VS -->|Relevant chunks| CTX[Context Construction]
    CTX --> LLM[Groq LLM]
    LLM --> ANS[Answer and Source References]
    ANS --> UI

    V <--> DB[(PostgreSQL)]
    DB --- HIST[Conversations and Messages]
```

## How RAG Works in This Application

1. A user submits a question through the Django chat interface.
2. The question is converted into an embedding using the same Sentence Transformers model used for document ingestion.
3. FAISS searches the vector index for the nearest matching chunks.
4. Results below the configured `MIN_SIMILARITY` threshold are filtered out.
5. The remaining chunks are assembled into context.
6. The question and retrieved context are sent to the Groq-hosted LLM.
7. The LLM generates an answer based on the supplied context.
8. If no relevant chunks are available, the application returns a response indicating that the answer is not available in the indexed content.
9. The answer and structured source references are returned to the Django interface.

Source references may include the source filename or URL, page numbers (where available), document ID and YouTube URL.

## Document Ingestion

### PDF and TXT uploads through the web UI

1. The user selects a PDF or TXT file.
2. The application validates the file type.
3. A SHA-256 hash is calculated to check whether the same file has already been indexed.
4. The appropriate loader extracts the document content.
5. The content is split into chunks.
6. Embeddings are generated and added to FAISS with associated metadata.
7. The FAISS index and metadata are persisted.

### YouTube transcript ingestion

1. The user submits a YouTube URL or video ID.
2. The application extracts and validates the video ID.
3. `youtube-transcript-api` attempts to retrieve an English transcript.
4. The transcript is split into chunks and embedded.
5. The embeddings and transcript metadata are added to FAISS.
6. Existing video IDs are checked to prevent duplicate ingestion.

Transcript retrieval depends on YouTube transcript availability and access from the environment running the application.

### Local bulk document loading

The document-loading pipeline can load PDF, TXT and CSV files placed in the configured `data/` directory. Files inside `data/uploads/` are excluded from this bulk-loading process because uploaded documents are handled separately through the web workflow.

## Project Structure

```text
.
├── app.py                       # Optional command-line RAG entry point
├── src/
│   ├── __init__.py
│   ├── config.py                # RAG settings, paths and model configuration
│   ├── data_loader.py           # PDF, TXT, CSV and YouTube transcript loaders
│   ├── embedding.py             # Text splitting and embedding generation
│   ├── search.py                # Retrieval and Groq answer generation
│   └── vector_store.py          # FAISS indexing, search and metadata operations
├── webapp/
│   ├── manage.py
│   ├── config/
│   │   ├── settings.py           # Django settings and PostgreSQL configuration
│   │   ├── urls.py
│   │   └── wsgi.py
│   └── rag/
│       ├── migrations/           # Database migrations
│       ├── templates/rag/         # Django chat interface
│       ├── models.py              # Conversation and ChatMessage models
│       ├── services.py            # RAG and persistence integration
│       ├── views.py               # Chat, upload and management endpoints
│       └── urls.py
├── data/                         # Local source documents (not committed)
│   └── uploads/                  # Uploaded documents
├── faiss_store/                  # Persisted FAISS index and metadata
├── env/
│   ├── .env                      # Groq API key and application secrets
│   └── docker.env                # Docker/PostgreSQL environment variables
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

Runtime directories such as `data/`, `faiss_store/` and `env/` are environment-specific and should not contain committed secrets or private documents.

## Configuration

Create the environment directory:

```bash
mkdir -p env data faiss_store
```

### 1. Groq API key

Create `env/.env`:

```dotenv
GROQ_API_KEY=your_groq_api_key
```

The RAG configuration reads this file to initialize the Groq integration. The key is required when the application needs to generate an answer.

### 2. PostgreSQL settings for Docker Compose

Create `env/docker.env`:

```dotenv
POSTGRES_DB=rag_chat
POSTGRES_USER=rag_user
POSTGRES_PASSWORD=change_this_password
DB_HOST=db
DB_PORT=5432
```

Docker Compose uses this file to configure the PostgreSQL container and passes the database settings to the Django container.

### 3. PostgreSQL settings for local development

For a local PostgreSQL instance, configure the following environment variables in your shell or development environment:

```bash
export POSTGRES_DB=rag_chat
export POSTGRES_USER=rag_user
export POSTGRES_PASSWORD=change_this_password
export DB_HOST=localhost
export DB_PORT=5432
```

The Django settings read these variables directly from the process environment.

> Keep API keys, passwords and production secrets out of Git. Use strong values for deployment and configure the appropriate Django `ALLOWED_HOSTS` and `SECRET_KEY` for your environment.

## Run Locally

### Prerequisites

- Python 3.12
- PostgreSQL
- A Groq API key
- Git

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <repository-directory>
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create `env/.env` with your `GROQ_API_KEY`, and export the PostgreSQL variables as described above.

Ensure PostgreSQL is running and that the configured database and user exist.

### 5. Create runtime directories and apply migrations

```bash
mkdir -p data faiss_store
python webapp/manage.py migrate
```

### 6. Start Django

```bash
python webapp/manage.py runserver
```

Open the application at:

```text
http://127.0.0.1:8000/
```

The local Django development server is intended for development, not production deployment.

## Run with Docker Compose

### 1. Configure environment files

Create both files:

- `env/.env` — contains `GROQ_API_KEY`.
- `env/docker.env` — contains the PostgreSQL variables shown above.

### 2. Build and start the containers

```bash
docker compose up --build -d
```

The Compose configuration starts PostgreSQL and the Django application. The web container runs Django through Gunicorn.

### 3. Apply database migrations

```bash
docker compose exec web python webapp/manage.py migrate
```

The project already includes an initial migration, so applying migrations is sufficient for a fresh setup.

### 4. Open the application

```text
http://127.0.0.1:8000/
```

Useful commands:

```bash
# View container status
docker compose ps

# Follow application logs
docker compose logs -f web

# Follow PostgreSQL logs
docker compose logs -f db

# Stop the containers
docker compose down
```

### Docker persistence

- PostgreSQL data is stored in the named Docker volume `postgres_data`.
- `data/` is mounted from the host into the web container.
- `faiss_store/` is mounted from the host into the web container.
- The Django application and RAG source directories are mounted into the web container by the Compose configuration.

Stopping containers does not remove the PostgreSQL named volume. Avoid `docker compose down -v` unless you intentionally want to remove the volume and its database contents.

## RAG Configuration

The main RAG settings are defined in `src/config.py`.

| Setting | Default | Description |
|---|---:|---|
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence Transformers embedding model |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Model requested through the Groq API |
| `DEFAULT_TOP_K` | `5` | Number of nearest chunks requested from FAISS |
| `CHUNK_SIZE` | `1000` | Target chunk size |
| `CHUNK_OVERLAP` | `100` | Overlap between consecutive chunks |
| `MIN_SIMILARITY` | `0.30` | Minimum score for including a retrieved chunk in the LLM context |

### Similarity search

The vector store uses FAISS `IndexFlatIP`. Embeddings are normalized before indexing, so inner-product scores can be used as cosine-similarity scores.

The retrieval flow first requests the nearest chunks and then filters them using `MIN_SIMILARITY`. If no chunks meet the threshold, the application does not send an empty context to the LLM.

## Data and Persistence

The application uses two types of persistence:

- **FAISS:** Stores document chunk embeddings and associated metadata in the `faiss_store/` directory.
- **PostgreSQL:** Stores chat conversations and messages, including source references returned with assistant responses.

The vector index is separate from the relational database. Back up both the PostgreSQL data and the FAISS files if you need to preserve the complete application state.

If the FAISS index does not exist, the RAG component initializes an empty vector store. It can then load supported files found in the configured data directory during initialization. The first successful ingestion persists the index and metadata.

## Current Scope and Limitations

- The web upload workflow supports PDF and TXT files.
- CSV loading is available through the local bulk document-loading pipeline; CSV upload is not exposed in the current web upload workflow.
- YouTube transcript ingestion requests English transcripts. A transcript may not be available for every video.
- YouTube may restrict transcript requests depending on network, IP or request activity.
- Answer generation requires a valid Groq API key and an available configured model.
- Retrieval and answer quality depend on source content, chunking, embedding similarity and the LLM.
- FAISS data is stored locally; it is not a hosted vector database.
- The current Django models persist conversations and messages, but the application does not currently implement user-level ownership or authentication for chat/document access.
- Gunicorn is used in Docker Compose, but a complete production deployment still needs environment-specific security, HTTPS/reverse-proxy, static-file and operational configuration.

## Possible Next Improvements

- Add user authentication and per-user document/conversation access.
- Add streaming responses to the chat interface.
- Move long-running ingestion tasks to a background worker.
- Add retrieval and answer-quality evaluation.
- Explore reranking and hybrid retrieval.
- Add support for more document formats.
- Add automated tests for ingestion, retrieval and conversation workflows.
- Add deployment configuration for HTTPS, static files, monitoring and backups.

## Learning Outcome

This project helped me move from understanding individual RAG components to integrating them into a working application. It brought together document processing, embeddings, vector search, LLM integration, Django, PostgreSQL and Docker in one end-to-end workflow.

The goal was not just to build a chatbot, but to understand how a RAG pipeline works and how it can be exposed through a practical backend application and user interface.