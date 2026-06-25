# LangChain RAG Migration

This branch keeps the production API contract intact while replacing selected manual RAG components with modern LangChain abstractions.

The goal is not to maximize LangChain usage. The goal is to use LangChain where it improves clarity, maintainability, or production readiness, while preserving good existing engineering where it is already simpler and more explicit.

## Branch And Deployment Strategy

- Manual RAG remains available on `main`.
- LangChain RAG work lives on `langchain-rag`.
- The existing Vercel production deployment should remain the manual implementation unless a separate Vercel project or branch deployment is created for this branch.
- Both versions should be demonstrable side by side.

## Before Architecture

```mermaid
flowchart TD
    A["FastAPI UploadFile"] --> B["Read bytes"]
    B --> C["Custom PDF/TXT/CSV extraction"]
    C --> D["Manual character chunking"]
    D --> E["OpenAI SDK embeddings"]
    E --> F["Custom SQL insert into Neon pgvector"]

    G["Question"] --> H["OpenAI SDK query embedding"]
    H --> I["Custom SQL vector search"]
    I --> J["Manual context string"]
    J --> K["OpenAI SDK chat completion"]
    K --> L["Answer + sources"]
```

## After Architecture

```mermaid
flowchart TD
    A["FastAPI UploadFile"] --> B["Read bytes"]
    B --> C["Custom PDF/TXT/CSV extraction kept"]
    C --> D["LangChain Document objects"]
    D --> E["RecursiveCharacterTextSplitter"]
    E --> F["OpenAIEmbeddings"]
    F --> G["Existing SQL insert into Neon pgvector"]

    H["Question"] --> I["OpenAIEmbeddings query embedding"]
    I --> J["Existing SQL vector search"]
    J --> K["ChatPromptTemplate"]
    K --> M["ChatOpenAI"]
    M --> N["StrOutputParser"]
    N --> O["Answer + sources"]
```

## File-by-File Migration Summary

### `requirements.txt`

Added:

- `langchain-core`
- `langchain-openai`
- `langchain-text-splitters`

Not added:

- `langchain`
- `langchain-community`
- `langchain-postgres`

Reason: this branch uses only the packages it imports directly. The top-level `langchain` package is not needed for this implementation, and keeping it out avoids pulling in broader orchestration dependencies that are outside this project's current scope. `langchain-postgres` is not added because this branch intentionally keeps the existing SQL + pgvector implementation for now.

### `api/rag_backend/chunking.py`

Manual:

Custom character-window splitter with fixed chunk size and overlap.

LangChain:

`RecursiveCharacterTextSplitter`

Why LangChain does this:

Recursive splitting tries larger semantic separators first, then falls back to smaller separators when needed. This usually preserves paragraphs and sentence-like boundaries better than slicing text by character offsets.

Advantages:

- More standard production RAG splitting behavior.
- Preserves the existing `TextChunk` output shape.
- Keeps API and database code unchanged.
- Makes chunking strategy easier to explain in interviews.

Tradeoffs:

- Chunk boundaries may differ from the manual implementation.
- The splitter is less transparent than a few lines of manual slicing.
- Any change in chunking can affect retrieval results and should be tested with real PDFs.

### `api/rag_backend/embeddings.py`

Manual:

Direct OpenAI SDK call:

```python
client.embeddings.create(...)
```

LangChain:

`OpenAIEmbeddings`

Why LangChain does this:

LangChain standardizes embedding model calls behind an embedding interface that can be reused by splitters, retrievers, and vector-store integrations.

Advantages:

- Cleaner provider abstraction.
- Still uses the OpenAI API and existing env vars.
- Preserves `embed_texts()` return shape for the rest of the app.

Tradeoffs:

- Less direct visibility into the exact OpenAI request object.
- Error behavior is one abstraction layer higher, so explicit exception handling still matters.

### `api/rag_backend/vector_store.py`

Manual:

Custom SQL with Neon PostgreSQL and pgvector:

```sql
ORDER BY embedding <=> query_vector
```

LangChain:

Not replaced in this branch.

Why kept:

The existing implementation is clear, small, production-friendly, and tailored to the app's schema. Replacing it with LangChain PGVector would introduce a LangChain-managed schema and collection abstraction before there is a clear engineering need.

Advantages:

- Keeps the same Neon database.
- Keeps the same tables.
- Avoids migration risk.
- Makes vector retrieval easy to explain because the SQL is visible.
- Avoids adding an unused `langchain-postgres` dependency.

Tradeoffs:

- The app does not get LangChain's vector-store portability yet.
- Metadata filtering and retriever adapters remain custom work.
- Future LangChain retriever patterns may require a wrapper around this SQL layer.

### `api/rag_backend/rag.py`

Manual:

String-built prompt plus direct OpenAI SDK chat completion.

LangChain:

- `ChatPromptTemplate`
- `ChatOpenAI`
- `StrOutputParser`
- LCEL pipe composition

Why LangChain does this:

LangChain separates prompt construction, model invocation, and output parsing into composable runnables. This keeps the RAG answer path explicit while making the prompt/model boundary cleaner.

Advantages:

- Prompt is structured rather than manually concatenated around a chat request.
- Chat model is replaceable through a standard interface.
- LCEL composition is modern LangChain and avoids deprecated chains.
- Existing source mapping stays explicit and understandable.

Tradeoffs:

- Slightly more framework vocabulary to learn.
- Direct OpenAI SDK calls are simpler for very small applications.
- LCEL should be kept small here to avoid hiding the retrieval flow.

## API Contract Preserved

Unchanged endpoints:

- `GET /api/health`
- `POST /api/upload`
- `POST /api/chat`

Unchanged response models:

- `UploadResponse`
- `ChatResponse`
- `Source`

The frontend should not need any changes for this backend refactor.

## Architectural Decisions Not Taken

### Why not replace document extraction with LangChain loaders?

LangChain loaders such as `PyPDFLoader`, `CSVLoader`, and `TextLoader` are useful when files already exist on disk. This app receives `UploadFile` bytes through FastAPI and runs on Vercel, where durable local file storage is not appropriate.

Writing temporary files only to satisfy loader APIs would add operational complexity without a clear benefit. The existing byte-based extraction is better suited to this app.

### Why Neon + pgvector instead of Pinecone?

Neon + pgvector keeps relational metadata and vector search in one PostgreSQL database. It is simpler for this portfolio deployment and avoids another hosted vector database account, client, and billing surface.

### Why not Qdrant?

Qdrant is a strong vector database, but it would add another service and migration path. The app already works on Neon pgvector, and PostgreSQL is enough for the current document volume and demo goals.

### Why not Weaviate?

Weaviate is powerful but heavier than this app needs. It introduces its own schema, deployment model, and operational concepts. The current RAG system does not need those capabilities yet.

### Why not Chroma?

Chroma was appropriate for the original local MVP. It was not ideal for Vercel production because the app needs durable hosted persistence, and Vercel's filesystem is not a durable vector-store location.

### Why not LangChain PGVector now?

LangChain PGVector can be useful, but it uses its own collection abstraction and schema expectations. The current SQL implementation is compact, explicit, and already deployed successfully. Replacing it now would add migration complexity without enough benefit.

### Why not LangGraph?

LangGraph is better suited for stateful, multi-step, agentic workflows. This app is a deterministic RAG chatbot: upload, retrieve, answer, cite. Adding LangGraph now would be feature creep.

### Why not agents or tool-calling?

The chatbot should answer from retrieved document context only. Agents and tool calling would add nondeterminism and make grounding harder to explain.

### Why not `RetrievalQA`?

`RetrievalQA` is a legacy-style abstraction. It hides important steps that this project intentionally wants to expose: embedding, retrieval, prompt construction, model call, and source mapping.

### Why not `ConversationalRetrievalChain`?

This app does not currently need conversational memory or chat-history-aware retrieval. Adding that chain would solve a problem the product does not have yet.

### Why not `load_qa_chain`?

It is an older helper pattern and less aligned with modern Runnable/LCEL composition.

### Why this retriever instead of another retriever?

The current retriever is explicit pgvector SQL using cosine distance through the `<=>` operator. It is transparent, easy to debug, and already supports the app's citation needs. More advanced retrievers can be considered when there is a concrete retrieval quality problem.

## Validation Checklist

- Health endpoint returns env status.
- PDF upload creates chunks and indexes vectors.
- TXT upload creates chunks and indexes vectors.
- CSV upload creates chunks and indexes vectors.
- Unsupported files return a friendly error.
- Empty files return a friendly error.
- Chat returns grounded answers.
- Chat returns source citations.
- Unrelated questions are refused when context does not support an answer.
- Vercel deployment works on a separate LangChain deployment target.

## Future Roadmap

Possible future improvements:

- Add a small custom retriever class wrapping existing SQL for a cleaner LangChain retriever interface.
- Evaluate LangChain PGVector only if metadata filtering, portability, or retriever adapters become more valuable than direct SQL transparency.
- Add reranking for larger corpora.
- Add document deletion and re-indexing workflows.
- Add chat-history-aware retrieval.
- Explore LangGraph only when the app needs multi-step workflows, tool use, or stateful agent behavior.
