from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import asyncio
from llama_index.core.agent import ReActAgent
from llama_index.core.workflow import Context
from llama_index.core import StorageContext, load_index_from_storage, Settings
from llama_index.core.tools import QueryEngineTool, ToolMetadata, FunctionTool
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import fitz
from llama_index.core import Document, VectorStoreIndex
from LLMInit import initialize_LLM
from RAGMathFunctions import multiply, add, subtract, divide, compute_circle_area

app = FastAPI()

# Allow frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class Query(BaseModel):
    question: str

# Global agent — loaded once at startup
agent = None

def load_pdf_with_pymupdf(filepath):
    doc = fitz.open(filepath)
    documents = []
    for page_num in range(len(doc)):
        text = doc[page_num].get_text()
        if text.strip():
            documents.append(Document(
                text=text,
                metadata={"page": page_num, "source": filepath}
            ))
    return documents

def build_or_load_index(persist_dir, pdf_path):
    import os
    if os.path.exists(persist_dir):
        storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
        return load_index_from_storage(storage_context)
    else:
        docs = load_pdf_with_pymupdf(pdf_path)
        index = VectorStoreIndex.from_documents(docs)
        index.storage_context.persist(persist_dir=persist_dir)
        return index

@app.on_event("startup")
async def startup():
    global agent
    print("Loading LLM...")
    llm = initialize_LLM()

    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
    Settings.embed_model = embed_model
    Settings.llm = llm
    Settings.chunk_size = 256
    Settings.chunk_overlap = 50

    lyft_index = build_or_load_index("storage_lyft", "data/lyft_2021.pdf")
    uber_index = build_or_load_index("storage_uber", "data/uber_2021.pdf")

    lyft_engine = lyft_index.as_query_engine(similarity_top_k=10)
    uber_engine = uber_index.as_query_engine(similarity_top_k=10)

    tools = [
        FunctionTool.from_defaults(fn=multiply),
        FunctionTool.from_defaults(fn=add),
        FunctionTool.from_defaults(fn=subtract),
        FunctionTool.from_defaults(fn=divide),
        FunctionTool.from_defaults(fn=compute_circle_area),
        QueryEngineTool(
            query_engine=lyft_engine,
            metadata=ToolMetadata(
                name="lyft_10k",
                description="Provides Lyft financial data for 2021. Use detailed plain text questions.",
            ),
        ),
        QueryEngineTool(
            query_engine=uber_engine,
            metadata=ToolMetadata(
                name="uber_10k",
                description="Provides Uber financial data for 2021. Use detailed plain text questions.",
            ),
        ),
    ]

    agent = ReActAgent(tools=tools, llm=llm, verbose=True)
    print("✅ Agent ready!")

@app.post("/ask")
async def ask(query: Query):
    global agent
    ctx = Context(agent)
    handler = agent.run(query.question, ctx=ctx)
    response = await handler
    return {"answer": str(response)}

@app.get("/health")
def health():
    return {"status": "ok"}
```

---

**`README.md`** — this tells HuggingFace Spaces how to run your app:
```
---
title: RAGLlama3
emoji: 🔍
colorFrom: purple
colorTo: blue
sdk: docker
pinned: false
---