FROM python:3.10

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
```

---

**`requirements.txt`** — add these to yours:
```
fastapi
uvicorn
llama-index
llama-index-embeddings-huggingface
llama-index-llms-huggingface
transformers
torch
accelerate
sentence-transformers
nest-asyncio
bitsandbytes
pymupdf
huggingface-hub