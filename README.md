# RAG Llama Project

This project demonstrates how to run a **local Large Language Model (LLM)** using **LlamaIndex + HuggingFace Transformers** and generate responses using prompts and chat messages.

The program initializes an LLM, performs text completion, and demonstrates chat-style interaction using system and user roles.

---

# Environment Setup

### 1. Clone or Download the Project

Place the project folder anywhere on your machine.

Example:

```
C:\Semester4\reinforement\RAGLlama3
```

---

# Create Virtual Environment

Inside the project folder run:

```
python -m venv ragl3
```

---

# Activate Virtual Environment

### Windows (PowerShell)

```
C:\venv\ragl3\Scripts\Activate.ps1
```

You should see:

```
(ragl3) PS C:\Semester4\reinforement\RAGLlama3>
```

---

# Install Required Packages

Run:

```
pip install llama-index-core
pip install llama-index-llms-huggingface
pip install llama-index-embeddings-huggingface
pip install transformers==4.44.2
pip install sentence-transformers==2.7.0
pip install tokenizers==0.19.1
pip install huggingface-hub
pip install numpy==1.26.4
pip install setuptools
```

---

# HuggingFace Login (Required for some models)

Run:

```
hf auth login
```

Paste your HuggingFace access token.

You can generate a token here:

https://huggingface.co/settings/tokens

---

# Run the Program

Inside the activated environment run:

```
python RAGLlama3.py
```

The program will:

1. Initialize the LLM
2. Generate a completion response
3. Generate a chat response using system and user roles

---

# Project Structure

```
RAGLlama3/
│
├── RAGLlama3.py        # Main program
├── LLMInit.py          # LLM initialization
├── LLMtasks.py         # Helper functions for generation
├── data/               # Folder for documents (PDFs if using RAG)
└── README.md
```

---

# Example Chat Interaction

System Role:

```
You are the new president of Robotics club at University of Bridgeport.
```

User Prompt:

```
Introduce your club to other engineering students.
```

The LLM generates a response introducing the robotics club.

---

# Notes

* This project runs **locally on CPU**.
* For faster performance a **GPU environment is recommended**.
* Smaller models such as **TinyLlama** are used for CPU compatibility.

---

# References

LlamaIndex Documentation
https://docs.llamaindex.ai

HuggingFace Transformers
https://huggingface.co/docs/transformers
