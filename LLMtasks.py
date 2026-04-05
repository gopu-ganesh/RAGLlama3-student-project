from llama_index.core.llms import ChatMessage 
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader 
from llama_index.embeddings.huggingface import HuggingFaceEmbedding 
from llama_index.core import Settings 
 
def LLM_generation_complete(llm, statement): 
    response = llm.complete(statement) 
    return response  # without using RAG i.e., any additional info 
     
def LLM_generation_chat(llm, messages):
    # messages is a list[ChatMessage]
    resp = llm.chat(messages)
    return resp.message.content
 
# -------------RAG based on text files--------------- 
def LLM_RAG_simple(llm, prompt, rag_input_files, topk):  
    documents = SimpleDirectoryReader( 
        input_files=rag_input_files  # documents contain info about domain knowledge  
        # e.g. MS in AI at UB 
    ).load_data() 
 
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5") 
    # bge embedding model 
    Settings.embed_model = embed_model 
    Settings.llm = llm 
    index = VectorStoreIndex.from_documents(documents) 
     
    # create query engine 
    query_engine = index.as_query_engine(similarity_top_k=topk) # 
    response = query_engine.query(prompt) 
    return response 
