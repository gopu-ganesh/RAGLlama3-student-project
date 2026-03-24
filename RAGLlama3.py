import sys
import torch
import json
from typing import Sequence, List

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
    Settings,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.llms import ChatMessage
from llama_index.core.tools import (
    BaseTool,
    FunctionTool,
    QueryEngineTool,
    ToolMetadata,
)
from llama_index.core.agent import ReActAgent

import nest_asyncio

import LLMtasks
from LLMInit import initialize_LLM
from RAGMathFunctions import *

# Ref: https://docs.llamaindex.ai


def main():
    llm = initialize_LLM()  # initialize Llama-3
    print("----------------\n")

    statement = "The fundamental idea in low rank adaptation is: "
    response = LLMtasks.LLM_generation_complete(llm, statement)
    print(response)  # the response is reasonable

    print("----------------\n")

    # LLMs use roles of system, user and assistant
    messages = [
        ChatMessage(
            role="system",
            content="You are the new president of Robotics club at University of Bridgeport",
        ),
        ChatMessage(
            role="user",
            content="Introduce your club to other engineering students.",
        ),
    ]
    response = LLMtasks.LLM_generation_chat(llm, messages)
    print(response)
    print("----------------\n")

    prompt = "What are the specializations offered in the MS in AI at University of Bridgeport?"
    response = LLMtasks.LLM_generation_complete(llm, prompt)
    print(response)  # the response is not proper as Llama does not have domain knowledge for UB

    # This can be improved by the use of RAG as you will discover later

    # -----------------Simple Text based RAG with Llama-3----------------------
    input_files = ["data/MSAI.txt"]  # document contains info about MS in AI at UB
    topk = 2  # experiment by changing this number
    prompt = "What are the specializations offered in the MS in AI at University of Bridgeport?"
    # prompt = "How many credits are required for MS in AI at UB?"
    response = LLMtasks.LLM_RAG_simple(llm, prompt, input_files, topk)
    print("\n-----RAG Response based on MSAI.txt document--------\n", response)

    # ---------------Having LLMs do Math based on custom RAG Math functions----
    nest_asyncio.apply()

    multiply_tool = FunctionTool.from_defaults(fn=multiply)
    add_tool = FunctionTool.from_defaults(fn=add)
    subtract_tool = FunctionTool.from_defaults(fn=subtract)
    divide_tool = FunctionTool.from_defaults(fn=divide)
    circle_area_tool = FunctionTool.from_defaults(fn=compute_circle_area)

    # ReAct agent with tools - doing math
    agent = ReActAgent(
        tools=[multiply_tool, add_tool, subtract_tool, divide_tool, circle_area_tool],
        llm=llm,
        verbose=True,
    )

    response = agent.chat("What is 100*6-5+10 ?")  # result should be 605
    print(str(response))

    response = agent.chat("What is the area of a circle with radius 10")  # 314.15
    print(str(response))

    # ------------- ReAct Agent With RAG QueryEngine Tools------------------
    # ----using pdf documents as domain knowledge for RAG-------------------
    lyft_docs = SimpleDirectoryReader(
        input_files=["data/lyft_2021.pdf"]
    ).load_data()
    lyft_index = VectorStoreIndex.from_documents(lyft_docs)
    lyft_index.storage_context.persist(persist_dir="storage_lyft")

    uber_docs = SimpleDirectoryReader(
        input_files=["data/uber_2021.pdf"]
    ).load_data()
    uber_index = VectorStoreIndex.from_documents(lyft_docs)
    uber_index.storage_context.persist(persist_dir="storage_uber")

    ub_docs = SimpleDirectoryReader(
        input_files=["data/catalog-2022-2023.pdf"]
    ).load_data()
    ub_index = VectorStoreIndex.from_documents(ub_docs)
    ub_index.storage_context.persist(persist_dir="ub_lyft")
    

    # create indices
    #lyft_index = VectorStoreIndex.from_documents(lyft_docs)
    #uber_index = VectorStoreIndex.from_documents(uber_docs)
    #ub_index = VectorStoreIndex.from_documents(ub_docs)

    # create query engines
    lyft_engine = lyft_index.as_query_engine(similarity_top_k=3)
    uber_engine = uber_index.as_query_engine(similarity_top_k=3)
    ub_engine = ub_index.as_query_engine(similarity_top_k=3)

    # create query engine tools
    query_engine_tools = [
        QueryEngineTool(
            query_engine=lyft_engine,
            metadata=ToolMetadata(
                name="lyft_10k",
                description=(
                    "Provides information about Lyft financials for year 2021. "
                    "Use a detailed plain text question as input to the tool."
                ),
            ),
        ),
        QueryEngineTool(
            query_engine=uber_engine,
            metadata=ToolMetadata(
                name="uber_10k",
                description=(
                    "Provides information about Uber financials for year 2021. "
                    "Use a detailed plain text question as input to the tool."
                ),
            ),
        ),
        QueryEngineTool(
            query_engine=ub_engine,
            metadata=ToolMetadata(
                name="ub_catalog",
                description=(
                    "University of Bridgeport catalog 2022-2023. "
                    "Use a plain text question as input to the tool."
                ),
            ),
        ),
    ]

    # Create ReAct Agent using RAG QueryEngine Tools
    agent = ReActAgent(
        tools=query_engine_tools,
        llm=llm,
        verbose=True,
    )

    response = agent.chat("What was Lyft's revenue in 2021?")
    print(str(response))

    response = agent.chat("What was Uber's revenue in 2021?")
    print(str(response))

    response = agent.chat(
        "Can you give me brief description about Computer Vision course at University of Bridgeport?"
    )
    print(str(response))


if __name__ == "__main__":
    sys.exit(int(main() or 0))

 