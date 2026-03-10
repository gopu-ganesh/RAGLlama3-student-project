# this is the main file for RAG with Llama 3. It uses the LLMtasks.py
import sys
import torch
import json
from RAGMathFunctions import *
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


# Ref: https://docs.llamaindex.ai

def main():
    llm = initialize_LLM()
    print("----------------\n")

    statement = "The fundamental idea in low rank adaptation is: "
    response = LLMtasks.LLM_generation_complete(llm, statement)
    print(response)
    print("----------------\n")

    # LLMs use roles of system, user and assistant
    messages = [
        ChatMessage(
            role="system",
            content="You are the new president of Robotics club at University of Bridgeport.",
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
    print(response)

    input_files = ["data/MSAI.txt"]
    topk = 2

    prompt = "What are the specializations offered in the MS in AI at University of Bridgeport?"

    response = LLMtasks.LLM_RAG_simple(llm, prompt, input_files, topk)

    print('\n-----RAG Response based on MSAI.txt document--------\n', response)

    nest_asyncio.apply()

    multiply_tool = FunctionTool.from_defaults(fn=multiply)
    add_tool = FunctionTool.from_defaults(fn=add)
    subtract_tool = FunctionTool.from_defaults(fn=subtract)
    divide_tool = FunctionTool.from_defaults(fn=divide)
    circle_area_tool = FunctionTool.from_defaults(fn=compute_circle_area)

    agent = ReActAgent(
        tools=[multiply_tool, add_tool, subtract_tool, divide_tool, circle_area_tool],
        llm=llm,
        verbose=True
    )

    response = agent.chat("What is 100*6-5+10 ?")  # result should be 605
    print(str(response))

    response = agent.chat("What is the area of a circle with radius 10")  # 314.15
    print(str(response))


if __name__ == "__main__":
    sys.exit(int(main() or 0))