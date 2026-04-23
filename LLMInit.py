import torch
from transformers import AutoTokenizer, BitsAndBytesConfig
from llama_index.llms.huggingface import HuggingFaceLLM


def initialize_LLM():
    model_id = "meta-llama/Llama-3.1-8B-Instruct"

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    stopping_ids = [tokenizer.eos_token_id]

    quantization_config = BitsAndBytesConfig(load_in_4bit=True)

    llm = HuggingFaceLLM(
        model_name=model_id,
        model_kwargs={
            "low_cpu_mem_usage": True,
            "quantization_config": quantization_config,
        },
        generate_kwargs={
            "do_sample": True,
            "temperature": 0.6,
            "top_p": 0.9,
        },
        tokenizer_name=model_id,
        stopping_ids=stopping_ids,
    )

    return llm
#comment to know the project name and time