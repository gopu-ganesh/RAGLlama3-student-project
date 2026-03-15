import torch
from transformers import AutoTokenizer
from llama_index.llms.huggingface import HuggingFaceLLM


def initialize_LLM():
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    stopping_ids = [tokenizer.eos_token_id]

    llm = HuggingFaceLLM(
        model_name=model_id,
        model_kwargs={
            "low_cpu_mem_usage": True,
            "torch_dtype": torch.float32,
        },
        generate_kwargs={
            "do_sample": True,
            "temperature": 0.6,
            "top_p": 0.9,
            # IMPORTANT: don't set max_new_tokens here
        },
        tokenizer_name=model_id,
        stopping_ids=stopping_ids,
    )

    return llm
#comment to know the project name