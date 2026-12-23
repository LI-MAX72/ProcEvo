import os
import openai
import yaml
from chromadb import EmbeddingFunction, Embeddings
from model.model_utils import model_log_and_print
from tenacity import retry, stop_after_attempt, wait_exponential
from typing import List
import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer,AutoModelForSequenceClassification
import json
import time

try:
    with open("./config/global.yaml", "r", encoding="utf-8") as f:
        GLOBAL_CONFIG = yaml.safe_load(f)
except FileNotFoundError:
    raise FileNotFoundError("Global config file './config/global.yaml' not found!")

OPENAI_API_KEY = (
    os.environ.get("OPENAI_API_KEY")
    or GLOBAL_CONFIG.get("api_keys", {}).get("openai_api_key")
    or "not-configured"
)
BASE_URL = (
    os.environ.get("OPENAI_BASE_URL")
    or GLOBAL_CONFIG.get("api_keys", {}).get("openai_base_url")
    or None
)
MAX_RETRY_TIMES = GLOBAL_CONFIG.get("max_retry_times", 10)
MODEL_WEIGHT_PATH = GLOBAL_CONFIG.get("model_weight_path")
EMBEDDING_MODEL = (
    os.environ.get("OPENAI_EMBEDDING_MODEL")
    or GLOBAL_CONFIG.get("embedding_model")
    or "text-embedding-3-small"
)
EMBEDDING_DIM = int(
    os.environ.get("OPENAI_EMBEDDING_DIM")
    or GLOBAL_CONFIG.get("embedding_dim")
    or 1536
)

if BASE_URL:
    client = openai.OpenAI(api_key=OPENAI_API_KEY, base_url=BASE_URL)
else:
    client = openai.OpenAI(api_key=OPENAI_API_KEY)


class OpenAIEmbedding(EmbeddingFunction):
    @staticmethod
    @retry(wait=wait_exponential(min=5, max=10), stop=stop_after_attempt(MAX_RETRY_TIMES))
    def get_embedding(text) -> Embeddings:
        embedding_model = EMBEDDING_MODEL
        model_log_and_print(f"[Embedding] embedding from {embedding_model}")

        if isinstance(text, str):
            text = [text.replace("\n", " ")]
        else:
            text = [t.replace("\n", " ") for t in text]

        text = [t[:8191] if len(t) > 8191 else t for t in text]
        text = ["none"] if all(len(t) == 0 for t in text) else text

        model_log_and_print(f"[Embedding] {text}")

        response = client.embeddings.create(input=text, model=embedding_model)
        embeddings = [data.embedding for data in response.data]

        prompt_tokens = response.usage.prompt_tokens
        total_tokens = response.usage.total_tokens
        model_log_and_print(f"[Embedding] Token Usage\nPrompt Tokens: {prompt_tokens}\nTotal Tokens: {total_tokens}")

        return embeddings
    
    @property
    def dim(self):
        return EMBEDDING_DIM


class APIEmbeddingStateRepresentation:
    """API embedding state encoder for checkpoint-free training runs."""

    def __call__(self, messages: List):
        text = "\n".join(
            f"{message.get('role', 'unknown')}: {message.get('content', '')}"
            for message in messages
        )
        vector = OpenAIEmbedding.get_embedding(text)[0]
        if len(vector) != self.dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.dim}, got {len(vector)}"
            )
        state = torch.tensor(vector, dtype=torch.float32).unsqueeze(0)
        return state, 0.0

    def encode_text_batch(self, text_list: List[str]):
        if not text_list:
            return None
        vectors = OpenAIEmbedding.get_embedding(text_list)
        if any(len(vector) != self.dim for vector in vectors):
            raise ValueError(f"Embedding dimension mismatch; expected {self.dim}")
        return torch.tensor(vectors, dtype=torch.float32)

    @property
    def dim(self):
        return EMBEDDING_DIM

from torch import nn


class RewardModelTokenRepresentation():
    def __init__(self):
        self.model_name = MODEL_WEIGHT_PATH
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_WEIGHT_PATH,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_WEIGHT_PATH)
        print("device: {}".format(self.model.device))
        
    
    def truncate(self, messages):
        length = sum(len(message["content"]) for message in messages)
        
        while length > 12000:
            for message in messages:
                message["content"] = message["content"][-int(len(message["content"]) * 0.75):]  
            length = sum(len(message["content"]) for message in messages)  
        
        return messages
    
    def __call__(self, messages:List):
        with torch.no_grad():
            messages = self.truncate(messages)
            model_log_and_print("tokenizing")
            total_chars = sum(len(str(message.get("content", ""))) for message in messages)
            model_log_and_print(
                f"tokenizing messages: count={len(messages)}, chars={total_chars}"
            )
            tokenize_start = time.monotonic()
            tokenized_message = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
                return_tensors="pt",
                return_dict=True,
                max_length=4096,
            )
            model_log_and_print(
                f"tokenized done in {time.monotonic() - tokenize_start:.3f}s"
            )
            input_ids = tokenized_message['input_ids'].to('cuda')
            attention_mask = tokenized_message['attention_mask'].to('cuda')
            generate_start = time.monotonic()
            response_token_ids = self.model.generate(input_ids=input_ids,
                                                attention_mask=attention_mask,  
                                                max_new_tokens=1, 
                                                return_dict_in_generate=True, 
                                                output_scores=True,
                                                output_logits=True,
                                                output_hidden_states=True)
            model_log_and_print(
                f"embedding generate done in {time.monotonic() - generate_start:.3f}s"
            )
            reward = response_token_ids['scores'][0][0][0].item()
            hidden_states = response_token_ids.hidden_states  
            state = hidden_states[0][-1]
            last_state = state[:,-1,:]
            print(reward)
            last_state = torch.nn.functional.normalize(last_state, p=2, dim=1)
            return last_state, reward
    def encode_text_batch(self, text_list: List[str]):
        """
        Encode a batch of plain-text agent prompts as vectors.
        Extract features without applying a chat template or generating tokens.
        """
        if not text_list:
            return None
            
        # Tokenize and pad the batch.
        inputs = self.tokenizer(
            text_list, 
            padding=True, 
            truncation=True, 
            max_length=512,
            return_tensors="pt"
        ).to(self.model.device)

        with torch.no_grad():
            # Run a forward pass without generation.
            outputs = self.model(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                output_hidden_states=True
            )
            
            # Use the final layer of the hidden-state tuple.
            # Shape: [batch_size, seq_len, hidden_dim]
            last_hidden_state = outputs.hidden_states[-1]
            
            # Pool the last non-padding token in each sequence.
            # Use the attention mask to locate the final token.
            # The padding and EOS tokens may share an ID.
            last_token_indices = inputs.attention_mask.sum(1) - 1
            
            # Gather one vector per sequence.
            batch_size = last_hidden_state.shape[0]
            embed_dim = last_hidden_state.shape[2]
            
            # [Batch, Dim]
            final_embeddings = last_hidden_state[torch.arange(batch_size), last_token_indices]
            
            # Normalize vectors for cosine similarity.
            final_embeddings = torch.nn.functional.normalize(final_embeddings, p=2, dim=1)
            
            return final_embeddings
    @property
    def dim(self):
        return self.model.config.hidden_size



