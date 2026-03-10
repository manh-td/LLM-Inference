# LLM Inference with vLLM

This repository demonstrates how to:
1. Host a HuggingFace LLM using vLLM in a Docker container
2. Run inference against it
3. Manage input and output token lengths

## Hosting a HuggingFace LLM with vLLM

See `docker-compose.yml` for the Docker setup.

## Running Inference

See `src/model.py` for implementation details.

To test: `python3 -B -m src.model`

## Managing Token Length

### Get the model's maximum length

```python
# src/model.py:46-49
def get_max_model_len(self):
    response = self._get("/v1/models")
    response = response['data'][0]  # Assumes single model
    return response['max_model_len']
```

### Calculate input token length

Calculate input tokens carefully, as padding varies by use case.

**For chat completion:**

Use `apply_chat_template()` since vLLM lacks this built-in function. Set `add_generation_prompt=True` to match vLLM's padding.

```python
from transformers import AutoTokenizer

class LLM:
    def __init__(self, ..., model: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model)

    def apply_chat_template(self, messages: list):
        if not isinstance(messages, list):
            return None
        return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)

    def chat(self, messages):
        render = llm.apply_chat_template(messages)["input_ids"]
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.get_max_model_len() - len(render),
            "temperature": TEMPERATURE,
            "seed": SEED
        }
        return self._post("/v1/chat/completions", payload)
```

**For text completion:**

Use vLLM's built-in tokenizer endpoint for consistent padding:

```python
class LLM:
    def tokenize(self, text: str):
        payload = {"model": self.model, "prompt": text}
        return self._post("/tokenize", payload)

    def completion(self, prompt: str):
        tokens = llm.tokenize(prompt)
        payload = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": self.get_max_model_len() - tokens['count'],
            "temperature": TEMPERATURE,
            "seed": SEED
        }
        return self._post("/v1/completions", payload)
```

## Notes

- This setup works with non-token-gated models
- Contributions welcome
