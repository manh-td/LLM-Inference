import requests
import json
from transformers import AutoTokenizer

from src.config import (
    API_KEY,
    API_BASE,
    SEED,
    MODEL_NAME,
    TEMPERATURE
)

class LLM:
    def __init__(self, api_base: str, api_key: str, model: str):
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.tokenizer = AutoTokenizer.from_pretrained(model)

        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    def _post(self, path: str, payload: dict):
        r = requests.post(
            f"{self.api_base}{path}",
            headers=self.headers,
            json=payload,
        )
        r.raise_for_status()
        return r.json()

    def _get(self, path: str):
        r = requests.get(
            f"{self.api_base}{path}",
            headers=self.headers,
        )
        r.raise_for_status()
        return r.json()

    def get_model(self):
        response = self._get("/v1/models")
        response = response['data'][0]
        return response

    def get_max_model_len(self):
        response = self._get("/v1/models")
        response = response['data'][0]
        return response['max_model_len']

    def tokenize(self, text: str):
        payload = {"model": self.model, "prompt": text}
        return self._post("/tokenize", payload)

    def apply_chat_template(self, messages: list):
        if not isinstance(messages, list):
            return None
        return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)

    def detokenize(self, tokens):
        result = []
        for token in tokens:
            payload = {"model": self.model, "tokens": [token]}
            value = self._post("/detokenize", payload)
            result.append(value['prompt'])
        return result

    def chat(self, messages):
        render = llm.apply_chat_template(messages)["input_ids"]
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.get_max_model_len() - len(render),
            "temperature": TEMPERATURE,
            "seed": SEED
        }

        data = self._post("/v1/chat/completions", payload)

        content = data["choices"][0]["message"]["content"]

        return {
            "raw": data,
            "content": content,
            "content_no_think": content.split("</think>")[-1].strip(),
        }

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

llm = LLM(
    api_base=API_BASE,
    api_key=API_KEY,
    model=MODEL_NAME,
)

def main():
    user_input:str = "Write a hello world program in Python"
    print("Models:", llm.get_model())
    print("Max Model Length:", llm.get_max_model_len())

    tokens = llm.tokenize(user_input)

    print("Tokens:", tokens)
    print("Detokenized:", llm.detokenize(tokens["tokens"]))

    render = llm.apply_chat_template([{"role": "user", "content": user_input}])["input_ids"]
    print("Input length: ", len(render))
    result = llm.chat([{"role": "user", "content": user_input}])

    print("Content:", json.dumps(result["raw"], indent=4))
    print("Content:", result["content"])
    print("Without thinking:", result["content_no_think"])
    print("Completion:", json.dumps(llm.completion(user_input), indent=4))
    print("Completion Text:", llm.completion(user_input)['choices'][0]['text'])

if __name__ == "__main__":
    main()