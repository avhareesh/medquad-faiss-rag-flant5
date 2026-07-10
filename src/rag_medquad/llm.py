from typing import Optional

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class LocalFlanT5Generator:
    """Local text generator based on FLAN-T5."""

    def __init__(self, model_name: str = "google/flan-t5-base", device: Optional[str] = None):
        self.model_name = model_name

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)

        print(f"Loading LLM: {self.model_name}")
        print(f"Device: {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self.model = self.model.to(self.device)
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int = 180) -> str:
        """Generate an answer from the prompt."""

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        )

        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=4,
                early_stopping=True,
            )

        answer = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return answer.strip()
