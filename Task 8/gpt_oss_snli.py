"""Benchmark the base GPT-OSS-20B model on SNLI"""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

MODEL_ID = "openai/gpt-oss-20b"
LABELS = ("entailment", "neutral", "contradiction")

# loads the data
def snli(split, count=None):
    from datasets import load_dataset

    rows = load_dataset("stanfordnlp/snli", split=split).filter(lambda row: row["label"] >= 0) #filter out rows with no gold label
    return rows.shuffle(seed=42).select(range(count)) if count is not None else rows

# formats the input
def pairs(batch):
    return [ # returns 1 string per row
        f"Premise: {premise}\nHypothesis: {hypothesis}"
        for premise, hypothesis in zip(batch["premise"], batch["hypothesis"]) #each premise stays with its hypothesis
    ]

# loads the model with AutoModelForCausalLM
# keeping the token prediction head
def load_model(model_class, *, device=0, **kwargs):
    import torch
    from transformers import Mxfp4Config

    return model_class.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        quantization_config=Mxfp4Config(dequantize=True), #expand waits to BF16
        attn_implementation="eager",
        device_map={"": device},
        use_cache=False,
        **kwargs, #accept more arguments from other calls
    )


def evaluate(predict, *, result_path=None):
    import torch

    split = "test" #test since it's a final comparison, I don't choose training settings based off these results
    rows = snli(split)
    correct = 0
    with torch.inference_mode():
        for batch in rows.iter(batch_size=8):
            correct += sum(pred == label for pred, label in zip(predict(batch), batch["label"]))
    result = f"split={split} correct={correct}/{len(rows)} accuracy={correct / len(rows):.2%}"
    if result_path is not None:
        result_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=result_path.parent) as temporary_directory:
            temporary_path = Path(temporary_directory) / result_path.name
            temporary_path.write_text(result + "\n", encoding="utf-8")
            temporary_path.replace(result_path)
    print(result)


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    # Stage expanded weights in host RAM so checkpoint conversion has GPU headroom.
    model = load_model(AutoModelForCausalLM, device="cpu").to("cuda:0").eval()
    choices = [tokenizer.encode(letter, add_special_tokens=False) for letter in "ABC"] #encode A B C as token IDs
    assert all(len(ids) == 1 for ids in choices) #make sure they fit in a token
    choice_ids = [ids[0] for ids in choices]
    question = (
        "\nChoose A (entailment), B (neutral), or C (contradiction)."
        " Reply with the letter only."
    )

    def predict(batch):
        prompts = [ #formatting
            tokenizer.apply_chat_template(
                [{"role": "user", "content": pair + question}],
                tokenize=False,
                add_generation_prompt=True, #starts assistant turn
            ) + "<|channel|>final<|message|>" #answer letter goes here
            for pair in pairs(batch)
        ]
        inputs = tokenizer(
            prompts, padding=True, add_special_tokens=False, return_tensors="pt"
        ).to(model.device)
        logits = model(**inputs, logits_to_keep=1).logits[:, -1, choice_ids] #every example, last position, 3-letter tokens
        return logits.argmax(dim=-1).tolist() #get highest scored response in a list

    result_path = os.environ.get("SNLI_RESULT_PATH")
    evaluate(predict, result_path=Path(result_path) if result_path else None)


if __name__ == "__main__":
    main()
