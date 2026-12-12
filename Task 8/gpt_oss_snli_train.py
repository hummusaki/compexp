"""Finetune GPT-OSS-20B as a three-label SNLI classifier"""

import os
from pathlib import Path

from gpt_oss_snli import LABELS, MODEL_ID, evaluate, load_model, pairs, snli


def checkpoint_dir():
    return os.environ.get("SNLI_ADAPTER_DIR", "snli-lora")


def load_classifier(tokenizer):
    from transformers import AutoModelForSequenceClassification

    return load_model(
        AutoModelForSequenceClassification,
        device="cpu",
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), #{0: "entailment", 1: "neutral", 2: "contradiction"}
        label2id={label: i for i, label in enumerate(LABELS)}, #reverse mapping, {"entailment": 0, etc}
        pad_token_id=tokenizer.pad_token_id,
        problem_type="single_label_classification",
    ).to("cuda:0")


def tokenize(tokenizer, batch, **kwargs):
    return tokenizer(pairs(batch), truncation=True, max_length=256, **kwargs) #truncated at 256 for memory safety but probably shouldn't be an issue


def evaluate_classifier(model, tokenizer):
    model.eval()

    def predict(batch):
        inputs = tokenize(tokenizer, batch, padding=True, return_tensors="pt").to(model.device)
        return model(**inputs).logits.argmax(dim=-1).tolist()

    result_path = os.environ.get("SNLI_RESULT_PATH")
    evaluate(predict, result_path=Path(result_path) if result_path else None)


def main():
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed

    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    adapters = LoraConfig(
        task_type="SEQ_CLS",
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"], #attention query and value projections, lora freezes original weights but adds trainable updates to these
        modules_to_save=["score"], #new classification head
    )
    model = get_peft_model(load_classifier(tokenizer), adapters)
    train = snli("train", 10_000) #10k labeled training rows
    trainer = Trainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train.map(lambda batch: tokenize(tokenizer, batch), batched=True), #add tokenized inputs to each row
        args=TrainingArguments(
            output_dir=checkpoint_dir(),
            num_train_epochs=1,
            max_steps=-1,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=8,
            learning_rate=1e-4,
            bf16=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            logging_steps=25,
            save_strategy="no",
            report_to="none",
        ),
    )
    trainer.train()
    trainer.save_model() #writes adapter
    print(f"Saved classifier adapter to {checkpoint_dir()}")
    if os.environ.get("SNLI_RESULT_PATH"):
        print("Evaluating the fine-tuned classifier on the SNLI test split")
        evaluate_classifier(model, tokenizer)


if __name__ == "__main__":
    main()
