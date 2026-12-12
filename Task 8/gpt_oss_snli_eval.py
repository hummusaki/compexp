"""Evaluate the finetuned GPT-OSS-20B classifier on SNLI"""

from pathlib import Path

from gpt_oss_snli_train import checkpoint_dir, evaluate_classifier, load_classifier


def main():
    checkpoint = checkpoint_dir()
    if not (Path(checkpoint) / "adapter_config.json").is_file():
        command = "python gpt_oss_snli_train.py"
        raise SystemExit(f"Could not find {checkpoint}. Run {command} first from the same directory.")

    from peft import PeftModel
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = PeftModel.from_pretrained(load_classifier(tokenizer), checkpoint)
    evaluate_classifier(model, tokenizer)


if __name__ == "__main__":
    main()
