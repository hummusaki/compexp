#!/usr/bin/env python3
"""Evaluate ChatGLM-6B on the SNLI development set"""

import argparse
import csv
import re
from pathlib import Path


TASK_DIR = Path(__file__).resolve().parent
SNLI_DEV_PATH = TASK_DIR / "snli_1.0_dev.txt"
OUTPUT_PATH = TASK_DIR / "chatglm_predictions.csv"

LABELS = {"entailment", "contradiction", "neutral"}
ANSWER_LABEL = re.compile(r"^(entailment|contradiction|neutral)(?=$|[.!?:;,\r\n])", re.IGNORECASE)
INSTRUCTIONS = """Classify the relationship of the hypothesis to the premise.
Entailment: the hypothesis must be true if the premise is true.
Contradiction: the hypothesis must be false if the premise is true.
Neutral: the premise leaves the hypothesis uncertain.
Reply with exactly one label: entailment, contradiction, or neutral."""


def parse_prediction(answer):
    match = ANSWER_LABEL.match(answer.strip())
    return match[1].lower() if match else "INVALID"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    with SNLI_DEV_PATH.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source, delimiter="\t", quoting=csv.QUOTE_NONE))
    rows = rows[:args.limit]
    if not rows or not {"gold_label", "sentence1", "sentence2"} <= rows[0].keys():
        parser.error("Expected the Stanford SNLI dev TSV with gold_label, sentence1 and sentence2")

    import chatglm_cpp

    invalid_count = correct_count = labeled_count = 0

    try:
        output = OUTPUT_PATH.open("x", encoding="utf-8", newline="")
    except FileExistsError:
        parser.error(f"An output file already exists at this directory, move or rename it and try again")

    with output:
        writer = csv.writer(output)
        writer.writerow(["row", "gt", "pred", "correct", "raw_answer"])
        model_path = Path.home() / "chatglm" / "chatglm-6b.bin" # written for my computer, maybe different for you
        model = chatglm_cpp.Pipeline(str(model_path))

        for number, row in enumerate(rows, start=1):
            gold = row["gold_label"]
            prediction = raw_answer = ""
            if gold in LABELS:
                labeled_count += 1
                prompt = (
                    f"{INSTRUCTIONS}\n\nPremise: {row['sentence1']}\n"
                    f"Hypothesis: {row['sentence2']}\nLabel:"
                )
                message = chatglm_cpp.ChatMessage(role="user", content=prompt)
                answer = model.chat([message], do_sample=False, max_new_tokens=16)
                raw_answer = answer.content.strip()
                prediction = parse_prediction(raw_answer)
                if prediction == "INVALID":
                    invalid_count += 1
            else:
                gold = "UNK"

            correct = prediction == gold
            correct_count += correct
            writer.writerow([number, gold, prediction, correct, raw_answer])
            if number % 100 == 0:
                output.flush()
                print(f"Processed {number}/{len(rows)} rows", flush=True)

    print(f"Accuracy (Bowman scoring): {correct_count}/{len(rows)} = {correct_count / len(rows):.2%}") # accuracy for all rows
    if labeled_count:
        print(f"Accuracy (labeled rows): {correct_count}/{labeled_count} = {correct_count / labeled_count:.2%}") # accuracy fow rows that don't have unknown labels
    else:
        print("Accuracy (labeled rows): N/A (no labeled rows)")
    print(f"Invalid answers: {invalid_count}")
    print(f"Saved predictions to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
