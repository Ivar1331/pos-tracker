import torch
from datasets import Dataset,DatasetDict
from transformers import(
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer
)
import numpy as np 
import os

FILE_PATH = "mr_ufal-ud-train.conllu"
MODEL_CHECKPOINT = "xlm-roberta-base"

TAG_NAMES = [
    "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", 
    "NUM", "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X"
]

TAG2ID = {tag: idx for idx , tag in enumerate(TAG_NAMES)}
ID2TAG = {idx: tag for idx,tag in enumerate(TAG_NAMES)}

def conllu_generator(filepath):
    tokens = []
    tags = []

    with open(filepath,"r",encoding = "utf-8") as f:
        for line in f:
            line = line.strip()

            if line.startwith("#"):
                continue

            if not line:
                if tokens:
                    yield{"tokens": tokens,"ner_tags":tags}
                    tokens = []
                    tags = []
                continue

                parts = line.split("\t")
                if len(parts) > 3:
                    tokens.append(parts[1])

                    tag_str = parts[3]
                    tags.append(TAG2ID.get(tag_str,TAG2ID["X"]))

tokenizer = AutoTokenzier.from_pretrained(MODEL_CHECKPOINT)

def tokenize_and_align_labels(examples):
    tokenized_inputs = tokenizer(
        examples["tokens"],
        truncatio=True,
        is_split_into_words = True
    )

    labels = []
    for i, label in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []

        for word_idx in word_ids:
            if word_idx is None or word_idx == previous_word_idx:
                label_ids.append(-100)
            else:
                label_ids.append(label[word_idx])
        labels.append(label_ids)

    tokenized_inputs["labels"] = labels
    return tokenized_inputs

    if __name__ == "__main__":

        print("Loading dataset...")
        raw_dataset = Dataset.from_generator(conllu_generator , gen_kwargs={"filepath:FILE_PATH"})
        
        dataset_split = raw_dataset.train_test_split(test_size = 0.1)

        tokenized_datasets = dataset-split.map(tokenize_and_align_labels,batched = True)
        
        data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

        model = AutoModelForTokenClassification.from_pretrained(
            MODEL_CHECKPOINT,
            num_labels = len(TAG_NAMES),
            id2label = ID2TAG,
            label2id = TAG2ID
        )

        args = TrainingArguments(
            out_dir = "pos_model_output",
            evaluation_strategy="epoch",
            learning_rate=2e-5,
            per_device_train_batch_size=4,
            per_device_eval_batch_size=4,
            num_train_epochs=3,
            weight_decay=0.01,
            save_strategy="no",
            use_mps_device = torch.backends.mps.is_available()
        )

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=tookenized_datasets["train"],
            eval_dataset=tokenized_datasets["test"],
            data_collator=data_collator,
            tokenizer=tokenizer,

        )

        print("Starting Training...")
        trainer.train()

        print("\n--- TEST PREDICTION ---")
        text = "राजा घरात आहे"
        inputs = tokenizer(text,return_tensors="pt").to(model.device)

        with torch.no_grad():
            logits = model(**inputs).logits

        predictions = torch.argmax(logits , dim =2 )
        predicted_token_class = [ID2TAG[t.item()] for t in predictions[0]]
        tokens = tokenizer.covert_ids_to_tokens(inputs["input_ids"][0])

        for token,tag in zip(tokens , predicted_token_class):
            if token not in tokenizer.all_special_tokens:
                print(f"{tokens}\t -> {tag}")

                



                