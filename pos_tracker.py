import torch
from torch.utils.data import Dataset , DataLoader
from transformers import AutoTokenizer,AutoModelForTokenClassification 
from torch.optim import AdamW
import os

FILE_PATH = "mr_ufal-ud-train.conllu"

MODEL_NAME = "distilbert-base-multilingual-cased"

TAG_TO_ID = {
    "ADJ":0, "ADP":1, "ADV":2, "AUX":3,
    "CCONJ":4, "DET":5, "INTJ":6 ,"NOUN":7,
    "NUM":8, "PART":9, "PRON":10, "PROPN":11,
    "PUNCT":12, "SCONJ":13, "SYM":14, "VERB":15,
    "X":16
}

ID_TO_TAG = {id_num: tag for tag, id_num in TAG_TO_ID.items()}

def parse_conllu(filepath):
    sentences = []
    current_tokens = []
    current_tags = []

    if not os.path.exists(filepath):
        print(f"Error: File{filepath} not found!")
        return []

    with open(filepath,'r',encoding='utf-8') as f:
        for line in f:
            line = line.strip()

            if not line:
                if current_tokens:
                    sentences.append((current_tokens,current_tags))
                    current_tokens = []
                    current_tags = []
                continue
            
            if line.startswith("#"):
                continue
            
            parts = line.split('\t')

            if len(parts) > 3:
                token = parts[1]
                tag = parts[3]

                if tag in TAG_TO_ID:
                    current_tokens.append(token)
                    current_tags.append(tag)

    if current_tokens:
        sentences.append((current_tokens,current_tags))

    print(f"Loaded {len(sentences)} sentences from {filepath}")
    return sentences

raw_data = parse_conllu(FILE_PATH)

class UDDataset(Dataset):
    def __init__(self , data , tokenizer,tag_map):
        self.data = data 
        self.tokenizer = tokenizer
        self.tag_map = tag_map

    def __len__(self):
        return len(self.data)

    def __getitem__(self , idx):
        words , tags = self.data[idx]

        tokenized_inputs = self.tokenizer(
            words,
            is_split_into_words = True,
            padding='max_length',
            truncation=True,
            max_length = 128,
            return_tensors='pt'
        )

        word_ids_map = tokenized_inputs.word_ids(batch_index=0)

        final_labels = []
        last_seen_word = None

        for current_word_index in word_ids_map:

            if current_word_index is None:
                final_labels.append(-100)

            elif current_word_index != last_seen_word:
                tag_string = tags[current_word_index]
                tag_id = self.tag_map[tag_string]
                final_labels.append(tag_id)

            else:
                final_labels.append(-100)

            last_seen_word = current_word_index

        return(
            tokenized_inputs['input_ids'].squeeze(),
            tokenized_inputs['attention_mask'].squeeze(),
            torch.tensor(final_labels)
        )
def predict_sentence(text,model,tokenizer,device):
    inputs = tokenizer(text,return_tensors="pt")
    inputs = inputs.to(device)

    model.eval()

    with torch.no_grad():
        outputs = model(**inputs)

    predictions = torch.argmax(outputs.logits,dim = 2)

    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    pred_ids =predictions[0].tolist()

    print(f"\nInput Sentence: '{text}")
    print("-"*30)

    for token ,pid in zip(tokens ,pred_ids):
        if token not in ["[CLS]","[SEP]","[PAD]"]:
            tag_name = ID_TO_TAG[pid]
            print(f"{token}\t-> {tag_name}")






def train_engine():
    print(f"Reading file:{FILE_PATH}...")
    all_sentences = parse_conllu(FILE_PATH)

    if len(all_sentences) == 0:
        print("Error: No sentences found.Please check the file path")
        return

    print("Downloading the model (this might take a minute)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(TAG_TO_ID)
    )

    my_dataset = UDDataset(all_sentences , tokenizer, TAG_TO_ID)

    train_loader = DataLoader(my_dataset , batch_size = 4, shuffle=True)

    optimizer = AdamW(model.parameters(), lr=5e-5)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Success:Training on Mac GPU (MPS)")
    else:
        device = torch.device("cpu")
        print("Warning:training on CPU (slow)")

    model.to(device)

    print("\nStarting Training...")
    model.train()

    for epoch in range(3):
        total_loss = 3

        for step, batch in enumerate(train_loader):
            b_input_ids = batch[0].to(device)
            b_mask =batch[1].to(device)
            b_labels=batch[2].to(device)

            optimizer.zero_grad()

            outputs = model(
                input_ids=b_input_ids,
                attention_mask=b_mask,
                labels=b_labels
            )

            loss = outputs.loss

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

            if step% 50==0:
                print(f"Epoch {epoch+1} | step{step}| Loss:{loss.item():.4f}")
        

    print("Training Complete!")
    print("\nRunning a Live Test...")

    test_text= "राजा घरात आहे"
    predict_sentence(test_text,model,tokenizer,device)

if __name__ == "__main__":
    train_engine()



        

        




        