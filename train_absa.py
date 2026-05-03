import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import Trainer, TrainingArguments
from torch.utils.data import Dataset

# Load ABSA dataset
df = pd.read_csv("data/absa_dataset.csv")

# Combine text + aspect
df['input_text'] = df['text'] + " [SEP] " + df['aspect']

train_texts, val_texts, train_labels, val_labels = train_test_split(
    df['input_text'], df['label'], test_size=0.2
)

# Tokenizer
model_name = "roberta-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)

class ABSADataset(Dataset):
    def __init__(self, texts, labels):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=128
        )
        self.labels = list(labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

train_dataset = ABSADataset(train_texts, train_labels)
val_dataset = ABSADataset(val_texts, val_labels)

# Model
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=3
)

# Training
training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    num_train_epochs=3,
    evaluation_strategy="epoch",
    save_strategy="epoch"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset
)

trainer.train()

# Save model
model.save_pretrained("model/")
tokenizer.save_pretrained("model/")

print("✅ Model trained and saved")