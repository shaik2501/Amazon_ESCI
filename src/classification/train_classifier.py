import pandas as pd
import torch
import os
import sys
from pathlib import Path
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

# Official Amazon ESCI label mapping
# From: https://github.com/amazon-science/esci-data
LABEL_MAP = {"E": 0, "S": 1, "C": 2, "I": 3}
LABEL_RELEVANCE = {"E": 4, "S": 2, "C": 3, "I": 1}  # For nDCG evaluation
MODEL_DIR = 'models/esci_classifier'

def get_model_dir():
    local_path = Path(MODEL_DIR)
    if str(local_path).startswith('models'):
        return str(local_path)
    colab_path = Path('/content/models/esci_classifier')
    return str(colab_path)

def get_data_path(filename, folder='processed'):
    local_path = Path('data') / folder / filename
    if local_path.exists():
        return str(local_path)
    colab_path = Path('/content/data') / folder / filename
    return str(colab_path)

class ESCIDataset(Dataset):
    def __init__(self, df, tokenizer, max_len=128):
        self.texts = (df['query'] + ' [SEP] ' + df['product_title']).tolist()
        self.labels = df['esci_label'].map(LABEL_MAP).tolist()
        self.encodings = tokenizer(
            self.texts,
            truncation=True,
            padding=True,
            max_length=max_len
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        'accuracy': accuracy_score(labels, preds),
        'f1_macro': f1_score(labels, preds, average='macro', zero_division=0),
        'f1_micro': f1_score(labels, preds, average='micro', zero_division=0)
    }

def train():
    print("=" * 60)
    print("STEP 8 — Train ESCI Classifier")
    print("=" * 60)

    model_dir = get_model_dir()
    config_path = os.path.join(model_dir, 'config.json')

    if os.path.exists(config_path):
        print(f"\n✓ Classifier already trained at {model_dir}")
        print("  Skipping training. Delete folder to retrain.")
        return

    try:
        merged_path = get_data_path('merged_dataset.parquet', 'processed')
        print(f"\n📂 Loading merged dataset from {merged_path}...")
        merged = pd.read_parquet(merged_path)

        print("📋 Filtering for large_version dataset...")
        df = merged[merged['large_version'] == 1]
        print(f"   Total: {len(df)} rows")

        print("🧹 Removing rows with missing data...")
        df = df.dropna(subset=['query', 'product_title', 'esci_label'])
        print(f"   Clean: {len(df)} rows")

        print("\n📊 Label distribution (before sampling):")
        print(df['esci_label'].value_counts().sort_index())

        print("\n🎲 Sampling data for training...")
        train_df = df[df['split'] == 'train'].sample(50000, random_state=42)
        val_df = df[df['split'] == 'test'].sample(10000, random_state=42)
        print(f"   Train: {len(train_df)} rows")
        print(f"   Val:   {len(val_df)} rows")

        print("\n📊 Train label distribution:")
        print(train_df['esci_label'].value_counts().sort_index())

        print("\n🤖 Loading tokenizer and model (bert-base-uncased)...")
        tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
        print("📚 Creating datasets...")
        train_ds = ESCIDataset(train_df, tokenizer)
        val_ds = ESCIDataset(val_df, tokenizer)

        print("🏗️  Loading BERT model for 4-class classification...")
        model = AutoModelForSequenceClassification.from_pretrained(
            'bert-base-uncased', num_labels=4
        )

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"   Device: {device}")

        print("\n⚙️  Setting up training arguments...")
        args = TrainingArguments(
            output_dir=model_dir,
            num_train_epochs=3,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=32,
            eval_strategy='epoch',
            save_strategy='epoch',
            load_best_model_at_end=True,
            metric_for_best_model='f1_macro',
            logging_steps=100,
            save_total_limit=1,
            logging_dir=os.path.join(model_dir, 'logs'),
        )

        print("🏃 Starting training...")
        print("   Epochs: 3")
        print("   Train batch size: 16")
        print("   Eval batch size: 32")
        print("   Metric: f1_macro\n")

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            compute_metrics=compute_metrics
        )

        trainer.train()

        print("\n💾 Saving model and tokenizer...")
        trainer.save_model(model_dir)
        tokenizer.save_pretrained(model_dir)

        print("\n" + "=" * 60)
        print(f"✓ Classifier trained and saved to {model_dir}")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    train()
