import torch
import sys
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification

LABEL_MAP_REVERSE = {0: "E", 1: "S", 2: "C", 3: "I"}
LABEL_NAMES = {
    "E": "Exact",
    "S": "Substitute",
    "C": "Complement",
    "I": "Irrelevant"
}

def get_model_dir():
    local_path = Path('models/esci_classifier')
    if local_path.exists():
        return str(local_path)
    colab_path = Path('/content/models/esci_classifier')
    return str(colab_path)

_tokenizer = None
_model = None

def _init():
    global _tokenizer, _model
    if _tokenizer is not None:
        return

    print("🤖 Loading classifier model and tokenizer...")
    model_dir = get_model_dir()

    try:
        _tokenizer = AutoTokenizer.from_pretrained(model_dir)
        _model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        _model.eval()
        print(f"✓ Model loaded from {model_dir}\n")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("\nMake sure you've completed:")
        print("  - Step 8: python src/classification/train_classifier.py")
        sys.exit(1)

def predict(query, product_title):
    """Predict single query-product pair"""
    _init()
    text = f"{query} [SEP] {product_title}"
    inputs = _tokenizer(
        text,
        return_tensors='pt',
        truncation=True,
        max_length=128
    )
    with torch.no_grad():
        outputs = _model(**inputs)

    predicted = torch.argmax(outputs.logits, dim=1).item()
    label = LABEL_MAP_REVERSE[predicted]
    return label, LABEL_NAMES[label]

def predict_batch(query, product_titles):
    """Predict batch of products for same query"""
    _init()
    texts = [f"{query} [SEP] {t}" for t in product_titles]
    inputs = _tokenizer(
        texts,
        return_tensors='pt',
        truncation=True,
        padding=True,
        max_length=128
    )
    with torch.no_grad():
        outputs = _model(**inputs)

    preds = torch.argmax(outputs.logits, dim=1).tolist()
    return [LABEL_MAP_REVERSE[p] for p in preds]

if __name__ == "__main__":
    print("=" * 60)
    print("STEP 9 — Test Classifier")
    print("=" * 60 + "\n")

    test_pairs = [
        ("gaming mouse", "Logitech G502 Hero Gaming Mouse"),
        ("gaming mouse", "Mouse Pad XL Extended"),
        ("gaming mouse", "Razer DeathAdder V2"),
        ("gaming mouse", "Bluetooth Speaker JBL"),
        ("coffee maker", "Keurig K-Cup Coffee Maker"),
        ("coffee maker", "Coffee Beans Premium Arabica"),
        ("coffee maker", "Tea Kettle Stainless Steel"),
        ("laptop bag", "MOSSLIAN Laptop Backpack 15.6 inch"),
    ]

    print(f"{'Query':<20} {'Product':<45} {'Label':<10} {'Name':<12}")
    print("-" * 90)

    for query, product in test_pairs:
        label, name = predict(query, product)
        q_short = query[:19]
        p_short = product[:42] + '...' if len(product) > 42 else product
        print(f"{q_short:<20} {p_short:<45} {label:<10} {name:<12}")

    print("\n" + "=" * 60)
    print("✓ Classifier test completed!")
    print("=" * 60)
