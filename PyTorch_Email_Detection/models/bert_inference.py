import torch
from transformers import BertTokenizer
from models.bert_model import BERTPhishingClassifier

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load tokenizer
tokenizer = BertTokenizer.from_pretrained("checkpoints/tokenizer")

# Load model
model = BERTPhishingClassifier()
model.load_state_dict(torch.load("checkpoints/bert_phishing.pt", map_location=device))
model.eval()
model.to(device)

def predict(text: str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    with torch.no_grad():
        output = model(input_ids, attention_mask)
    
    probability = output.item()
    return probability
