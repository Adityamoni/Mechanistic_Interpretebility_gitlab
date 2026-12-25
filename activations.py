import torch
from transformers import AutoModel, AutoTokenizer
from datasets import load_dataset

model_name = "EleutherAI/pythia-160m-deduped"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

model.eval()

dataset = load_dataset(
    "Salesforce/wikitext",
    "wikitext-103-raw-v1",
    split="validation",
    streaming=True
)

token_ids = []

for row in dataset:
    if not row["text"].strip():
        continue

    ids = tokenizer(
        row["text"],
        add_special_tokens=False
    )["input_ids"]

    token_ids.extend(ids)
    token_ids.append(tokenizer.eos_token_id)

    if len(token_ids) >= 2048:
        break

token_ids = token_ids[:2048]

tokens = torch.tensor(token_ids).reshape(-1, 128)

activations = []

with torch.no_grad():
    for batch in tokens.split(4):

        outputs = model(
            input_ids=batch,
            output_hidden_states=True,
            use_cache=False
        )

        x = outputs.hidden_states[9]
        x = x.reshape(-1, 768)

        activations.append(x)

X = torch.cat(activations, dim=0)

print(X.shape)

torch.save(X, "validation.pt")