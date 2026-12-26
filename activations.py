import torch
from transformers import AutoModel, AutoTokenizer
from datasets import load_dataset

model_name = "EleutherAI/pythia-160m-deduped"

device = "cuda" if torch.cuda.is_available() else "cpu"
N = 65536
split = "train"


tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name).to(device)

model.eval()

dataset = load_dataset(
    "Salesforce/wikitext",
    "wikitext-103-raw-v1",
    split=split,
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

    if len(token_ids) >= N:
        break

token_ids = token_ids[:N]

tokens = torch.tensor(token_ids).reshape(-1, 128)

activations = []

with torch.no_grad():
    for batch in tokens.split(16):

        outputs = model(
            input_ids=batch.to(device),
            output_hidden_states=True,
            use_cache=False
        )

        x = outputs.hidden_states[9]
        x = x.reshape(-1, 768)

        activations.append(x.cpu())

X = torch.cat(activations, dim=0).float()
filename = "activations.pt" if split == "train" else "validation.pt"

print(X.shape)

torch.save(X, filename)