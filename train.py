import torch
from sae import TopKSAE
from torch.nn import functional as F

X = torch.load("activations.pt").float()

model = TopKSAE(768, 3072, 32)

optimizer = torch.optim.Adam(model.parameters(), lr = 4e-4)


for epoch in range(30):

    perm = torch.randperm(len(X))
    X_shuffled = X[perm]
    running_loss = 0.0

    for batch in X_shuffled.split(256):
        batch_hat, Z_hat = model(batch)
        loss = F.mse_loss(batch_hat, batch)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        model.normalize_decoder()

        running_loss += loss.item()

        print(f"Epoch {epoch+1}: Loss = {running_loss / 8:.6f}")


torch.save(model.state_dict(), "sae.pt")