import torch
import bsf
from sae import TopKSAE
from torch.nn import functional as F

X = torch.load("validation.pt").float()

sae_model = TopKSAE(768, 3072, 32)
sae_model.load_state_dict(torch.load("sae.pt", map_location="cpu"))

bsf_model = bsf.VanillaBSF(768, 1536, 2, 16)
bsf_model.load_state_dict(torch.load("bsf.pt", map_location="cpu"))

sae_model.eval()
bsf_model.eval()

def recon_r2(X, X_hat):
    ss_res = (X - X_hat).pow(2).sum()
    ss_tot = (X - X.mean(dim=0, keepdim=True)).pow(2).sum()

    return (1 - ss_res / ss_tot.clamp_min(1e-12)).item()

with torch.no_grad():
    X_sae, Z_sae = sae_model(X)
    X_bsf, Z_bsf = bsf_model(X)






active_sae = Z_sae.abs() > 1e-6

print("\nSAE RESULTS")
print("MSE:", F.mse_loss(X_sae, X).item())
print("R2:", recon_r2(X, X_sae))
print("Average L0:", active_sae.float().sum(dim=1).mean().item())
print("Dead features:", (~active_sae.any(dim=0)).sum().item())


# BSF metrics
active_bsf = Z_bsf.norm(dim=-1) > 1e-6
active_coords = Z_bsf.abs() > 1e-6

print("\nBSF RESULTS")
print("MSE:", F.mse_loss(X_bsf, X).item())
print("R2:", recon_r2(X, X_bsf))
print("Average active blocks:", active_bsf.float().sum(dim=1).mean().item())
print("Average active coordinates:", active_coords.sum(dim=(1, 2)).float().mean().item())
print("Dead blocks:", (~active_bsf.any(dim=0)).sum().item())