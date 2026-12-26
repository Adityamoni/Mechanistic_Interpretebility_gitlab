import torch
import bsf


torch.manual_seed(42)
X = torch.load("activations.pt").float()

bsf_model = bsf.VanillaBSF(768, 1536, 2, 16)

bsf.train(
    bsf_model,
    X,
    epochs= 10,
    lr=4e-4,
    batch_size=512,
    snr=0,
    device="cuda",
    log_every=1
)

torch.save(bsf_model.state_dict(), "bsf.pt")