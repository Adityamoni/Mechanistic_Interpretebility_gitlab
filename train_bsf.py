import torch
import bsf


X = torch.load("activations.pt").float()

bsf_model = bsf.VanillaBSF(768, 1536, 2, 16)

bsf.train(
    bsf_model,
    X,
    epochs=3kuch jyad0,
    lr=4e-4,
    batch_size=256,
    snr=0,
    device="cpu",
    log_every=1
)

torch.save(bsf_model.state_dict(), "bsf.pt")