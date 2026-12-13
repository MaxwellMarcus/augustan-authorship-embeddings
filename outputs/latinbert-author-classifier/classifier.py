"""Closed-set author classifier over frozen LatinBERT vectors."""
import numpy as np
import torch
from torch import nn

class AuthorClassifier(nn.Module):
    def __init__(self,classes=4):
        super().__init__()
        self.network=nn.Sequential(nn.LayerNorm(768,elementwise_affine=False),nn.Linear(768,128),nn.GELU(),nn.Dropout(.3),nn.Linear(128,classes))
    def forward(self,x):return self.network(x)

@torch.no_grad()
def predict(model,vectors):
    model.eval()
    return torch.cat([model(torch.as_tensor(vectors[i:i+512],dtype=torch.float32)).softmax(-1) for i in range(0,len(vectors),512)]).numpy()

def entropy(prob):
    return -(prob*np.log(np.maximum(prob,1e-12))).sum(1)/np.log(prob.shape[1])
