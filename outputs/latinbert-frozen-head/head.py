"""A residual metric head over fixed, unit-length 768-D LatinBERT embeddings."""
import torch
from torch import nn
from torch.nn import functional as F

class AuthorshipHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(768,elementwise_affine=False)
        self.down=nn.Linear(768,256)
        self.dropout=nn.Dropout(.2)
        self.up=nn.Linear(256,768)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
    def forward(self,x):
        adjustment=self.up(self.dropout(F.gelu(self.down(self.norm(x)))))
        return F.normalize(x+adjustment,dim=-1)

@torch.no_grad()
def transform(model,vectors,batch_size=512):
    model.eval()
    return torch.cat([model(torch.as_tensor(vectors[i:i+batch_size],dtype=torch.float32))
                      for i in range(0,len(vectors),batch_size)]).numpy()
