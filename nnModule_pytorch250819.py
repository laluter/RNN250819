#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# In[2]:


h = torch.tensor([1,0,0,0], dtype=torch.float32)

e = torch.tensor([0,1,0,0], dtype=torch.float32)

l = torch.tensor([0,0,1,0], dtype=torch.float32)

o = torch.tensor([0,0,0,1], dtype=torch.float32)


# In[3]:


inputs = torch.stack([h,e,l,l], dim=0)

target = torch.tensor([3])


# In[4]:


class TinyCharRNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.Wxh = nn.Parameter(torch.tensor([0.5, -0.3, 0.8, -0.2], dtype=torch.float32))

        self.b = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        self.Whh = nn.Parameter(torch.tensor(0.4, dtype=torch.float32))

        self.Why = nn.Parameter(torch.tensor([0.6, -0.3, 0.2, 0.8], dtype=torch.float32))

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:

        h_t = x_seq.new_tensor(0.0)

        for x_t in x_seq:

            Wxh_x = torch.dot(x_t, self.Wxh) + self.b

            h_prev = h_t * self.Whh

            h_t = torch.tanh(Wxh_x + h_prev)

        y_raw = self.Why * h_t

        return y_raw.view(1, -1)


# In[5]:


model = TinyCharRNN()


# In[6]:


optimizer = optim.SGD(model.parameters(), lr=0.1)


# In[8]:


for epoch in range(100):

    logits = model(inputs)

    loss = F.cross_entropy(logits, target)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if(epoch+1) % 10 == 0:

        with torch.no_grad():

            pred_prob = F.softmax(model(inputs), dim=1)


            pred_idx = int(torch.argmax(pred_prob))

        print("=" * 100)
        print("업데이트된 가중치")
        print(f"Wxh={model.Wxh.detach().cpu().numpy()}")
        print(f"b={model.b.item():.6f}")
        print(f"Whh={model.Whh.item():.6f}")
        print(f"Why={model.Why.detach().cpu().numpy()}")
        print("=" * 100)
        print(f"에폭: {epoch+1:3d} | loss: {loss.item():.4f}")
        print(f"예측확률:{pred_prob.cpu().numpy()}")
        print(f"예측 인덱스 : {pred_idx}")
        print(f"예측 글자:{['h','e','l','o'][pred_idx]}")


# In[ ]:




