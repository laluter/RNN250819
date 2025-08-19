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


inputs = inputs.unsqueeze(1)

inputs


# In[10]:


class TinyCharRNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.rnn = nn.RNN(input_size=4, hidden_size=1, batch_first=False)

        self.fc = nn.Linear(1, 4)

    def forward(self, x):

        output, hidden = self.rnn(x)

        print("=" * 100)

        print(f"output={output}")

        print(f"hidden={hidden}")

        print(f"hidden[-1]={hidden[-1]}")
        logits = self.fc(hidden[-1])

        print(f"logits={logits}")

        return logits


# In[11]:


model = TinyCharRNN()


# In[12]:


optimizer = optim.SGD(model.parameters(), lr=0.1)


# In[13]:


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

        print("=" * 50)
        print(f"에폭: {epoch+1} | loss: {loss.item():.4f}")
        print(f"예측확률:{pred_prob.numpy()}")
        print(f"예측 글자:{['h','e','l','o'][pred_idx]}")


# In[ ]:




