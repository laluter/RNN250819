#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# In[2]:


corpus = [
    'king brave man',
    'queen beautiful women',
]

words = []

for sentence in corpus:

    for word in sentence.split():

        if word not in words:

            words.append(word)

print(f"words={words}")


# In[3]:


word_to_idx = {word: idx for idx, word in enumerate(words)}

print(f"word_to_idx={word_to_idx}")


# In[4]:


idx_to_word = {idx: word for idx, word in enumerate(words)}

print(f"idx_to_word={idx_to_word}")


# In[5]:


vocab_size = len(words)

print(f"vocab_size={vocab_size}")


# In[6]:


X = [
    word_to_idx['king'],
    word_to_idx['brave'],
    word_to_idx['brave'],
    word_to_idx['man'],
    word_to_idx['queen'],
    word_to_idx['beautiful'],
    word_to_idx['beautiful'],
    word_to_idx['women']
]

X


# In[7]:


y = [
    word_to_idx['brave'],
    word_to_idx['king'],
    word_to_idx['man'],
    word_to_idx['brave'],
    word_to_idx['beautiful'],
    word_to_idx['queen'],
    word_to_idx['women'],
    word_to_idx['beautiful']
]

y


# In[8]:


def to_one_hot(data, vocab_size):
    return np.eye(vocab_size)[data]


# In[9]:


X_onehot = to_one_hot(X, vocab_size)

X_onehot


# In[10]:


y_onehot = to_one_hot(y, vocab_size)

y_onehot


# In[11]:


X_tensor = torch.FloatTensor(X_onehot)

X_tensor


# In[12]:


y_tensor = torch.FloatTensor(y_onehot)

y_tensor


# In[13]:


embedding_dim = 2

model = nn.Sequential(

    nn.Linear(vocab_size, embedding_dim, bias=False),

    nn.Linear(embedding_dim, vocab_size, bias=False)
)


# In[14]:


optimizer = optim.Adam(model.parameters(), lr=0.01)


# In[15]:


loss_fn = nn.CrossEntropyLoss()


# In[16]:


epochs = 3000

for epoch in range(epochs):

    optimizer.zero_grad()

    output = model(X_tensor)

    loss = loss_fn(output, torch.argmax(y_tensor, dim=1))

    loss.backward()

    optimizer.step()

    if(epoch+1) % 500 == 0:

        print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')


# In[17]:


with torch.no_grad():
    vectors = model[0].weight.data.numpy()

print(f"vectors={vectors}")


# In[18]:


w2v_df = pd.DataFrame(vectors.T, columns=['x1', 'x2'])

print(w2v_df)


# In[19]:


w2v_df['word'] = words

print(w2v_df)


# In[20]:


plt.style.use("ggplot")

plt.figure(figsize=(10,10))

plt.rcParams["font.size"] = 15

plt.scatter(w2v_df['x1'], w2v_df['x2'])

for i, txt in enumerate(w2v_df['word']):
    plt.annotate(txt, (w2v_df['x1'][i], w2v_df['x2'][i]))

plt.show()


# In[ ]:




