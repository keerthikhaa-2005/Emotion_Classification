from Model.data_loader import EmotionDataset

dataset = EmotionDataset("data/train.txt")
print(len(dataset))
print(dataset[0])

# to convert words to numbers 

from collections import Counter
from Utils.preprocessing import tokenize

counter = Counter()

for text, _ in dataset.samples:
    tokens = tokenize(text)
    counter.update(tokens)

vocab = {word: i+1 for i, (word, _) in enumerate(counter.most_common(5000))}

# training the data

import torch
import torch.nn as nn
import torch.optim as optim

from Model.data_loader import EmotionDataset
from Model.emotion_classifier import EmotionClassifier

# Loading the  dataset
dataset = EmotionDataset("data/train.txt")

print("Dataset loaded:", len(dataset))

# trial settings (temporary)
input_size = 100
num_classes = len(dataset.label_to_idx)

# Creating the  model
model = EmotionClassifier(input_size, num_classes)


criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("Training started...")

# trial training loop
for epoch in range(5):
    loss = torch.tensor(0.0)  # placeholder
    print(f"Epoch {epoch+1}/5 - Loss: {loss.item()}")

print("Training finished!")



