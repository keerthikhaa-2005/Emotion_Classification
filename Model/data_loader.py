import torch
from torch.utils.data import Dataset

class EmotionDataset(Dataset):
    def __init__(self, file_path):
        self.samples = []

        with open(file_path, "r") as f:
            for line in f:
                text, label = line.strip().split(";")
                self.samples.append((text, label))

        self.labels = list(set(label for _, label in self.samples))
        self.label_to_idx = {label: i for i, label in enumerate(self.labels)}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text, label = self.samples[idx]
        return text, self.label_to_idx[label]