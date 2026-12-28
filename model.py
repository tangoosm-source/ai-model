import torch
import torch.nn as nn

from config import EMB_DIM, HIDDEN_DIM, NUM_LAYERS


class CharLSTM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, EMB_DIM)
        self.lstm = nn.LSTM(
            EMB_DIM, HIDDEN_DIM, NUM_LAYERS,
            batch_first=True, dropout=0.1,
        )
        self.head = nn.Linear(HIDDEN_DIM, vocab_size)
        self.hidden_size = HIDDEN_DIM
        self.num_layers = NUM_LAYERS

    def forward(self, x, h=None):
        e = self.emb(x)
        out, h = self.lstm(e, h)
        return self.head(out), h

    def count_params(self):
        return sum(p.numel() for p in self.parameters())

    def init_hidden(self, batch, device):
        return (
            torch.zeros(self.num_layers, batch, self.hidden_size, device=device),
            torch.zeros(self.num_layers, batch, self.hidden_size, device=device),
        )
