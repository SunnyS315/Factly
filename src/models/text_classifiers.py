import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class TextCNN(nn.Module):
    def __init__(self, vocab_size=30000, embedding_dim=128,
                 num_filters=96, num_classes=2, dropout=0.3):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(embedding_dim, num_filters, kernel_size=k)
            for k in (3, 4, 5)
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * 3, num_classes)

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        x = x.transpose(1, 2)

        pooled = []
        for conv in self.convs:
            feature = torch.relu(conv(x))
            pooled.append(torch.max(feature, dim=2).values)

        x = torch.cat(pooled, dim=1)
        return self.fc(self.dropout(x))


class BiLSTM(nn.Module):
    def __init__(self, vocab_size=30000, embedding_dim=128,
                 hidden_dim=128, num_classes=2, dropout=0.3):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, input_ids, lengths):
        x = self.embedding(input_ids)

        packed = pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, _) = self.lstm(packed)

        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        x = torch.cat((forward_hidden, backward_hidden), dim=1)
        return self.fc(self.dropout(x))
