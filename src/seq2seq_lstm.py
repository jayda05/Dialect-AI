
import torch
import torch.nn as nn
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence
)
class LSTMEncoder(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim=256,
        hidden_dim=256,
        num_layers=1,
        dropout=0.2,
        pad_id=0
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=pad_id
        )

        self.dropout = nn.Dropout(dropout)

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.0
        )

        # Convert bidirectional states to decoder-sized states
        self.fc_hidden = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc_cell = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, source, source_lengths):

        embedded = self.dropout(self.embedding(source))

        packed = pack_padded_sequence(
            embedded,
            source_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        packed_outputs, (hidden, cell) = self.lstm(packed)

        outputs, _ = pad_packed_sequence(
            packed_outputs,
            batch_first=True,
            total_length=source.size(1)
        )

        batch_size = source.size(0)

        # Combine forward and backward states
        hidden = hidden.view(
            self.num_layers, 2, batch_size, self.hidden_dim
        )

        cell = cell.view(
            self.num_layers, 2, batch_size, self.hidden_dim
        )

        hidden = torch.cat([hidden[:, 0], hidden[:, 1]], dim=2)
        cell = torch.cat([cell[:, 0], cell[:, 1]], dim=2)

        hidden = torch.tanh(self.fc_hidden(hidden))
        cell = torch.tanh(self.fc_cell(cell))

        return outputs, hidden, cell

class BahdanauAttention(nn.Module):
    def __init__(self, encoder_dim=512, decoder_dim=256, attention_dim=256):
        super().__init__()

        self.encoder_projection = nn.Linear(
            encoder_dim, attention_dim
        )

        self.decoder_projection = nn.Linear(
            decoder_dim, attention_dim
        )

        self.energy = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, decoder_hidden, encoder_outputs, source_lengths):

        # decoder_hidden: [B, 256]
        # encoder_outputs: [B, S, 512]

        encoder_features = self.encoder_projection(encoder_outputs)

        decoder_features = self.decoder_projection(
            decoder_hidden
        ).unsqueeze(1)

        scores = self.energy(
            torch.tanh(encoder_features + decoder_features)
        ).squeeze(-1)

        # Mask padding positions
        positions = torch.arange(
            encoder_outputs.size(1),
            device=encoder_outputs.device
        ).unsqueeze(0)

        mask = positions >= source_lengths.to(
            encoder_outputs.device
        ).unsqueeze(1)

        scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)

        attention_weights = torch.softmax(scores, dim=1)

        context_vector = torch.bmm(
            attention_weights.unsqueeze(1),
            encoder_outputs
        ).squeeze(1)

        return context_vector, attention_weights

class LSTMDecoder(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim=256,
        hidden_dim=256,
        encoder_dim=512,
        attention_dim=256,
        dropout=0.2,
        pad_id=0
    ):
        super().__init__()

        self.hidden_dim = hidden_dim

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=pad_id
        )

        self.attention = BahdanauAttention(
            encoder_dim=encoder_dim,
            decoder_dim=hidden_dim,
            attention_dim=attention_dim
        )

        self.dropout = nn.Dropout(dropout)

        self.lstm = nn.LSTM(
            input_size=embedding_dim + encoder_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True
        )

        self.fc_out = nn.Linear(
            hidden_dim + encoder_dim + embedding_dim,
            vocab_size
        )

    def forward(
        self,
        input_token,
        hidden,
        cell,
        encoder_outputs,
        source_lengths
    ):

        # input_token: [B]
        embedded = self.dropout(
            self.embedding(input_token)
        )

        # [B, 512]
        context_vector, attention_weights = self.attention(
            hidden[-1],
            encoder_outputs,
            source_lengths
        )

        # LSTM input: [B, 1, 768]
        lstm_input = torch.cat(
            [embedded, context_vector], dim=1
        ).unsqueeze(1)

        output, (hidden, cell) = self.lstm(
            lstm_input, (hidden, cell)
        )

        output = output.squeeze(1)

        # Combine decoder output, context, and embedding
        prediction_input = torch.cat(
            [output, context_vector, embedded], dim=1
        )

        predictions = self.fc_out(prediction_input)

        return predictions, hidden, cell, attention_weights

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, source, source_lengths, target, teacher_forcing_ratio=0.5):

        batch_size = source.size(0)
        target_length = target.size(1)

        vocab_size = self.decoder.fc_out.out_features

        outputs = torch.zeros(
            batch_size,
            target_length - 1,
            vocab_size,
            device=self.device
        )

        encoder_outputs, hidden, cell = self.encoder(
            source, source_lengths
        )

        # First decoder input is BOS
        decoder_input = target[:, 0]

        for t in range(1, target_length):

            predictions, hidden, cell, _ = self.decoder(
                decoder_input,
                hidden,
                cell,
                encoder_outputs,
                source_lengths
            )

            outputs[:, t - 1, :] = predictions

            teacher_force = torch.rand(1).item() < teacher_forcing_ratio

            predicted_token = predictions.argmax(dim=1)

            decoder_input = target[:, t] if teacher_force else predicted_token

        return outputs