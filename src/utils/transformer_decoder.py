import torch.nn as nn
import torch

class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size, feat_dim=2048, emb=512, heads=8, layers=2, dropout=0.3, max_len=64):
        super().__init__()
        self.d_model = emb
        self.encoder_dim = feat_dim
        self.height = 7
        self.width = 7

        self.projection = nn.Linear(
            self.encoder_dim,
            self.d_model
        )

        self.position_embedding = nn.Parameter(
            torch.randn(
                1,
                self.height * self.width,
                self.d_model
            ) * 0.02
        )

        self.layer_norm = nn.LayerNorm(self.d_model)

        self.embed = nn.Embedding(vocab_size, emb, padding_idx=0)

        self.text_position_embedding = nn.Parameter(
            torch.randn(1, max_len, self.d_model) * 0.02
        )

        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                self.d_model, heads, 4 * self.d_model, dropout, batch_first=True
            ),
            layers
        )

        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(self.d_model, vocab_size)

        nn.init.normal_(self.embed.weight, std=0.02)
        self.out.weight = self.embed.weight

    def encode(self, feats):
        feats = self.projection(feats)
        feats = feats + self.position_embedding
        return self.layer_norm(feats)

    def decode(self, memory, tokens):
        T = tokens.size(1)
        x = self.embed(tokens) + self.text_position_embedding[:, :T]
        causal = torch.ones(T, T, dtype=torch.bool, device=tokens.device).triu(1)
        x = self.decoder(
            self.drop(x), memory,
            tgt_mask=causal,
            tgt_key_padding_mask=tokens == 0
        )

        return self.out(x)

    def forward(self, feats, caps):
        # feats shape (B, 49, 2048)
        # caps shape (B, T)
        return self.decode(self.encode(feats), caps[:, :-1]) # (B, T-1, vocab_size)

    @torch.no_grad()
    def generate(self, feats, sos, max_len=20):
        memory = self.encode(feats)
        seqs = torch.full((feats.size(0), 1), sos, dtype=torch.long, device=feats.device)
        for _ in range(max_len):
            word = self.decode(memory, seqs)[:, -1].argmax(1)
            seqs = torch.cat([seqs, word.unsqueeze(1)], dim=1)

        return seqs[:, 1:]

    @torch.no_grad()
    def beam_search(self, feats, sos, eos, beam=3, max_len=20):
        # feats shape (1, 49, 2048), returns list of token ids
        memory = self.encode(feats).expand(beam, -1, -1)

        seqs = torch.full((beam, 1), sos, dtype=torch.long, device=feats.device)
        scores = feats.new_full((beam,), float("-inf"))
        scores[0] = 0
        done = []

        for _ in range(max_len):
            logp = self.decode(memory, seqs)[:, -1].log_softmax(1)

            vocab_size = logp.size(1)
            scores, idx = (scores.unsqueeze(1) + logp).view(-1).topk(beam)
            beam_idx, words = idx // vocab_size, idx % vocab_size
            seqs = torch.cat([seqs[beam_idx], words.unsqueeze(1)], dim=1)

            ended = (words == eos) & scores.isfinite()
            for i in ended.nonzero().flatten().tolist():
                done.append((scores[i].item() / (seqs.size(1) - 1), seqs[i, 1:].tolist()))
            scores = scores.masked_fill(ended, float("-inf"))

            # sums only decrease, so stop once no live beam can beat the best finished one
            if done and scores.max().item() / max_len <= max(done)[0]:
                break

        if not done:
            done = [(scores[0].item(), seqs[0, 1:].tolist())]

        return max(done, key=lambda x: x[0])[1]