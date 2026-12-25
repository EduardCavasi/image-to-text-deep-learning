import torch.nn as nn
import torch

class Attention(nn.Module):
    def __init__(self, feat_dim, hid_dim, att_dim):
        super().__init__()
        self.wa = nn.Linear(feat_dim, att_dim)
        self.wh = nn.Linear(hid_dim, att_dim)
        self.w = nn.Linear(att_dim, 1)

    def forward(self, feats, h):
        e = self.w(torch.tanh(self.wa(feats) + self.wh(h).unsqueeze(1))).squeeze(2)
        alpha = e.softmax(dim=1)
        return (alpha.unsqueeze(2) * feats).sum(1), alpha

class Decoder(nn.Module):
    def __init__(self, vocab_size, feat_dim=2048, emb=512, hid=512, att=512, dropout=0.5):
        super().__init__()
        self.init_h = nn.Linear(feat_dim, hid)
        self.init_c = nn.Linear(feat_dim, hid)

        self.embed = nn.Embedding(vocab_size, emb, padding_idx=0)

        self.att = Attention(feat_dim, hid, att)
        self.beta = nn.Linear(hid, feat_dim)

        self.lstm = nn.LSTMCell(emb + feat_dim, hid)

        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hid, vocab_size)

    def forward(self, feats, caps):
        # feats shape (B, 49, 2048)
        # caps shape (B, T)
        mean = feats.mean(1)
        h, c = torch.tanh(self.init_h(mean)), torch.tanh(self.init_c(mean))

        emb = self.embed(caps)

        T = caps.size(1) - 1
        logits = feats.new_zeros(feats.size(0), T, self.out.out_features)
        alphas = feats.new_zeros(feats.size(0), T, feats.size(1))
        for t in range(T):
            z, a = self.att(feats, h)
            z = torch.sigmoid(self.beta(h)) * z
            h, c = self.lstm(torch.cat([emb[:, t], z], dim=1), (h, c))
            logits[:, t] = self.out(self.drop(h))
            alphas[:, t] = a

        return logits, alphas

    @torch.no_grad()
    def generate(self, feats, sos, max_len=20):
        mean = feats.mean(1)
        h, c = torch.tanh(self.init_h(mean)), torch.tanh(self.init_c(mean))

        word = torch.full((feats.size(0),), sos, dtype=torch.long, device=feats.device)
        out = []
        for _ in range(max_len):
            z, _ = self.att(feats, h)
            z = torch.sigmoid(self.beta(h)) * z
            h, c = self.lstm(torch.cat([self.embed(word), z], dim=1), (h, c))
            word = self.out(h).argmax(1)
            out.append(word)

        return torch.stack(out, 1)

    @torch.no_grad()
    def beam_search(self, feats, sos, eos, beam=3, max_len=20):
        # feats shape (1, 49, 2048), returns list of token ids
        feats = feats.expand(beam, -1, -1)
        mean = feats.mean(1)
        h, c = torch.tanh(self.init_h(mean)), torch.tanh(self.init_c(mean))

        words = torch.full((beam,), sos, dtype=torch.long, device=feats.device)
        scores = feats.new_full((beam,), float("-inf"))
        scores[0] = 0
        seqs = words.new_zeros(beam, 0)
        done = []

        for _ in range(max_len):
            z, _ = self.att(feats, h)
            z = torch.sigmoid(self.beta(h)) * z
            h, c = self.lstm(torch.cat([self.embed(words), z], dim=1), (h, c))
            logp = self.out(h).log_softmax(1)

            vocab_size = logp.size(1)
            scores, idx = (scores.unsqueeze(1) + logp).view(-1).topk(beam)
            beam_idx, words = idx // vocab_size, idx % vocab_size # beam with highest scores, new word idx for each 
            h, c = h[beam_idx], c[beam_idx]
            seqs = torch.cat([seqs[beam_idx], words.unsqueeze(1)], dim=1)

            ended = (words == eos) & scores.isfinite()
            for i in ended.nonzero().flatten().tolist():
                done.append((scores[i].item() / seqs.size(1), seqs[i].tolist()))
            scores = scores.masked_fill(ended, float("-inf"))

            if len(done) >= beam or not scores.isfinite().any():
                break

        if not done:
            done = [(scores[0].item(), seqs[0].tolist())]

        return max(done, key=lambda x: x[0])[1]