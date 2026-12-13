import torch
import torch.nn as nn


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
    def __init__(self, vocab_size, feat_dim=2048, emb=512, hid=512, att=512, drop=0.5):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.att = Attention(feat_dim, hid, att)
        self.init_h = nn.Linear(feat_dim, hid)
        self.init_c = nn.Linear(feat_dim, hid)
        self.beta = nn.Linear(hid, feat_dim)
        self.lstm = nn.LSTMCell(emb + feat_dim, hid)
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(hid, vocab_size)

    def _init_state(self, feats):
        mean = feats.mean(1)
        return torch.tanh(self.init_h(mean)), torch.tanh(self.init_c(mean))

    def _step(self, feats, word_emb, h, c):
        z, a = self.att(feats, h)
        z = torch.sigmoid(self.beta(h)) * z
        h, c = self.lstm(torch.cat([word_emb, z], 1), (h, c))
        return h, c, a

    def forward(self, feats, caps):
        h, c = self._init_state(feats)
        emb = self.embed(caps)
        T = caps.size(1) - 1
        logits = feats.new_zeros(feats.size(0), T, self.out.out_features)
        alphas = feats.new_zeros(feats.size(0), T, feats.size(1))
        for t in range(T):
            h, c, a = self._step(feats, emb[:, t], h, c)
            logits[:, t] = self.out(self.drop(h))
            alphas[:, t] = a
        return logits, alphas

    @torch.no_grad()
    def generate(self, feats, sos, max_len=20):
        h, c = self._init_state(feats)
        word = torch.full((feats.size(0),), sos, dtype=torch.long, device=feats.device)
        out = []
        for _ in range(max_len):
            h, c, _ = self._step(feats, self.embed(word), h, c)
            word = self.out(h).argmax(1)
            out.append(word)
        return torch.stack(out, 1)
