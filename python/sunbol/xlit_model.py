"""IndicXlit (Indian script -> Roman letters) in pure numpy: a fairseq pre-norm transformer
(6+6 layers, d=256, 4 heads, sinusoidal positions, layernorm_embedding) with beam search.

Weights come from ``xlit_convert`` (a numpy archive made from the pinned checkpoint by a
restricted unpickler). They are converted on first use, locally, from the pinned and
hash-checked source; nothing is executed from the checkpoint.
"""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["IndicXlitModel", "converted_path", "LANG_ORDER", "XLIT_LANG"]

# Language tokens are appended to the dictionary in this order (lang_list.txt: the training languages
# in alphabetical order, English included). Verified by scoring known words in each script.
LANG_ORDER = ["as", "bn", "brx", "en", "gom", "gu", "hi", "kn", "ks", "mai", "ml", "mni", "mr", "ne", "or", "pa", "sa",
              "sd", "si", "ta", "te", "ur"]
# Sunbol language code -> IndicXlit tag
XLIT_LANG = {"kok": "gom"}

PAD, BOS, EOS, UNK = 1, 0, 2, 3
# Per-character log-prob margin within which the rule spelling is kept.
# RULE_MARGIN = 1.2 was set by hand; no record exists of the data it was chosen on. MUCS Roman-script results are
# report only and back no claim.
RULE_MARGIN = 1.2
_LOCK = threading.Lock()


def converted_path() -> Optional[Path]:
    """Path to the converted weights, converting once from the pinned source if it is available locally
    (or downloadable). None if it cannot be had (offline and not downloaded, for example).

    The archive is checked against its sha256 sidecar on every call; if the sidecar is missing or does not
    match, the archive is deleted and converted again from the hash-checked source."""
    from . import models
    from .errors import SunbolError
    from .xlit_convert import CONVERTED_NAME, convert, discard, is_verified

    with _LOCK:
        try:
            if not models.usable("indicxlit-source"):
                return None
            src = models.ensure("indicxlit-source")
        except SunbolError:
            return None
        out = src / CONVERTED_NAME
        if is_verified(out):
            return out
        discard(out)
        convert(src / "indicxlit-indic-en-v1.0", out)
        return out if is_verified(out) else None


def _lev(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
    return d[len(b)]


def _layer_norm(x, w, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def _gelu(x):
    from math import sqrt

    return 0.5 * x * (1.0 + _erf(x / sqrt(2.0)))


def _erf(x):
    # Abramowitz-Stegun 7.1.26 is too coarse; use numpy's vectorised math.erf via frompyfunc on small arrays
    return _ERF(x).astype(np.float32)


_ERF = np.vectorize(math.erf, otypes=[np.float64])


def _sinusoidal(n_pos: int, dim: int, padding_idx: int = PAD) -> np.ndarray:
    half = dim // 2
    emb = math.log(10000) / (half - 1)
    emb = np.exp(np.arange(half, dtype=np.float64) * -emb)
    pos = np.arange(n_pos, dtype=np.float64)[:, None] * emb[None, :]
    table = np.concatenate([np.sin(pos), np.cos(pos)], axis=1)
    table[padding_idx, :] = 0
    return table.astype(np.float32)


class IndicXlitModel:
    def __init__(self, npz_path: Path) -> None:
        z = np.load(npz_path, allow_pickle=False)
        self.meta = json.loads(bytes(z["__meta__"]).decode("utf-8"))
        self.w = {k.replace("__", "."): z[k] for k in z.files if k != "__meta__"}
        src = ["<s>", "<pad>", "</s>", "<unk>"] + self.meta["src_symbols"]
        tgt = ["<s>", "<pad>", "</s>", "<unk>"] + self.meta["tgt_symbols"]
        self.src_index = {s: i for i, s in enumerate(src)}
        self.tgt_symbols = tgt
        self.n_src_base = len(src)
        self.lang_tok = {lang: self.n_src_base + i for i, lang in enumerate(LANG_ORDER)}
        self.dim = self.w["encoder.embed_tokens.weight"].shape[1]
        self.heads = 4
        self.layers = 6
        self.scale = math.sqrt(self.dim)
        self.pos = _sinusoidal(1100, self.dim)
        self._cache: Dict[Tuple[str, str], str] = {}

    # -------------------------------------------------------------- blocks
    def _lin(self, x, name):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def _attn(self, q_in, kv_in, prefix, mask=None):
        H = self.heads
        hd = self.dim // H
        q = self._lin(q_in, prefix + ".q_proj") * (hd ** -0.5)
        k = self._lin(kv_in, prefix + ".k_proj")
        v = self._lin(kv_in, prefix + ".v_proj")
        B, Tq, _ = q.shape
        Tk = k.shape[1]
        q = q.reshape(B, Tq, H, hd).transpose(0, 2, 1, 3)
        k = k.reshape(B, Tk, H, hd).transpose(0, 2, 1, 3)
        v = v.reshape(B, Tk, H, hd).transpose(0, 2, 1, 3)
        s = q @ k.transpose(0, 1, 3, 2)
        if mask is not None:
            s = s + mask
        s = s - s.max(-1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(-1, keepdims=True)
        o = (p @ v).transpose(0, 2, 1, 3).reshape(B, Tq, self.dim)
        return self._lin(o, prefix + ".out_proj")

    def _ffn(self, x, prefix):
        return self._lin(_gelu(self._lin(x, prefix + ".fc1")), prefix + ".fc2")

    def encode(self, ids: List[int]) -> np.ndarray:
        w = self.w
        x = self.scale * w["encoder.embed_tokens.weight"][ids][None]
        x = x + self.pos[2:2 + len(ids)][None]
        x = _layer_norm(x, w["encoder.layernorm_embedding.weight"], w["encoder.layernorm_embedding.bias"])
        for i in range(self.layers):
            p = f"encoder.layers.{i}"
            r = x
            h = _layer_norm(x, w[p + ".self_attn_layer_norm.weight"], w[p + ".self_attn_layer_norm.bias"])
            x = r + self._attn(h, h, p + ".self_attn")
            r = x
            h = _layer_norm(x, w[p + ".final_layer_norm.weight"], w[p + ".final_layer_norm.bias"])
            x = r + self._ffn(h, p)
        return _layer_norm(x, w["encoder.layer_norm.weight"], w["encoder.layer_norm.bias"])

    def decode_step(self, enc: np.ndarray, prev: np.ndarray) -> np.ndarray:
        """prev: [B, T] target ids (starting with EOS). Returns log-probs [B, V] for the next token."""
        w = self.w
        B, T = prev.shape
        x = self.scale * w["decoder.embed_tokens.weight"][prev]
        x = x + self.pos[2:2 + T][None]
        x = _layer_norm(x, w["decoder.layernorm_embedding.weight"], w["decoder.layernorm_embedding.bias"])
        causal = np.triu(np.full((T, T), -1e9, dtype=np.float32), 1)[None, None]
        encb = np.repeat(enc, B, axis=0) if enc.shape[0] != B else enc
        for i in range(self.layers):
            p = f"decoder.layers.{i}"
            r = x
            h = _layer_norm(x, w[p + ".self_attn_layer_norm.weight"], w[p + ".self_attn_layer_norm.bias"])
            x = r + self._attn(h, h, p + ".self_attn", causal)
            r = x
            h = _layer_norm(x, w[p + ".encoder_attn_layer_norm.weight"], w[p + ".encoder_attn_layer_norm.bias"])
            x = r + self._attn(h, encb, p + ".encoder_attn")
            r = x
            h = _layer_norm(x, w[p + ".final_layer_norm.weight"], w[p + ".final_layer_norm.bias"])
            x = r + self._ffn(h, p)
        x = _layer_norm(x, w["decoder.layer_norm.weight"], w["decoder.layer_norm.bias"])
        logits = x[:, -1] @ w["decoder.output_projection.weight"].T
        logits = logits - logits.max(-1, keepdims=True)
        return logits - np.log(np.exp(logits).sum(-1, keepdims=True))

    # -------------------------------------------------------------- API
    def source_ids(self, word: str, lang: str) -> List[int]:
        tag = XLIT_LANG.get(lang, lang)
        if tag not in self.lang_tok:
            tag = "hi"
        ids = [self.lang_tok[tag]] + [self.src_index.get(c, UNK) for c in word] + [EOS]
        return ids

    def score(self, word: str, lang: str, target: str) -> float:
        enc = self.encode(self.source_ids(word, lang))
        tgt_index = {s: i for i, s in enumerate(self.tgt_symbols)}
        ids = [EOS] + [tgt_index.get(c, UNK) for c in target]
        total = 0.0
        for t in range(1, len(ids) + 1):
            lp = self.decode_step(enc, np.array([ids[:t]]))
            nxt = ids[t] if t < len(ids) else EOS
            total += float(lp[0, nxt])
        return total

    def transliterate(self, word: str, lang: str, beam: int = 6, max_len: int = 40) -> str:
        """Chat-style spelling: Sunbol's letter rules, checked by IndicXlit. The model's own best answer is used
        when it finds the rule spelling clearly implausible (alone it tends to English look-alikes for short
        words: कल -> "cull")."""
        key = (word, lang)
        if key in self._cache:
            return self._cache[key]
        from .text.translit import romanize_word

        rule = romanize_word(word, lang)
        nbest = self.nbest(word, lang, beam=beam, max_len=max_len)
        if not nbest:
            out = rule
        else:
            best, best_score = nbest[0]
            rule_score = self.score(word, lang, rule) / (len(rule) + 1) if rule.isascii() and rule else -1e9
            # keep the chat-style rule spelling unless the model finds it clearly implausible
            out = rule if rule_score >= best_score - RULE_MARGIN else best
        self._cache[key] = out
        return out

    def nbest(self, word: str, lang: str, beam: int = 6, max_len: int = 40) -> List[Tuple[str, float]]:
        enc = self.encode(self.source_ids(word, lang))
        beams: List[Tuple[float, List[int]]] = [(0.0, [EOS])]
        done: List[Tuple[float, List[int]]] = []
        for _ in range(max_len):
            prev = np.array([b[1] for b in beams])
            lp = self.decode_step(enc, prev)
            lp[:, PAD] = -1e9
            lp[:, BOS] = -1e9
            lp[:, UNK] = -1e9
            lp[:, len(self.tgt_symbols):] = -1e9  # language tokens are never output
            cand = []
            for bi, (s, seq) in enumerate(beams):
                top = np.argsort(lp[bi])[::-1][:beam]
                for t in top:
                    cand.append((s + float(lp[bi, t]), seq + [int(t)]))
            cand.sort(key=lambda c: -c[0])
            beams = []
            for s, seq in cand:
                if seq[-1] == EOS:
                    done.append((s / (len(seq) - 1), seq))
                else:
                    beams.append((s, seq))
                if len(beams) == beam:
                    break
            if not beams or len(done) >= beam:
                break
        if not done:
            done = [(s / max(1, len(seq) - 1), seq) for s, seq in beams]
        out: Dict[str, float] = {}
        for sc, seq in sorted(done, key=lambda d: -d[0]):
            text = "".join(self.tgt_symbols[i] for i in seq[1:] if i not in (EOS, PAD, BOS, UNK))
            text = text.replace("madeupword0000", "").replace("madeupword0001", "")
            if text and text not in out:
                out[text] = sc
        return list(out.items())

    def to_roman(self, words: Sequence[str], language: str) -> List[str]:
        return [self.transliterate(w, language) if w else w for w in words]
