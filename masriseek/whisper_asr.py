"""Frozen Whisper: N-best decoding and teacher-forced scoring (GPU; needs torch + transformers).

Design choices (frozen):
  * openai/whisper-large-v3, fp16, language forced to Arabic, task transcribe, no timestamps;
  * beam 5, 5 returned hypotheses, greedy fallback never used;
  * every hypothesis is re-scored with our own teacher-forced scorer, so stored log-probs
    do not depend on how a transformers version reports beam scores;
  * clips over 30 s are split in two overlapping halves (Whisper's feature extractor
    would silently truncate them);
  * hallucination flags are stored, never used to drop clips.

Smoke test on Day 2: decode 20 clips and check that each clip gets 5 hypotheses and that
the 1-best equals plain beam-5 decoding.
"""
from __future__ import annotations

import gzip
from dataclasses import dataclass

import numpy as np

from .normalize import normalize

HALLUCINATION_PHRASES = ("ترجمة نانسي قنقر", "اشتركوا في القناة", "شكرا للمشاهدة", "سبحان الله وبحمده")
_HALLU_NORM = tuple(normalize(p) for p in HALLUCINATION_PHRASES)


def compression_ratio(text: str) -> float:
    b = text.encode("utf-8")
    return len(b) / max(len(gzip.compress(b)), 1)


def hallucination_flags(text: str) -> list[str]:
    flags = []
    t = normalize(text)
    if any(p and p in t for p in _HALLU_NORM):
        flags.append("known_phrase")
    if len(text) > 40 and compression_ratio(text) > 2.4:
        flags.append("repetitive")
    if not t:
        flags.append("empty")
    return flags


@dataclass
class DecodeConfig:
    model_id: str = "openai/whisper-large-v3"
    language: str = "ar"
    num_beams: int = 5
    num_return: int = 5
    tokens_per_second: float = 10.0
    min_new_tokens_cap: int = 64
    max_new_tokens_cap: int = 440
    batch_size: int = 2           # clips per batch, 5 beams each
    dtype: str = "float16"


class WhisperASR:
    def __init__(self, cfg: DecodeConfig | None = None, device: str | None = None):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.torch = torch
        self.cfg = cfg or DecodeConfig()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = getattr(torch, self.cfg.dtype) if self.device == "cuda" else torch.float32
        self.dtype = dtype
        self.processor = WhisperProcessor.from_pretrained(self.cfg.model_id)
        try:  # transformers v5 uses `dtype`; older versions use `torch_dtype`
            model = WhisperForConditionalGeneration.from_pretrained(self.cfg.model_id, dtype=dtype)
        except TypeError:
            model = WhisperForConditionalGeneration.from_pretrained(self.cfg.model_id, torch_dtype=dtype)
        self.model = model.to(self.device).eval()
        tok = self.processor.tokenizer
        self.tok = tok
        ids = tok.convert_tokens_to_ids
        self.prefix = [ids("<|startoftranscript|>"), ids(f"<|{self.cfg.language}|>"), ids("<|transcribe|>"),
                       ids("<|notimestamps|>")]
        self.eot = ids("<|endoftext|>")
        self.first_special = self.eot  # every text token id is smaller than <|endoftext|>
        ns = ids("<|nospeech|>")
        self.nospeech = ns if ns != tok.unk_token_id else ids("<|nocaptions|>")

    # ---------------- features and encoder
    def features(self, audios: list[np.ndarray]):
        feats = self.processor.feature_extractor(audios, sampling_rate=16_000, return_tensors="pt").input_features
        return feats.to(self.device, dtype=self.dtype)

    def encode(self, feats):
        with self.torch.inference_mode():
            return self.model.get_encoder()(feats).last_hidden_state

    # ---------------- decoding
    def _max_new(self, seconds: float) -> int:
        c = self.cfg
        return int(min(c.max_new_tokens_cap, max(c.min_new_tokens_cap, c.tokens_per_second * seconds + 32)))

    def decode_nbest(self, audios: list[np.ndarray]) -> list[list[list[int]]]:
        """Token ids (text tokens only) of the N best hypotheses per clip, best first."""
        c = self.cfg
        feats = self.features(audios)
        longest = max(len(a) for a in audios) / 16_000
        # Plain beam search from GenerationMixin, with the Whisper prefix as decoder input. Whisper's own
        # generate() (transformers 5.x) copies each clip num_return times and beam-searches every copy, so
        # all N "hypotheses" came back identical (and it cost 5x the time and memory).
        from transformers.generation.utils import GenerationMixin
        prefix = self.torch.tensor([self.prefix] * len(audios), device=self.device)
        with self.torch.inference_mode():
            gen = GenerationMixin.generate(self.model, input_features=feats, decoder_input_ids=prefix,
                                           num_beams=c.num_beams, num_return_sequences=c.num_return,
                                           do_sample=False, max_new_tokens=self._max_new(longest))
        seqs = gen if self.torch.is_tensor(gen) else gen["sequences"]
        if seqs.shape[0] != len(audios) * c.num_return:
            raise RuntimeError(f"expected {len(audios) * c.num_return} sequences, got {seqs.shape[0]}; "
                               "this transformers version may not return N-best for Whisper. "
                               "Pin the version from the Day-2 smoke test.")
        out = []
        for i in range(len(audios)):
            rows = seqs[i * c.num_return:(i + 1) * c.num_return].tolist()
            out.append([[t for t in r if t < self.first_special] for r in rows])
        return out

    # ---------------- teacher-forced scoring
    def score_ids(self, enc_one, text_ids: list[list[int]], max_batch: int = 16) -> list[tuple[float, int]]:
        """log P(text + <eot> | audio, prefix) and the number of scored tokens, per text.

        Texts are scored ``max_batch`` at a time: one clip can be a candidate for many queries, and each
        row of a batch runs cross-attention over the clip's whole encoding (out of memory on a 15 GB T4
        at a few hundred rows)."""
        if len(text_ids) > max_batch:
            return [s for i in range(0, len(text_ids), max_batch)
                    for s in self.score_ids(enc_one, text_ids[i:i + max_batch], max_batch)]
        torch = self.torch
        seqs = [self.prefix + ids + [self.eot] for ids in text_ids]
        L = max(len(s) for s in seqs)
        n = len(seqs)
        inp = torch.full((n, L), self.eot, dtype=torch.long, device=self.device)
        mask = torch.zeros((n, L), dtype=torch.long, device=self.device)
        for i, s in enumerate(seqs):
            inp[i, :len(s)] = torch.tensor(s, device=self.device)
            mask[i, :len(s)] = 1
        from transformers.modeling_outputs import BaseModelOutput
        enc = BaseModelOutput(last_hidden_state=enc_one.expand(n, -1, -1))
        with torch.inference_mode():
            logits = self.model(encoder_outputs=enc, decoder_input_ids=inp[:, :-1],
                                decoder_attention_mask=mask[:, :-1]).logits
            logp = logits.float().log_softmax(-1).gather(-1, inp[:, 1:].unsqueeze(-1)).squeeze(-1)
            pos = torch.arange(L - 1, device=self.device)[None, :]
            valid = mask[:, 1:].bool() & (pos >= len(self.prefix) - 1)
            totals = (logp * valid).sum(1).tolist()
            counts = valid.sum(1).tolist()
        return list(zip(totals, counts))

    def score_texts(self, enc_one, texts: list[str]) -> list[tuple[float, int]]:
        """Teacher-forced score of raw texts (tokenized with Whisper's leading-space convention)."""
        ids = [self.tok.encode(" " + t.strip(), add_special_tokens=False) for t in texts]
        return self.score_ids(enc_one, ids)

    def no_speech_prob(self, enc_one) -> float:
        torch = self.torch
        inp = torch.tensor([[self.prefix[0]]], device=self.device)
        with torch.inference_mode():
            from transformers.modeling_outputs import BaseModelOutput
            logits = self.model(encoder_outputs=BaseModelOutput(last_hidden_state=enc_one),
                                decoder_input_ids=inp).logits
        return float(logits[0, -1].float().softmax(-1)[self.nospeech])

    # ---------------- one record per clip
    def transcribe_records(self, recs_audio: list[tuple[dict, np.ndarray]]) -> list[dict]:
        """Decode a batch of (manifest record, audio) and return nbest.jsonl records."""
        out = []
        normal = [(r, a) for r, a in recs_audio if len(a) <= 30 * 16_000]
        long = [(r, a) for r, a in recs_audio if len(a) > 30 * 16_000]
        if normal:
            ids_all = self.decode_nbest([a for _, a in normal])
            enc = self.encode(self.features([a for _, a in normal]))
            for k, ((rec, audio), ids) in enumerate(zip(normal, ids_all)):
                scores = self.score_ids(enc[k:k + 1], ids)
                out.append(self._record(rec, audio, [ids], [scores], enc[k:k + 1]))
        for rec, audio in long:  # rare: two halves with 1 s overlap, hypotheses joined rank-wise
            mid = len(audio) // 2
            halves = [audio[:mid + 8_000], audio[max(mid - 8_000, 0):]]
            ids_h = self.decode_nbest(halves)
            enc = self.encode(self.features(halves))
            scores_h = [self.score_ids(enc[k:k + 1], ids_h[k]) for k in range(2)]
            out.append(self._record(rec, audio, ids_h, scores_h, enc[0:1], split_long=True))
        return out

    def _record(self, rec, audio, ids_parts, score_parts, enc_first, split_long=False) -> dict:
        hyps = []
        n = len(ids_parts[0])
        for r in range(n):
            raw = " ".join(self.tok.decode(p[r], skip_special_tokens=True).strip() for p in ids_parts).strip()
            lp = sum(s[r][0] for s in score_parts)
            nt = sum(s[r][1] for s in score_parts)
            hyps.append({"rank": r + 1, "text_raw": raw, "text_norm": normalize(raw), "logprob": float(lp),
                         "n_tokens": int(nt), "avg_logprob": float(lp / max(nt, 1))})
        best = hyps[0]["text_raw"] if hyps else ""
        return {
            "clip_id": rec["clip_id"], "corpus": rec.get("corpus", ""), "model": self.cfg.model_id,
            "decode": {"num_beams": self.cfg.num_beams, "num_return": self.cfg.num_return,
                       "language": self.cfg.language},
            "duration": round(len(audio) / 16_000, 3), "split_long": split_long,
            "no_speech_prob": self.no_speech_prob(enc_first),
            "compression_ratio": round(compression_ratio(best), 3) if best else 0.0,
            "flags": hallucination_flags(best),
            "hyps": hyps,
        }
