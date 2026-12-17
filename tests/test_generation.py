import math
from types import SimpleNamespace

import torch
import torch.nn as nn

from llama.generation import Llama


class _DummyTokenizer:
    pad_id = 0
    eos_id = 2
    bos_id = 1


class _DummyModel(nn.Module):
    def __init__(self, vocab_size: int = 8, max_seq_len: int = 16, max_batch_size: int = 4):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.params = SimpleNamespace(max_seq_len=max_seq_len, max_batch_size=max_batch_size)
        self.vocab_size = vocab_size
        self.forward_calls = 0

    def forward(self, tokens: torch.Tensor, start_pos: int) -> torch.Tensor:
        self.forward_calls += 1
        bsz, seqlen = tokens.shape
        logits = torch.zeros(bsz, seqlen, self.vocab_size, device=tokens.device)
        # Put high logit on token (t + 1) at position t so autoregressive shift is verifiable
        for b in range(bsz):
            for t in range(seqlen):
                logits[b, t, (int(tokens[b, t]) + 1) % self.vocab_size] = 10.0
        return logits


def test_generate_skips_forward_when_no_generation_and_no_logprobs():
    model = _DummyModel()
    llama = Llama(model, _DummyTokenizer())
    out_tokens, out_logprobs = llama.generate(
        prompt_tokens=[[1, 3, 4]],
        max_gen_len=0,
        logprobs=False,
        echo=True,
    )
    assert out_tokens == [[1, 3, 4]]
    assert out_logprobs is None
    assert model.forward_calls == 0


def test_generate_full_prompt_logprobs_uses_autoregressive_shift():
    model = _DummyModel()
    llama = Llama(model, _DummyTokenizer())
    # Prompt [1, 2, 3]: model assigns high logit to token (t+1) at each position,
    # so tokens 2 (after 1) and 3 (after 2) should have near-zero logprob (~ -0.0003).
    out_tokens, out_logprobs = llama.generate(
        prompt_tokens=[[1, 3, 4]],
        max_gen_len=0,
        logprobs=True,
        echo=True,
    )
    assert out_tokens == [[1, 3, 4]]
    assert out_logprobs is not None
    assert len(out_logprobs[0]) == 3
    assert out_logprobs[0][0] == 0.0
    # Token 3 follows 1 (expected 2, not 3), token 4 follows 3 (expected 4 -> high prob)
    assert out_logprobs[0][2] > -0.01
    assert out_logprobs[0][1] < -5.0
    assert math.isfinite(out_logprobs[0][1])
