from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import sentencepiece
import torch

sys.path.insert(0, str(Path("app").resolve()))
from llama.model import RMSNorm, apply_rotary_emb, precompute_freqs_cis
from llama.tokenizer import Tokenizer


with TemporaryDirectory() as folder:
    prefix = str(Path(folder, "tiny"))
    sentencepiece.SentencePieceTrainer.train(
        sentence_iterator=iter(["tiny sample", "hello world", "hello sample"]),
        model_prefix=prefix, vocab_size=32, hard_vocab_limit=False,
        num_threads=1, minloglevel=2,
    )
    tokenizer = Tokenizer(prefix + ".model")
    ids = tokenizer.encode("hello world", bos=True, eos=True)
    assert ids[0] == tokenizer.bos_id and ids[-1] == tokenizer.eos_id
    assert tokenizer.decode(ids[1:-1]) == "hello world"

with torch.inference_mode():
    data = torch.arange(24, dtype=torch.float32).reshape(1, 3, 2, 4)
    normalized = RMSNorm(4)(data)
    q, k = apply_rotary_emb(normalized, normalized, precompute_freqs_cis(4, 3))
    torch.testing.assert_close(q, k)
    torch.testing.assert_close(q.norm(dim=-1), normalized.norm(dim=-1))
