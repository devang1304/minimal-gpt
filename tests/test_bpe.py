"""
Tests for the from-scratch BPE tokenizer.

The strongest test here is TestAgainstTiktoken: given GPT-2's own merge table,
our encode() must reproduce tiktoken's output token-for-token on arbitrary text,
including unicode, emoji, source code, contractions and whitespace runs. Anyone
can write a tokenizer that round-trips its own output; matching a reference
implementation exactly is what actually demonstrates the algorithm is right.

Note what that test does and does not prove. It validates our merge-application
algorithm and regex pre-tokenizer against the reference. It does not validate our
`train()`, since GPT-2's merges were learned on WebText and cannot be reproduced
from Shakespeare -- training is covered separately by known-answer and property
tests below.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tokenizer import BPETokenizer  # noqa: E402

CORPUS = (
    "To be, or not to be, that is the question: Whether 'tis nobler in the mind "
    "to suffer the slings and arrows of outrageous fortune, or to take arms "
    "against a sea of troubles and by opposing end them. To die, to sleep; "
    "to sleep, perchance to dream. There's the rub, for in that sleep of death "
    "what dreams may come when we have shuffled off this mortal coil."
)

SAMPLES = [
    "hello world",
    "The quick brown fox jumps over the lazy dog.",
    "ROMEO:\nBut soft, what light through yonder window breaks?",
    "def train(model, data):\n    return model(data)  # comment",
    "Numbers 1234567 and unicode: café, naïve, 日本語, \U0001f680",
    "   leading and trailing whitespace   \n\n\ttabs",
    "it's don't we've I'll they're",
    "Supercalifragilisticexpialidocious antidisestablishmentarianism",
    "",
    "a",
    "\n\n\n",
]


# ============================================================================
# TRAINING
# ============================================================================

class TestTrain:
    def test_vocab_size_accounting(self):
        tok = BPETokenizer()
        tok.train(CORPUS, vocab_size=300)
        assert tok.vocab_size == 300
        assert len(tok.merges) == 300 - 256

    def test_rejects_vocab_below_byte_alphabet(self):
        """Fewer than 256 ids cannot represent every byte."""
        with pytest.raises(AssertionError):
            BPETokenizer().train(CORPUS, vocab_size=100)

    def test_merges_build_on_earlier_merges(self):
        """Every merged pair must reference ids that already exist."""
        tok = BPETokenizer()
        tok.train(CORPUS, vocab_size=320)
        for (a, b), new_id in tok.merges.items():
            assert a < new_id and b < new_id
            assert tok.vocab[new_id] == tok.vocab[a] + tok.vocab[b]

    def test_known_answer_first_merge(self):
        """The single most frequent adjacent pair must be merged first.

        In "aaabdaaabac" the pair 'aa' occurs 4 times, more than any other, so
        the first learned merge is unambiguous regardless of tie-breaking.
        """
        tok = BPETokenizer(pattern=r'.+')      # one chunk, no pre-splitting
        tok.train("aaabdaaabac", vocab_size=257)
        assert tok.merges == {(ord('a'), ord('a')): 256}
        assert tok.vocab[256] == b'aa'

    def test_training_is_deterministic(self):
        a, b = BPETokenizer(), BPETokenizer()
        a.train(CORPUS, vocab_size=310)
        b.train(CORPUS, vocab_size=310)
        assert a.merges == b.merges
        assert a.encode(CORPUS) == b.encode(CORPUS)

    def test_stops_early_when_corpus_exhausted(self):
        """Asking for more merges than the corpus supports must not crash."""
        tok = BPETokenizer()
        tok.train("ab", vocab_size=400)
        assert tok.vocab_size < 400

    def test_larger_vocab_compresses_more(self):
        lengths = []
        for size in (256, 300, 400, 500):
            tok = BPETokenizer()
            tok.train(CORPUS, vocab_size=size)
            lengths.append(len(tok.encode(CORPUS)))
        assert all(a >= b for a, b in zip(lengths, lengths[1:])), lengths
        assert lengths[-1] < lengths[0], "merging must shorten the sequence"

    def test_beats_character_level_on_compression(self):
        """The entire point of BPE: more text per token than one char per token."""
        tok = BPETokenizer()
        tok.train(CORPUS, vocab_size=500)
        chars_per_token = len(CORPUS) / len(tok.encode(CORPUS))
        assert chars_per_token > 2.0, chars_per_token


# ============================================================================
# ROUND-TRIP
# ============================================================================

class TestRoundTrip:
    @staticmethod
    @pytest.fixture(scope='class')
    def tok():
        t = BPETokenizer()
        t.train(CORPUS, vocab_size=400)
        return t

    @pytest.mark.parametrize('text', SAMPLES)
    def test_roundtrip_exact(self, tok, text):
        assert tok.decode(tok.encode(text)) == text

    def test_handles_bytes_never_seen_in_training(self, tok):
        """Byte-level BPE can represent any input, so there is no <unk> case.

        This is the property that makes CharacterTokenizer's KeyError impossible
        here -- worth contrasting, since the two classes deliberately differ.
        """
        unseen = "京都 \U0001f9ea þßæ \x00\x01"
        assert tok.decode(tok.encode(unseen)) == unseen

    def test_ids_are_native_ints_in_range(self, tok):
        ids = tok.encode(CORPUS)
        assert all(isinstance(i, int) for i in ids)
        assert all(0 <= i < tok.vocab_size for i in ids)


# ============================================================================
# PERSISTENCE
# ============================================================================

def test_save_load_reproduces_encoding(tmp_path):
    original = BPETokenizer()
    original.train(CORPUS, vocab_size=400)
    path = tmp_path / 'bpe.pkl'
    original.save(str(path))

    restored = BPETokenizer()
    restored.load(str(path))
    assert restored.merges == original.merges
    assert restored.vocab == original.vocab
    assert restored.vocab_size == original.vocab_size
    assert restored.encode(CORPUS) == original.encode(CORPUS)


# ============================================================================
# THE ORACLE: EXACT EQUIVALENCE WITH TIKTOKEN
# ============================================================================

def _recover_merges(ranks: dict) -> dict:
    """Rebuild pair-merges from tiktoken's flat {bytes: rank} table.

    tiktoken stores the final vocabulary, not the merge list. For each multi-byte
    token we replay BPE within it using only merges cheaper than its own rank; the
    two parts left standing are the pair whose fusion created it.
    """
    merges = {}
    for token, rank in ranks.items():
        if len(token) == 1:
            continue
        parts = [bytes([b]) for b in token]
        while len(parts) > 2:
            best_i, best_r = None, None
            for i in range(len(parts) - 1):
                r = ranks.get(parts[i] + parts[i + 1])
                if r is not None and (best_r is None or r < best_r):
                    best_i, best_r = i, r
            if best_r is None or best_r >= rank:
                break
            parts = parts[:best_i] + [parts[best_i] + parts[best_i + 1]] + parts[best_i + 2:]
        if len(parts) == 2:
            merges[(ranks[parts[0]], ranks[parts[1]])] = rank
    return merges


class TestAgainstTiktoken:
    """Load GPT-2's merge table into our class; output must match exactly."""

    @staticmethod
    @pytest.fixture(scope='class')
    def pair():
        tiktoken = pytest.importorskip('tiktoken')
        enc = tiktoken.get_encoding('gpt2')
        ranks = enc._mergeable_ranks

        tok = BPETokenizer()                       # keeps the GPT-2 regex default
        tok.merges = _recover_merges(ranks)
        # GPT-2 numbers its 256 byte tokens in a non-identity order, so adopt its
        # base alphabet. The merge algorithm itself is untouched.
        tok.vocab = {rank: t for t, rank in ranks.items() if len(t) == 1}
        tok.byte_ids = {b: ranks[bytes([b])] for b in range(256)}
        for (a, b), new_id in sorted(tok.merges.items(), key=lambda kv: kv[1]):
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
        tok.vocab_size = len(tok.vocab)
        return tok, enc

    def test_merge_table_recovered_completely(self, pair):
        tok, enc = pair
        # 50257 GPT-2 tokens = 256 bytes + 50000 merges + 1 <|endoftext|>
        assert len(tok.merges) == 50000
        assert tok.vocab_size == 50256

    @pytest.mark.parametrize('text', [s for s in SAMPLES if s])
    def test_matches_tiktoken_exactly(self, pair, text):
        tok, enc = pair
        assert tok.encode(text) == enc.encode(text)

    def test_matches_tiktoken_on_real_corpus(self, pair):
        """Thousands of tokens, not a handful of hand-picked strings."""
        tok, enc = pair
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'data', 'shakespeare', 'input.txt')
        if not os.path.exists(path):
            pytest.skip('run data/shakespeare/prepare.py first')
        with open(path, encoding='utf-8') as f:
            text = f.read()[:20000]
        mine, theirs = tok.encode(text), enc.encode(text)
        assert len(mine) == len(theirs)
        assert mine == theirs

    def test_decode_matches_tiktoken(self, pair):
        tok, enc = pair
        ids = enc.encode(CORPUS)
        assert tok.decode(ids) == enc.decode(ids)

    def test_survives_save_load_round_trip(self, pair, tmp_path):
        """save()/load() must preserve the non-identity base alphabet.

        byte_ids was previously not persisted, so a reloaded GPT-2-compatible
        tokenizer silently reverted to identity byte ids: every learned merge
        missed, encode() returned raw bytes, and decode() of previously-encoded
        ids produced plausible-looking garbage without raising.
        """
        tok, enc = pair
        path = tmp_path / 'gpt2_bpe.pkl'
        tok.save(str(path))

        restored = BPETokenizer()
        restored.load(str(path))
        assert restored.byte_ids == tok.byte_ids
        assert restored.vocab == tok.vocab
        assert restored.encode(CORPUS) == tok.encode(CORPUS)
        # Still matches the oracle, and still decodes the ORIGINAL ids correctly
        assert restored.encode(CORPUS) == enc.encode(CORPUS)
        assert restored.decode(tok.encode(CORPUS)) == CORPUS


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
