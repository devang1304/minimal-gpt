"""
Minimal GPT Tokenizer
=====================

Text is not numbers, so step one of any language model is a bijection between
characters and integers. That is the whole job.

Character-level tokenization is the honest starting point: a 65-entry mapping you
can print in full and verify by eye. Its cost is sequence length -- one token per
character means the context window covers very little text. Real models use
subword (BPE) tokenization to trade vocabulary size against sequence length; see
BPETokenizer, added once the character path is proven.
"""

import pickle


class CharacterTokenizer:
    """
    Character-level tokenizer.

    Usage:
        tokenizer = CharacterTokenizer()
        tokenizer.build_vocab("hello world")  # Build from text
        ids = tokenizer.encode("hello")       # [3, 2, 4, 4, 5]
        text = tokenizer.decode(ids)          # "hello"

    The vocabulary is sorted, so ids depend only on the set of characters present
    and never on their order of appearance. That matters: train.bin, meta.pkl and
    every checkpoint share this mapping, and a reshuffled vocab silently corrupts
    all three.
    """

    def __init__(self):
        """Initialize an empty tokenizer."""
        self.stoi = {}
        self.itos = {}
        self.vocab_size = 0

    def build_vocab(self, text: str) -> None:
        """
        Build vocabulary from text.

        Args:
            text: Training text to extract characters from
        """
        chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)

    def encode(self, text: str) -> list:
        """
        Encode text to list of integers.

        Args:
            text: String to encode

        Returns:
            List of integers (token IDs)

        Raises:
            KeyError: If text contains a character absent from the vocabulary.
                Deliberate -- a silent <unk> fallback would let corrupt data reach
                training and surface much later as an inexplicable loss plateau.
        """
        return [self.stoi[c] for c in text]

    def decode(self, ids: list) -> str:
        """
        Decode list of integers back to text.

        Args:
            ids: List of token IDs

        Returns:
            Decoded string
        """
        return ''.join(self.itos[i] for i in ids)

    def save(self, path: str) -> None:
        """Save stoi/itos/vocab_size so sampling reuses the exact training vocab."""
        with open(path, 'wb') as f:
            pickle.dump({'stoi': self.stoi, 'itos': self.itos,
                         'vocab_size': self.vocab_size}, f)

    def load(self, path: str) -> None:
        """Load a vocabulary saved by save()."""
        with open(path, 'rb') as f:
            meta = pickle.load(f)
        self.stoi = meta['stoi']
        self.itos = meta['itos']
        self.vocab_size = meta['vocab_size']


class BPETokenizer:
    """
    Byte-Pair Encoding, implemented from scratch.

    Character-level tokenization wastes context: one token per character means a
    256-token window holds four lines of text. Word-level tokenization has the
    opposite problem -- an unbounded vocabulary that still fails on any word it
    never saw. BPE splits the difference and is what every real GPT uses.

    The algorithm is three lines of idea:
      1. start from raw bytes, so every possible input is representable (256 ids,
         no <unk> token can ever be needed)
      2. find the most frequent adjacent pair and fuse it into one new id
      3. repeat until the vocabulary is the requested size

    Frequent sequences ("the", " and", "ing") become single tokens; rare ones stay
    split into pieces. Nothing is hand-specified -- the vocabulary is learned from
    the corpus, which is why the same code works for English, code, or Japanese.

    Text is pre-split on a regex before merging, exactly as GPT-2 does. Without it
    merges leak across word and punctuation boundaries and " dog", " dog." and
    " dog!" all become distinct unrelated tokens.

        tok = BPETokenizer()
        tok.train(text, vocab_size=512)
        tok.decode(tok.encode("hello world")) == "hello world"
    """

    # GPT-2's pattern: contractions, then letter runs, digit runs, punctuation
    # runs, and whitespace, each optionally keeping one leading space.
    GPT2_PATTERN = (r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+"""
                    r"""| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

    def __init__(self, pattern: str = None):
        import regex  # a tiktoken dependency; stdlib re lacks \p{L}
        self._re = regex.compile(pattern or self.GPT2_PATTERN)
        self.merges = {}                                  # (int, int) -> new id
        self.vocab = {i: bytes([i]) for i in range(256)}   # id -> bytes
        # Which id each raw byte starts as. Identity here, but the ordering of the
        # base alphabet is a convention rather than part of the algorithm -- GPT-2
        # numbers its 256 byte tokens in a different order. Overriding this plus
        # `merges` and `vocab` makes this class reproduce any byte-level BPE, which
        # is how tests/test_bpe.py checks it against tiktoken token-for-token.
        self.byte_ids = {i: i for i in range(256)}
        self.vocab_size = 256

    def _to_ids(self, chunk: str) -> list:
        """UTF-8 encode one chunk and map each byte to its starting token id."""
        return [self.byte_ids[b] for b in chunk.encode('utf-8')]

    @staticmethod
    def _count_pairs(ids: list, counts: dict) -> dict:
        """Tally adjacent pairs, accumulating into `counts` across chunks."""
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    @staticmethod
    def _merge(ids: list, pair: tuple, new_id: int) -> list:
        """Replace every non-overlapping occurrence of `pair` with `new_id`."""
        out, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """
        Learn `vocab_size - 256` merges from `text`, greedily most-frequent-first.

        Args:
            text: Training corpus
            vocab_size: Target vocabulary, must be >= 256 (the byte alphabet)
            verbose: Print each merge as it is learned
        """
        assert vocab_size >= 256, "vocab_size must leave room for all 256 bytes"
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        # Reset the base alphabet alongside the vocabulary. Training learns merges
        # over identity byte ids, so leaving a borrowed non-identity mapping in
        # place (as load() may have installed) would desynchronise the two and
        # make decode(encode(x)) != x.
        self.byte_ids = {i: i for i in range(256)}
        # Merges never cross chunk boundaries, so keep chunks separate throughout
        chunks = [self._to_ids(c) for c in self._re.findall(text)]

        for i in range(vocab_size - 256):
            counts = {}
            for chunk in chunks:
                self._count_pairs(chunk, counts)
            if not counts:
                break  # corpus fully merged; vocabulary stays smaller than asked
            pair = max(counts, key=counts.get)
            new_id = 256 + i
            chunks = [self._merge(c, pair, new_id) for c in chunks]
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            if verbose:
                print(f"merge {new_id}: {pair} -> {self.vocab[new_id]!r} "
                      f"({counts[pair]} occurrences)")

        self.vocab_size = len(self.vocab)

    def _encode_chunk(self, ids: list) -> list:
        """Apply learned merges to one chunk, earliest-learned merge first.

        Merge order is the whole ballgame: merges must be replayed in the order
        they were learned, because later merges are defined in terms of earlier
        ones. Applying the most frequent applicable merge instead would produce
        ids whose vocabulary entries never existed.
        """
        while len(ids) >= 2:
            counts = self._count_pairs(ids, {})
            # Lowest merge id == learned earliest. inf for pairs never merged.
            pair = min(counts, key=lambda p: self.merges.get(p, float('inf')))
            if pair not in self.merges:
                break  # nothing left that this tokenizer knows how to merge
            ids = self._merge(ids, pair, self.merges[pair])
        return ids

    def encode(self, text: str) -> list:
        """Encode text to token ids. Never raises: every byte has an id."""
        ids = []
        for chunk in self._re.findall(text):
            ids.extend(self._encode_chunk(self._to_ids(chunk)))
        return ids

    def decode(self, ids: list) -> str:
        """
        Decode token ids back to text.

        errors='replace' because an arbitrary id sequence can split a multi-byte
        UTF-8 character. Round-tripping real encode() output is always exact.
        """
        return b''.join(self.vocab[i] for i in ids).decode('utf-8', errors='replace')

    def save(self, path: str) -> None:
        """Persist merges and the base alphabet; the vocabulary derives from them.

        byte_ids must be saved too. It is the identity for any tokenizer built by
        train(), but a GPT-2-compatible one renumbers the 256 byte tokens, and
        silently reloading that as the identity makes every learned merge miss --
        encode() then returns raw bytes and decode() returns plausible-looking
        garbage without raising.
        """
        with open(path, 'wb') as f:
            pickle.dump({'merges': self.merges, 'pattern': self._re.pattern,
                         'byte_ids': self.byte_ids}, f)

    def load(self, path: str) -> None:
        """Rebuild merges, base alphabet and vocabulary from a save() file."""
        import regex
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self._re = regex.compile(data['pattern'])
        self.merges = data['merges']
        self.byte_ids = data.get('byte_ids', {i: i for i in range(256)})
        # Base ids may be renumbered, so seed the vocabulary from byte_ids rather
        # than assuming id == byte value.
        self.vocab = {token_id: bytes([b]) for b, token_id in self.byte_ids.items()}
        # Merge ids ascend, so replaying in id order guarantees both halves exist
        for (a, b), new_id in sorted(self.merges.items(), key=lambda kv: kv[1]):
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
        self.vocab_size = len(self.vocab)


# ============================================================================
# TESTS - Run these to verify your implementation
# ============================================================================

def test_tokenizer():
    """Test your tokenizer implementation."""
    tokenizer = CharacterTokenizer()

    # Test 1: Build vocabulary
    text = "hello world"
    tokenizer.build_vocab(text)
    print(f"Vocab size: {tokenizer.vocab_size}")
    print(f"Characters: {list(tokenizer.stoi.keys())}")
    assert tokenizer.vocab_size == 8, f"Expected 8 unique chars, got {tokenizer.vocab_size}"

    # Test 2: Encode
    encoded = tokenizer.encode("hello")
    print(f"Encoded 'hello': {encoded}")
    assert len(encoded) == 5, "Encoded length should be 5"

    # Test 3: Decode
    decoded = tokenizer.decode(encoded)
    print(f"Decoded back: '{decoded}'")
    assert decoded == "hello", f"Roundtrip failed: got '{decoded}'"

    # Test 4: Roundtrip for full text
    encoded_full = tokenizer.encode(text)
    decoded_full = tokenizer.decode(encoded_full)
    assert decoded_full == text, "Full roundtrip failed"

    print("✅ All tokenizer tests passed!")


if __name__ == "__main__":
    test_tokenizer()
