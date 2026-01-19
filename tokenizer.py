"""
Minimal GPT Tokenizer
=====================

Your first task: Implement a character-level tokenizer.

A tokenizer converts text (strings) to sequences of integers and back.
For simplicity, we use character-level tokenization (each character = one token).

What you need to implement:
1. Build vocabulary from training text (all unique characters)
2. Create mappings: character -> integer (stoi) and integer -> character (itos)
3. Encode function: string -> list of integers
4. Decode function: list of integers -> string

Reference: Look at nanoGPT's data/shakespeare_char/prepare.py for inspiration.
"""


class CharacterTokenizer:
    """
    Character-level tokenizer.
    
    Usage:
        tokenizer = CharacterTokenizer()
        tokenizer.build_vocab("hello world")  # Build from text
        ids = tokenizer.encode("hello")       # [7, 4, 11, 11, 14]
        text = tokenizer.decode(ids)          # "hello"
    """
    
    def __init__(self):
        """
        Initialize the tokenizer.
        
        TODO: Create empty dictionaries for:
        - self.stoi: dict mapping string (char) to integer
        - self.itos: dict mapping integer to string (char)
        - self.vocab_size: int, size of vocabulary
        """
        self.stoi = {}
        self.itos = {}
        self.vocab_size = 0
    
    def build_vocab(self, text: str) -> None:
        """
        Build vocabulary from text.
        
        Args:
            text: Training text to extract characters from
        
        TODO:
        1. Get all unique characters from text
        2. Sort them (for reproducibility)
        3. Create stoi mapping: {char: index} for each char
        4. Create itos mapping: {index: char} (reverse of stoi)
        5. Set vocab_size
        
        Hint: chars = sorted(list(set(text)))
        """
        # YOUR CODE HERE
        raise NotImplementedError("Implement build_vocab")
    
    def encode(self, text: str) -> list:
        """
        Encode text to list of integers.
        
        Args:
            text: String to encode
            
        Returns:
            List of integers (token IDs)
        
        TODO: Use self.stoi to convert each character to its ID
        
        Hint: return [self.stoi[c] for c in text]
        """
        # YOUR CODE HERE
        raise NotImplementedError("Implement encode")
    
    def decode(self, ids: list) -> str:
        """
        Decode list of integers back to text.
        
        Args:
            ids: List of token IDs
            
        Returns:
            Decoded string
        
        TODO: Use self.itos to convert each ID back to character
        
        Hint: return ''.join([self.itos[i] for i in ids])
        """
        # YOUR CODE HERE
        raise NotImplementedError("Implement decode")
    
    def save(self, path: str) -> None:
        """
        Save tokenizer to file (optional, for later use).
        
        TODO: Save stoi, itos, vocab_size to a pickle file
        """
        # YOUR CODE HERE (optional)
        pass
    
    def load(self, path: str) -> None:
        """
        Load tokenizer from file (optional).
        
        TODO: Load stoi, itos, vocab_size from pickle file
        """
        # YOUR CODE HERE (optional)
        pass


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
