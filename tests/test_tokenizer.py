"""
Unit tests for the Tokenizer.
Run: pytest tests/test_tokenizer.py -v
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from tokenizer import CharacterTokenizer


class TestCharacterTokenizer:
    """Tests for CharacterTokenizer."""
    
    def test_build_vocab(self):
        """Test vocabulary building."""
        tokenizer = CharacterTokenizer()
        tokenizer.build_vocab("hello world")
        
        # Should have 8 unique characters: ' ', 'd', 'e', 'h', 'l', 'o', 'r', 'w'
        assert tokenizer.vocab_size == 8
        assert len(tokenizer.stoi) == 8
        assert len(tokenizer.itos) == 8
    
    def test_encode(self):
        """Test encoding text to token IDs."""
        tokenizer = CharacterTokenizer()
        tokenizer.build_vocab("hello")
        
        encoded = tokenizer.encode("hello")
        assert len(encoded) == 5
        assert all(isinstance(i, int) for i in encoded)
    
    def test_decode(self):
        """Test decoding token IDs back to text."""
        tokenizer = CharacterTokenizer()
        tokenizer.build_vocab("hello")
        
        encoded = tokenizer.encode("hello")
        decoded = tokenizer.decode(encoded)
        assert decoded == "hello"
    
    def test_roundtrip(self):
        """Test that encode -> decode returns original text."""
        tokenizer = CharacterTokenizer()
        text = "To be, or not to be, that is the question."
        tokenizer.build_vocab(text)
        
        encoded = tokenizer.encode(text)
        decoded = tokenizer.decode(encoded)
        assert decoded == text
    
    def test_empty_string(self):
        """Test handling of empty string."""
        tokenizer = CharacterTokenizer()
        tokenizer.build_vocab("abc")
        
        encoded = tokenizer.encode("")
        assert encoded == []
        decoded = tokenizer.decode([])
        assert decoded == ""
    
    def test_unknown_character_raises(self):
        """Test that encoding unknown chars raises error."""
        tokenizer = CharacterTokenizer()
        tokenizer.build_vocab("abc")
        
        with pytest.raises(KeyError):
            tokenizer.encode("xyz")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
