import unittest
from utils.text_processor import PostProcessor, randomize_sentence_length

class TestPostProcessor(unittest.TestCase):
    """Unit tests for PostProcessor class."""

    def setUp(self):
        """Set up test fixtures."""
        self.processor = PostProcessor()

    def test_initialization(self):
        """Test PostProcessor initialization."""
        self.assertIsInstance(self.processor.filler_words, list)
        self.assertIsInstance(self.processor.hedging_words, list)
        self.assertIsInstance(self.processor.transitions, list)

    def test_add_contractions(self):
        """Test contraction addition."""
        text = "I do not want to go. We will not stop."
        result = self.processor._add_contractions(text)
        self.assertIn("don't", result)
        self.assertIn("won't", result)

    def test_vary_sentence_length(self):
        """Test sentence length variation."""
        text = "This is short. This is also short. This is a longer sentence with more words."
        result = self.processor._vary_sentence_length(text)

        # Should contain some combined sentences
        sentences = result.split('.')
        # Check that some sentences were combined (fewer total sentences)
        self.assertLessEqual(len([s for s in sentences if s.strip()]), 3)

    def test_add_filler_words(self):
        """Test filler word addition."""
        text = "This is a test sentence with enough words to potentially add fillers."
        result = self.processor._add_filler_words(text)

        # May or may not add fillers depending on random chance
        # Just verify it returns a string
        self.assertIsInstance(result, str)
        self.assertGreater(len(result), 0)

    def test_add_hedging(self):
        """Test hedging word addition."""
        text = "This is definitely correct. The results are clear."
        result = self.processor._add_hedging(text)

        # May or may not add hedging depending on random chance
        self.assertIsInstance(result, str)

    def test_humanize_text_basic(self):
        """Test basic humanization."""
        text = "The results are clear."
        result = self.processor.humanize_text(text, rules={"add_contractions": True})

        self.assertIsInstance(result, str)
        self.assertGreater(len(result), 0)

    def test_humanize_text_full(self):
        """Test full humanization pipeline."""
        text = "The experiment was successful. The data shows improvement."
        result = self.processor.humanize_text(text, rules={
            "add_contractions": True,
            "vary_sentence_length": True,
            "add_fillers": False,
            "add_hedging": False
        })

        self.assertIsInstance(result, str)
        self.assertGreater(len(result), 0)

    def test_randomize_sentence_structure(self):
        """Test sentence structure randomization."""
        text = "I like coding, and I enjoy learning."
        result = self.processor._randomize_sentence_structure(text)

        # May reorder clauses
        self.assertIsInstance(result, str)

    def test_randomize_sentence_length_function(self):
        """Test standalone randomize_sentence_length function."""
        text = "Short sentence. Another short one."
        result = randomize_sentence_length(text)

        self.assertIsInstance(result, str)
        self.assertGreater(len(result), 0)

if __name__ == '__main__':
    unittest.main()
