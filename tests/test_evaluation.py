import unittest
import tempfile
import os
import json
from unittest.mock import Mock, patch
from scripts.evaluate import TextEvaluator

class TestTextEvaluator(unittest.TestCase):
    """Unit tests for TextEvaluator class."""

    def setUp(self):
        """Set up test fixtures."""
        self.evaluator = TextEvaluator()

    @patch('scripts.evaluate.AutoModelForCausalLM')
    @patch('scripts.evaluate.AutoTokenizer')
    def test_load_model_full(self, mock_tokenizer, mock_model):
        """Test loading full model."""
        mock_model.from_pretrained.return_value = Mock()
        mock_tokenizer.from_pretrained.return_value = Mock()

        with tempfile.TemporaryDirectory() as temp_dir:
            self.evaluator.load_model(temp_dir)

        mock_model.from_pretrained.assert_called_once()
        mock_tokenizer.from_pretrained.assert_called_once()

    def test_calculate_perplexity(self):
        """Test perplexity calculation."""
        # Mock model and tokenizer
        mock_model = Mock()
        mock_tokenizer = Mock()
        mock_tokenizer.return_value = {"input_ids": [[1, 2, 3]]}
        mock_tokenizer.pad_token = "<pad>"
        mock_tokenizer.eos_token_id = 2

        # Mock model output
        mock_output = Mock()
        mock_output.loss.item.return_value = 0.5
        mock_model.return_value = mock_output

        self.evaluator.model = mock_model
        self.evaluator.tokenizer = mock_tokenizer

        test_texts = ["Test text"]
        perplexity = self.evaluator.calculate_perplexity(test_texts)

        self.assertIsInstance(perplexity, float)
        self.assertGreater(perplexity, 0)

    def test_style_consistency_check(self):
        """Test style consistency checking."""
        model_outputs = ["AI generated text one", "AI generated text two"]
        human_corpus = ["Human written text one", "Human written text two"]

        metrics = self.evaluator.style_consistency_check(model_outputs, human_corpus)

        required_keys = ["model_internal_similarity", "human_internal_similarity",
                        "model_human_similarity", "style_consistency_score"]

        for key in required_keys:
            self.assertIn(key, metrics)
            self.assertIsInstance(metrics[key], float)
            self.assertGreaterEqual(metrics[key], 0)
            self.assertLessEqual(metrics[key], 1)

    def test_evaluate_humanization_quality(self):
        """Test humanization quality evaluation."""
        ai_texts = ["AI text one", "AI text two"]
        humanized_texts = ["Humanized version one", "Humanized version two"]
        human_corpus = ["Human corpus text"]

        results = self.evaluator.evaluate_humanization_quality(
            ai_texts, humanized_texts, human_corpus
        )

        required_keys = ["perplexity", "length_preservation", "quality_issues"]
        for key in required_keys:
            self.assertIn(key, results)

        self.assertIsInstance(results["quality_issues"], list)

    def test_run_full_evaluation(self):
        """Test full evaluation pipeline."""
        # Create temporary test files
        test_pairs = [
            {"input": "AI input text", "output": "Humanized output text"},
            {"input": "Another AI text", "output": "Another humanized text"}
        ]

        human_corpus = ["Human written text one", "Human written text two"]

        with tempfile.TemporaryDirectory() as temp_dir:
            test_file = os.path.join(temp_dir, "test.jsonl")
            corpus_file = os.path.join(temp_dir, "corpus.txt")

            # Write test data
            with open(test_file, 'w') as f:
                for pair in test_pairs:
                    json.dump(pair, f)
                    f.write('\n')

            with open(corpus_file, 'w') as f:
                for text in human_corpus:
                    f.write(text + '\n')

            # Mock the perplexity calculation
            with patch.object(self.evaluator, 'calculate_perplexity', return_value=15.0):
                results = self.evaluator.run_full_evaluation(test_file, corpus_file)

        required_keys = ["perplexity", "length_preservation", "quality_issues"]
        for key in required_keys:
            self.assertIn(key, results)

if __name__ == '__main__':
    unittest.main()
