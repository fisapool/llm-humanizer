import unittest
import os
import json
import tempfile
from unittest.mock import patch, MagicMock
from data.dataset_generator import DatasetBuilder
from data.dataset_downloader import DatasetDownloader

class TestDatasetBuilder(unittest.TestCase):
    """Unit tests for DatasetBuilder class."""

    def setUp(self):
        """Set up test fixtures."""
        self.api_key = os.getenv("OPENAI_API_KEY", "test-key")
        self.builder = DatasetBuilder(self.api_key)

    def test_initialization(self):
        """Test DatasetBuilder initialization."""
        self.assertIsNotNone(self.builder.client)
        self.assertEqual(self.builder.model, "gpt-4")

    def test_save_and_load_dataset(self):
        """Test saving and loading dataset."""
        test_pairs = [
            {"input": "AI text 1", "output": "Human text 1"},
            {"input": "AI text 2", "output": "Human text 2"}
        ]

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            temp_file = f.name

        try:
            # Save dataset
            self.builder._save_dataset(test_pairs, temp_file)

            # Load dataset
            loaded_pairs = self.builder.load_dataset(temp_file)

            # Verify
            self.assertEqual(len(loaded_pairs), 2)
            self.assertEqual(loaded_pairs[0]["input"], "AI text 1")
            self.assertEqual(loaded_pairs[1]["output"], "Human text 2")

        finally:
            os.unlink(temp_file)

    def test_validate_dataset(self):
        """Test dataset validation."""
        # Good dataset
        good_pairs = [
            {"input": "This is a longer AI text for testing with enough words", "output": "This is a human version of the text with enough words"},
            {"input": "Another AI text with sufficient length for validation", "output": "Another human text with sufficient length for validation"}
        ]

        stats = self.builder.validate_dataset(good_pairs)
        self.assertEqual(stats["total_pairs"], 2)
        self.assertGreater(stats["avg_input_length"], 3)
        self.assertEqual(len(stats["quality_issues"]), 0)

        # Bad dataset with issues
        bad_pairs = [
            {"input": "AI", "output": "Human"},  # Too short
            {"input": "Same text", "output": "Same text"}  # Identical
        ]

        stats = self.builder.validate_dataset(bad_pairs)
        self.assertGreater(len(stats["quality_issues"]), 0)

    def test_augment_dataset_noise_injection(self):
        """Test noise injection augmentation."""
        original_pairs = [
            {"input": "This is a longer AI text that should be processed", "output": "This is a longer human text that should be processed"}
        ]

        augmented = self.builder._noise_injection(original_pairs)
        self.assertEqual(len(augmented), 1)
        # The text should be processed (may or may not change depending on rules applied)
        # Just verify the structure is correct
        self.assertIn("output", augmented[0])
        self.assertIn("input", augmented[0])

    @patch('data.dataset_downloader.kaggle.api')
    def test_dataset_downloader_kaggle(self, mock_kaggle_api):
        """Test Kaggle dataset downloading."""
        mock_kaggle_api.authenticate.return_value = None
        mock_kaggle_api.dataset_download_files.return_value = None

        downloader = DatasetDownloader("test_user", "test_key")
        result = downloader.download_kaggle_dataset("test/dataset", "./test")

        self.assertIsInstance(result, str)
        mock_kaggle_api.dataset_download_files.assert_called_once()

    @patch('data.dataset_downloader.requests.get')
    def test_dataset_downloader_research(self, mock_get):
        """Test research dataset downloading."""
        mock_response = MagicMock()
        mock_response.iter_content.return_value = [b'test data']
        mock_response.headers = {'content-length': '9'}
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        downloader = DatasetDownloader()
        result = downloader.download_research_dataset("http://example.com/data.txt", "./test")

        self.assertIsInstance(result, str)
        mock_get.assert_called_once()

    def test_preprocess_csv_to_pairs(self):
        """Test CSV preprocessing."""
        import pandas as pd

        # Create test CSV content with longer texts
        csv_content = "input_col,output_col\nThis is AI text 1 with enough words,This is Human text 1 with enough words\nThis is AI text 2 with enough words,This is Human text 2 with enough words\n"

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write(csv_content)
            temp_file = f.name

        try:
            pairs = self.builder.preprocess_csv_to_pairs(temp_file, ["input_col", "output_col"])

            self.assertEqual(len(pairs), 2)
            self.assertEqual(pairs[0]["input"], "This is AI text 1 with enough words")
            self.assertEqual(pairs[1]["output"], "This is Human text 2 with enough words")

        finally:
            os.unlink(temp_file)

    def test_preprocess_text_to_pairs(self):
        """Test text file preprocessing."""
        text_content = """This is AI paragraph 1 with enough words to pass filtering and validation requirements.

This is Human paragraph 1 with enough words to pass filtering and validation requirements.

This is AI paragraph 2 with enough words to pass filtering and validation requirements.

This is Human paragraph 2 with enough words to pass filtering and validation requirements."""

        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(text_content)
            temp_file = f.name

        try:
            pairs = self.builder.preprocess_text_to_pairs(temp_file, "sentence_pairs")

            self.assertGreater(len(pairs), 0)
            for pair in pairs:
                self.assertIn("input", pair)
                self.assertIn("output", pair)

        finally:
            os.unlink(temp_file)

    @patch.object(DatasetDownloader, 'download_kaggle_dataset')
    @patch.object(DatasetDownloader, 'download_research_dataset')
    def test_load_external_datasets(self, mock_research_download, mock_kaggle_download):
        """Test loading external datasets."""
        mock_kaggle_download.return_value = "/path/to/kaggle/data"
        mock_research_download.return_value = "/path/to/research/data"

        # Mock preprocess methods
        with patch.object(self.builder, 'preprocess_csv_to_pairs', return_value=[
            {"input": "AI text", "output": "Human text"}
        ]):
            with patch.object(self.builder, 'preprocess_text_to_pairs', return_value=[
                {"input": "AI text 2", "output": "Human text 2"}
            ]):
                sources_config = {
                    "kaggle_datasets": [{
                        "slug": "test/dataset",
                        "preprocess_type": "csv_to_pairs",
                        "columns": ["input", "output"]
                    }],
                    "research_datasets": [{
                        "url": "http://example.com/data.txt",
                        "preprocess_type": "text_to_pairs",
                        "split_method": "sentence_pairs"
                    }]
                }

                pairs = self.builder.load_external_datasets(sources_config)

                self.assertGreater(len(pairs), 0)
                mock_kaggle_download.assert_called_once()
                mock_research_download.assert_called_once()

if __name__ == '__main__':
    unittest.main()
