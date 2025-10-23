import json
import os
import time
from typing import List, Dict, Any, Optional
import openai
from tqdm import tqdm
import logging
import pandas as pd
from pathlib import Path
from .dataset_downloader import DatasetDownloader

class DatasetBuilder:
    """
    Handles dataset creation and augmentation for humanization training.
    """

    def __init__(self, api_key: str, model: str = "gpt-4",
                 kaggle_username: Optional[str] = None,
                 kaggle_key: Optional[str] = None):
        """
        Initialize the dataset builder.

        Args:
            api_key: OpenAI API key
            model: OpenAI model to use for generation
            kaggle_username: Kaggle username for dataset downloads
            kaggle_key: Kaggle API key for dataset downloads
        """
        self.client = openai.OpenAI(api_key=api_key)
        self.model = model
        self.logger = logging.getLogger(__name__)
        self.downloader = DatasetDownloader(kaggle_username, kaggle_key)

    def generate_pairs(self, num_pairs: int, style: str = "academic",
                      output_file: str = "dataset.jsonl") -> List[Dict[str, str]]:
        """
        Generate humanized text pairs using OpenAI API.

        Args:
            num_pairs: Number of pairs to generate
            style: Style of text to humanize (academic, conversational, copywriting)
            output_file: File to save the dataset

        Returns:
            List of input/output pairs
        """
        pairs = []

        style_prompts = {
            "academic": "academic research paper text that sounds robotic and formal",
            "conversational": "customer support chat that sounds scripted and unnatural",
            "copywriting": "marketing copy that sounds salesy and promotional"
        }

        base_prompt = f"""
        Generate a pair of texts:
        1. An AI-generated {style_prompts.get(style, "formal text")}
        2. The same content rewritten to sound natural and human-written

        Make the AI version sound robotic, formal, and detectable.
        Make the human version sound natural, conversational, and authentic.

        Format your response as JSON:
        {{
            "ai_text": "The AI-generated text here",
            "human_text": "The humanized version here"
        }}
        """

        for i in tqdm(range(num_pairs), desc="Generating dataset pairs"):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant that generates text pairs for AI training."},
                        {"role": "user", "content": base_prompt}
                    ],
                    temperature=0.7,
                    max_tokens=500
                )

                result = response.choices[0].message.content.strip()

                # Parse JSON response
                try:
                    parsed = json.loads(result)
                    pair = {
                        "input": parsed["ai_text"],
                        "output": parsed["human_text"]
                    }
                    pairs.append(pair)
                except json.JSONDecodeError:
                    self.logger.warning(f"Failed to parse JSON response: {result}")
                    continue

                # Rate limiting
                time.sleep(1)

            except Exception as e:
                self.logger.error(f"Error generating pair {i}: {str(e)}")
                continue

        # Save to file
        self._save_dataset(pairs, output_file)
        self.logger.info(f"Generated {len(pairs)} pairs and saved to {output_file}")

        return pairs

    def augment_dataset(self, dataset: List[Dict[str, str]],
                       techniques: List[str]) -> List[Dict[str, str]]:
        """
        Apply data augmentation techniques to expand the dataset.

        Args:
            dataset: Original dataset pairs
            techniques: List of augmentation techniques to apply

        Returns:
            Augmented dataset
        """
        augmented = dataset.copy()

        if "paraphrase" in techniques:
            augmented.extend(self._paraphrase_augmentation(dataset))

        if "noise_injection" in techniques:
            augmented.extend(self._noise_injection(dataset))

        if "length_variation" in techniques:
            augmented.extend(self._length_variation(dataset))

        # Apply augmentation to external datasets as well
        external_techniques = ["noise_injection", "length_variation"]  # Lighter augmentation for external data
        if len(dataset) > 0 and any(pair.get("source") == "external" for pair in dataset):
            external_pairs = [pair for pair in dataset if pair.get("source") == "external"]
            augmented.extend(self._augment_external_data(external_pairs, external_techniques))

        self.logger.info(f"Augmented dataset from {len(dataset)} to {len(augmented)} pairs")
        return augmented

    def _augment_external_data(self, external_pairs: List[Dict[str, str]],
                              techniques: List[str]) -> List[Dict[str, str]]:
        """Apply lighter augmentation to external datasets."""
        augmented = []

        if "noise_injection" in techniques:
            augmented.extend(self._noise_injection(external_pairs))

        if "length_variation" in techniques:
            augmented.extend(self._length_variation(external_pairs))

        return augmented

    def _paraphrase_augmentation(self, dataset: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """Generate paraphrased versions of existing pairs."""
        augmented_pairs = []

        for pair in tqdm(dataset[:50], desc="Paraphrasing"):  # Limit to avoid too many API calls
            try:
                prompt = f"Paraphrase this text to create a slightly different version: {pair['output']}"

                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.8,
                    max_tokens=200
                )

                paraphrased = response.choices[0].message.content.strip()
                augmented_pairs.append({
                    "input": pair["input"],  # Keep original AI text
                    "output": paraphrased
                })

                time.sleep(0.5)

            except Exception as e:
                self.logger.error(f"Error in paraphrase augmentation: {str(e)}")
                continue

        return augmented_pairs

    def _noise_injection(self, dataset: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """Add minor variations and noise to existing pairs."""
        from utils.text_processor import PostProcessor

        processor = PostProcessor()
        augmented_pairs = []

        for pair in dataset:
            # Apply light humanization rules
            humanized = processor.humanize_text(
                pair["output"],
                rules={
                    "add_fillers": True,
                    "add_hedging": False,
                    "vary_sentence_length": True,
                    "add_contractions": True
                }
            )

            augmented_pairs.append({
                "input": pair["input"],
                "output": humanized
            })

        return augmented_pairs

    def _length_variation(self, dataset: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """Create shorter and longer versions of texts."""
        augmented_pairs = []

        for pair in dataset:
            words = pair["output"].split()

            if len(words) > 20:
                # Create shorter version
                short_version = " ".join(words[:len(words)//2])
                augmented_pairs.append({
                    "input": pair["input"],
                    "output": short_version + "..."
                })

            # Create longer version by adding context
            long_version = f"Well, {pair['output'].lower()} I think that's the key point."
            augmented_pairs.append({
                "input": pair["input"],
                "output": long_version
            })

        return augmented_pairs

    def _save_dataset(self, pairs: List[Dict[str, str]], filename: str):
        """Save dataset to JSONL file."""
        os.makedirs(os.path.dirname(filename), exist_ok=True)

        with open(filename, 'w', encoding='utf-8') as f:
            for pair in pairs:
                json.dump(pair, f, ensure_ascii=False)
                f.write('\n')

    def load_dataset(self, filename: str) -> List[Dict[str, str]]:
        """Load dataset from JSONL file."""
        pairs = []
        with open(filename, 'r', encoding='utf-8') as f:
            for line in f:
                pairs.append(json.loads(line.strip()))
        return pairs

    def validate_dataset(self, pairs: List[Dict[str, str]]) -> Dict[str, Any]:
        """Validate dataset quality and statistics."""
        stats = {
            "total_pairs": len(pairs),
            "avg_input_length": sum(len(p["input"].split()) for p in pairs) / len(pairs),
            "avg_output_length": sum(len(p["output"].split()) for p in pairs) / len(pairs),
            "unique_inputs": len(set(p["input"] for p in pairs)),
            "unique_outputs": len(set(p["output"] for p in pairs))
        }

        # Check for basic quality issues
        issues = []
        for i, pair in enumerate(pairs):
            if len(pair["input"].split()) < 5:
                issues.append(f"Pair {i}: Input too short")
            if len(pair["output"].split()) < 5:
                issues.append(f"Pair {i}: Output too short")
            if pair["input"] == pair["output"]:
                issues.append(f"Pair {i}: Input and output identical")

        stats["quality_issues"] = issues[:10]  # Limit to first 10 issues

        return stats

    def load_external_datasets(self, sources_config: Dict[str, Any],
                             output_dir: str = "./data/external") -> List[Dict[str, str]]:
        """
        Download and preprocess external datasets from Kaggle and research sources.

        Args:
            sources_config: Configuration for external sources
            output_dir: Directory to save downloaded datasets

        Returns:
            List of processed dataset pairs
        """
        all_pairs = []

        # Process Kaggle datasets
        if "kaggle_datasets" in sources_config:
            for dataset_config in sources_config["kaggle_datasets"]:
                try:
                    dataset_path = self.downloader.download_kaggle_dataset(
                        dataset_config["slug"], output_dir
                    )

                    if dataset_config["preprocess_type"] == "csv_to_pairs":
                        pairs = self.preprocess_csv_to_pairs(
                            dataset_path,
                            dataset_config.get("columns", ["text", "label"])
                        )
                        all_pairs.extend(pairs)

                except Exception as e:
                    self.logger.error(f"Failed to process Kaggle dataset {dataset_config['slug']}: {str(e)}")

        # Process research datasets
        if "research_datasets" in sources_config:
            for dataset_config in sources_config["research_datasets"]:
                try:
                    dataset_path = self.downloader.download_research_dataset(
                        dataset_config["url"], output_dir
                    )

                    if dataset_config["preprocess_type"] == "text_to_pairs":
                        pairs = self.preprocess_text_to_pairs(
                            dataset_path,
                            dataset_config.get("split_method", "sentence_pairs")
                        )
                        all_pairs.extend(pairs)

                except Exception as e:
                    self.logger.error(f"Failed to process research dataset {dataset_config['url']}: {str(e)}")

        self.logger.info(f"Loaded {len(all_pairs)} pairs from external datasets")
        return all_pairs

    def preprocess_csv_to_pairs(self, file_path: str, columns: List[str]) -> List[Dict[str, str]]:
        """
        Preprocess CSV file into input-output pairs.

        Args:
            file_path: Path to CSV file or directory containing CSV files
            columns: Column names for input and output [input_col, output_col]

        Returns:
            List of processed pairs
        """
        pairs = []

        # Find CSV files
        if os.path.isdir(file_path):
            csv_files = list(Path(file_path).glob("*.csv"))
        else:
            csv_files = [Path(file_path)]

        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file)

                # Validate columns exist
                if not all(col in df.columns for col in columns):
                    self.logger.warning(f"Columns {columns} not found in {csv_file}")
                    continue

                for _, row in df.iterrows():
                    input_text = str(row[columns[0]]).strip()
                    output_text = str(row[columns[1]]).strip()

                    # Basic filtering
                    if len(input_text.split()) >= 5 and len(output_text.split()) >= 5:
                        pairs.append({
                            "input": input_text,
                            "output": output_text
                        })

            except Exception as e:
                self.logger.error(f"Failed to process CSV {csv_file}: {str(e)}")

        # Remove duplicates
        unique_pairs = []
        seen = set()
        for pair in pairs:
            pair_tuple = (pair["input"], pair["output"])
            if pair_tuple not in seen:
                seen.add(pair_tuple)
                unique_pairs.append(pair)

        self.logger.info(f"Processed {len(unique_pairs)} pairs from CSV files")
        return unique_pairs

    def preprocess_text_to_pairs(self, file_path: str, split_method: str = "sentence_pairs") -> List[Dict[str, str]]:
        """
        Preprocess text file into input-output pairs.

        Args:
            file_path: Path to text file
            split_method: Method to split text into pairs

        Returns:
            List of processed pairs
        """
        pairs = []

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            if split_method == "sentence_pairs":
                # Split by double newlines (paragraphs) and create pairs
                paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]

                for i in range(0, len(paragraphs) - 1, 2):
                    if i + 1 < len(paragraphs):
                        input_text = paragraphs[i]
                        output_text = paragraphs[i + 1]

                        if len(input_text.split()) >= 10 and len(output_text.split()) >= 10:
                            pairs.append({
                                "input": input_text,
                                "output": output_text
                            })

            elif split_method == "line_pairs":
                # Split by lines and create pairs
                lines = [line.strip() for line in content.split('\n') if line.strip()]

                for i in range(0, len(lines) - 1, 2):
                    if i + 1 < len(lines):
                        pairs.append({
                            "input": lines[i],
                            "output": lines[i + 1]
                        })

        except Exception as e:
            self.logger.error(f"Failed to process text file {file_path}: {str(e)}")

        # Remove duplicates and filter
        unique_pairs = []
        seen = set()
        for pair in pairs:
            if len(pair["input"].split()) >= 5 and len(pair["output"].split()) >= 5:
                pair_tuple = (pair["input"], pair["output"])
                if pair_tuple not in seen:
                    seen.add(pair_tuple)
                    unique_pairs.append(pair)

        self.logger.info(f"Processed {len(unique_pairs)} pairs from text file")
        return unique_pairs
