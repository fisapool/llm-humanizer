# LLM Humanizer

A comprehensive system for fine-tuning Large Language Models to generate human-like text, reducing AI detectability and improving naturalness.

## Features

- **Dataset Generation**: Automatically create humanized text pairs using OpenAI API
- **External Dataset Integration**: Download and preprocess datasets from Kaggle and research sources
- **LoRA Fine-Tuning**: Efficient fine-tuning with Parameter-Efficient Fine-Tuning (PEFT)
- **Post-Processing**: Lightweight text humanization without full training
- **Evaluation**: Comprehensive metrics for humanization quality
- **Multiple Styles**: Support for academic, conversational, and copywriting styles

## Quick Start

### 1. Installation

```bash
pip install -r requirements.txt
```

### 2. Generate Dataset

```bash
python -c "
from data.dataset_generator import DatasetBuilder
builder = DatasetBuilder('your-openai-api-key')
pairs = builder.generate_pairs(100, style='academic')
"
```

### 3. Load External Datasets

```bash
python -c "
from data.dataset_generator import DatasetBuilder
import yaml

# Load configuration
with open('config/training_config.yaml') as f:
    config = yaml.safe_load(f)

builder = DatasetBuilder('your-openai-api-key')
external_pairs = builder.load_external_datasets(config['data']['external_sources'])
print(f'Loaded {len(external_pairs)} pairs from external sources')
"
```

### 4. Fine-Tune Model

```bash
python scripts/fine_tune.py
```

### 5. Evaluate Results

```bash
python scripts/evaluate.py --model_path ./models/humanized_model --test_file ./data/test_dataset.jsonl
```

## Project Structure

```
humaniser/
├── config/
│   └── training_config.yaml    # Training hyperparameters and external dataset configs
├── data/
│   ├── dataset_generator.py    # Dataset creation utilities
│   ├── dataset_downloader.py   # External dataset downloading utilities
│   └── dataset.jsonl          # Training data (generated)
├── scripts/
│   ├── fine_tune.py           # Main training script
│   └── evaluate.py            # Evaluation and metrics
├── utils/
│   ├── logger.py              # Logging utilities
│   └── text_processor.py      # Post-processing tools
├── models/                    # Saved models and adapters
├── examples/                  # Sample inputs and outputs
├── tests/                     # Unit and integration tests
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Configuration

Edit `config/training_config.yaml` to customize:

- Model selection (Mistral, LLaMA, etc.)
- LoRA parameters (r, alpha, target modules)
- Training hyperparameters (batch size, epochs, learning rate)
- Data paths and preprocessing settings
- External dataset sources (Kaggle datasets, research URLs)

## Usage Examples

### Generate Humanized Text

```python
from utils.text_processor import PostProcessor

processor = PostProcessor()
humanized = processor.humanize_text(
    "The experiment was conducted successfully.",
    rules={
        "add_contractions": True,
        "add_fillers": True,
        "vary_sentence_length": True
    }
)
print(humanized)  # "The experiment was conducted successfully, you know."
```

### Fine-Tune with Custom Dataset

```python
from scripts.fine_tune import HumanizationTrainer

trainer = HumanizationTrainer("config/training_config.yaml")
trainer.setup_model()
trainer.train_model()
```

### Evaluate Model Performance

```python
from scripts.evaluate import TextEvaluator

evaluator = TextEvaluator("./models/humanized_model")
perplexity = evaluator.calculate_perplexity(test_texts)
style_metrics = evaluator.style_consistency_check(outputs, human_corpus)
```

### Load and Preprocess External Datasets

```python
from data.dataset_generator import DatasetBuilder

# Initialize with Kaggle credentials (optional)
builder = DatasetBuilder(
    'your-openai-api-key',
    kaggle_username='your-kaggle-username',
    kaggle_key='your-kaggle-api-key'
)

# Load external datasets
sources_config = {
    "kaggle_datasets": [{
        "slug": "some-user/text-dataset",
        "preprocess_type": "csv_to_pairs",
        "columns": ["ai_text", "human_text"]
    }],
    "research_datasets": [{
        "url": "https://example.com/dataset.txt",
        "preprocess_type": "text_to_pairs",
        "split_method": "sentence_pairs"
    }]
}

external_pairs = builder.load_external_datasets(sources_config)
print(f"Loaded {len(external_pairs)} pairs from external sources")
```

## Supported Models

- **Mistral 7B/8x7B**: Excellent for general humanization tasks
- **LLaMA 3 8B/70B**: Strong performance on academic and formal text
- **Phi-3/Gemma 2**: Lightweight options for local experimentation

## Evaluation Metrics

- **Perplexity**: Measures text fluency (lower is better)
- **Style Consistency**: Similarity to human-written corpus
- **Length Preservation**: How well content length is maintained
- **Quality Checks**: Automated detection of common issues

## Deployment

### Local Inference with Ollama

1. Export model for Ollama:
```bash
python -c "
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained('./models/humanized_model')
model.save_pretrained('./ollama_model')
"
```

2. Create Modelfile:
```
FROM ./ollama_model
TEMPLATE \"\"\"{{ .System }}\n{{ .Prompt }}\"\"\"
```

3. Create model:
```bash
ollama create humanizer ./Modelfile
```

### API Deployment

Use the model with FastAPI or your preferred web framework for production deployment.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Citation

If you use this project in your research, please cite:

```
@software{llm_humanizer,
  title={LLM Humanizer: Fine-tuning for Natural Text Generation},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/llm-humanizer}
}
