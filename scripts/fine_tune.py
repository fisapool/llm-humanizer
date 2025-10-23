import os
import yaml
import torch
import math
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    TrainerCallback
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
import logging
from utils.logger import setup_training_logger

class MetricsCallback(TrainerCallback):
    """
    Custom callback to compute additional metrics during training evaluation.
    """

    def __init__(self, eval_dataset, tokenizer, logger):
        self.eval_dataset = eval_dataset
        self.tokenizer = tokenizer
        self.logger = logger

    def on_evaluate(self, args, state, control, **kwargs):
        """Compute perplexity on eval dataset during evaluation."""
        model = kwargs.get('model')
        if model is None:
            return

        model.eval()
        total_loss = 0
        total_tokens = 0

        with torch.no_grad():
            for example in self.eval_dataset:
                inputs = self.tokenizer(
                    example['input_ids'],
                    return_tensors="pt",
                    truncation=True,
                    max_length=512
                )
                inputs = {k: v.to(model.device) for k, v in inputs.items()}

                outputs = model(**inputs, labels=inputs["input_ids"])
                loss = outputs.loss

                total_loss += loss.item() * inputs["input_ids"].size(1)
                total_tokens += inputs["input_ids"].size(1)

        if total_tokens > 0:
            avg_loss = total_loss / total_tokens
            perplexity = math.exp(avg_loss)
            self.logger.info(f"Evaluation Perplexity: {perplexity:.4f}")

class HumanizationTrainer:
    """
    Manages the fine-tuning process for LLM humanization.
    """

    def __init__(self, config_path: str):
        """
        Initialize the trainer with configuration.

        Args:
            config_path: Path to training configuration YAML file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.logger = setup_training_logger()
        self.model = None
        self.tokenizer = None

    def setup_model(self, model_name: str = None, lora_config: dict = None) -> torch.nn.Module:
        """
        Initialize model with LoRA adapters.

        Args:
            model_name: Hugging Face model name
            lora_config: LoRA configuration parameters

        Returns:
            PEFT model ready for training
        """
        if model_name is None:
            model_name = self.config['model']['name']

        if lora_config is None:
            lora_config = self.config['model']['lora']

        self.logger.info(f"Loading model: {model_name}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            load_in_8bit=True,
            device_map="auto",
            torch_dtype=torch.float16
        )

        # Prepare model for k-bit training
        self.model = prepare_model_for_kbit_training(self.model)

        # Configure LoRA
        peft_config = LoraConfig(
            r=lora_config['r'],
            lora_alpha=lora_config['lora_alpha'],
            target_modules=lora_config['target_modules'],
            lora_dropout=lora_config['lora_dropout'],
            bias="none",
            task_type="CAUSAL_LM"
        )

        # Get PEFT model
        self.model = get_peft_model(self.model, peft_config)

        self.logger.info(f"Model setup complete. Trainable parameters: {self.get_trainable_params()}")
        return self.model

    def get_trainable_params(self) -> str:
        """Get information about trainable parameters."""
        trainable_params = 0
        all_param = 0
        for _, param in self.model.named_parameters():
            all_param += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()

        return f"{trainable_params:,} / {all_param:,} ({100 * trainable_params / all_param:.2f}%)"

    def load_dataset(self, train_file: str = None, validation_split: float = 0.1):
        """
        Load and prepare dataset for training.

        Args:
            train_file: Path to training data JSONL file
            validation_split: Fraction of data to use for validation

        Returns:
            Train and validation datasets
        """
        if train_file is None:
            train_file = self.config['data']['train_file']

        self.logger.info(f"Loading dataset from {train_file}")

        # Load JSONL dataset
        dataset = load_dataset('json', data_files=train_file, split='train')

        # Split into train/validation
        dataset = dataset.train_test_split(test_size=validation_split, seed=42)
        train_dataset = dataset['train']
        val_dataset = dataset['test']

        self.logger.info(f"Dataset loaded: {len(train_dataset)} train, {len(val_dataset)} validation samples")

        return train_dataset, val_dataset

    def preprocess_function(self, examples):
        """Preprocess dataset examples for training."""
        max_length = self.config['data']['max_length']

        # Format as instruction tuning
        texts = []
        for example in examples:
            # For humanization, we want input -> output mapping
            text = f"Humanize this text: {example['input']}\n\nHumanized version: {example['output']}"
            texts.append(text)

        # Tokenize
        tokenized = self.tokenizer(
            texts,
            truncation=True,
            padding='max_length',
            max_length=max_length,
            return_tensors="pt"
        )

        return tokenized

    def train_model(self, train_dataset=None, eval_dataset=None, training_args: dict = None):
        """
        Execute the fine-tuning training loop.

        Args:
            train_dataset: Training dataset
            eval_dataset: Evaluation dataset
            training_args: Training arguments override
        """
        if training_args is None:
            training_args = self.config['training']

        if train_dataset is None or eval_dataset is None:
            train_dataset, eval_dataset = self.load_dataset()

        # Preprocess datasets
        self.logger.info("Preprocessing datasets...")
        train_dataset = train_dataset.map(
            self.preprocess_function,
            batched=True,
            remove_columns=train_dataset.column_names
        )
        eval_dataset = eval_dataset.map(
            self.preprocess_function,
            batched=True,
            remove_columns=eval_dataset.column_names
        )

        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False
        )

        # Training arguments
        args = TrainingArguments(
            output_dir=training_args['output_dir'],
            per_device_train_batch_size=training_args['per_device_train_batch_size'],
            gradient_accumulation_steps=training_args['gradient_accumulation_steps'],
            learning_rate=float(training_args['learning_rate']),
            num_train_epochs=training_args['num_train_epochs'],
            fp16=training_args['fp16'],
            save_steps=training_args['save_steps'],
            eval_steps=training_args['eval_steps'],
            logging_steps=training_args['logging_steps'],
            evaluation_strategy="steps",
            save_strategy="steps",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            report_to="none"  # Disable wandb/tensorboard logging
        )

        # Add custom metrics callback if enabled in config
        callbacks = []
        if self.config.get('training_metrics', {}).get('enable_during_training', False):
            metrics_callback = MetricsCallback(eval_dataset, self.tokenizer, self.logger)
            callbacks.append(metrics_callback)

        # Initialize trainer
        trainer = Trainer(
            model=self.model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            callbacks=callbacks
        )

        self.logger.info("Starting training...")
        trainer.train()

        # Save the final model
        trainer.save_model()
        self.tokenizer.save_pretrained(training_args['output_dir'])

        self.logger.info(f"Training complete. Model saved to {training_args['output_dir']}")

        return trainer

    def save_adapter(self, output_dir: str = None):
        """Save only the LoRA adapters."""
        if output_dir is None:
            output_dir = self.config['training']['output_dir']

        self.model.save_pretrained(output_dir)
        self.logger.info(f"LoRA adapters saved to {output_dir}")

def main():
    """Main training function."""
    trainer = HumanizationTrainer("config/training_config.yaml")
    trainer.setup_model()
    trainer.train_model()

if __name__ == "__main__":
    main()
