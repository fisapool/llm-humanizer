import logging
import os
from datetime import datetime

def setup_training_logger(log_dir: str = "./logs") -> logging.Logger:
    """
    Set up logger for training and inference processes.

    Args:
        log_dir: Directory to save log files

    Returns:
        Configured logger instance
    """
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger('humanizer')
    logger.setLevel(logging.INFO)

    # Remove existing handlers to avoid duplicates
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(console_formatter)

    # File handler
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"training_{timestamp}.log")
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
    )
    file_handler.setFormatter(file_formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger

def log_training_progress(logger: logging.Logger, epoch: int, step: int, loss: float):
    """
    Log training progress with structured format.

    Args:
        logger: Logger instance
        epoch: Current training epoch
        step: Current training step
        loss: Current loss value
    """
    logger.info(f"Epoch {epoch}, Step {step}: Loss = {loss:.4f}")

def log_evaluation_results(logger: logging.Logger, metrics: dict):
    """
    Log evaluation metrics.

    Args:
        logger: Logger instance
        metrics: Dictionary of evaluation metrics
    """
    logger.info("Evaluation Results:")
    for metric_name, value in metrics.items():
        logger.info(f"  {metric_name}: {value:.4f}")
