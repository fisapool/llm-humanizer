# TODO: Add Real-Time Metrics Measurement During Training

## Tasks
- [x] Add custom callback class in `scripts/fine_tune.py` to compute perplexity during evaluation steps
- [x] Integrate the callback into the Hugging Face Trainer
- [x] Update `config/training_config.yaml` to include training metrics configuration if needed
- [x] Test the training script to ensure metrics are logged correctly during training
- [x] Verify that perplexity is computed and logged alongside eval_loss

## Notes
- Use existing `calculate_perplexity` logic from `scripts/evaluate.py` as reference
- Ensure the callback doesn't significantly slow down training
- Metrics should be logged at the same frequency as eval_steps
