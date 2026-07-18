"""Compatibility entry point for the project's LoRA training script.

The real implementation lives in train_lora.py so there is one training source
of truth rather than two drifting copies.
"""

from train_lora import main


if __name__ == "__main__":
    main()
