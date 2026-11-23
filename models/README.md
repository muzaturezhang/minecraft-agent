# Trained LoRA adapters

These seven PEFT adapters use `Qwen/Qwen3-0.6B` revision `c1899de289a04d12100db370d81485cdf75e47ca`, rank 8 and alpha 16. Each is about 8.8MB. Load the pinned base and tokenizer from Hugging Face, then load the adapter directory through PEFT.

The best verified adapter, `rl_78`, completes 117/150 validation tasks (78%) in the bounded rule environment. `manifest.json` records all results and SHA256. See `docs/rl_training.md` for commands.

Qwen3 uses Apache License 2.0, included here. These directories contain project-trained adapters rather than full pretrained backbone weights. Optimizer/RNG states remain separate development artifacts.
