"""
mock_train.py
Simulates the fine-tuning of LLM agents using the JSONL dataset files.
Displays a training progress bar and mock metrics (loss, accuracy).
"""

import time
import json
import random
from pathlib import Path
import sys

# Ensure stdout uses utf-8 encoding to support emojis
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

def simulate_training_epoch(corpus_name: str, num_records: int, epochs: int = 3):
    print(f"\n🚀 Starting fine-tuning job for: {corpus_name.upper()}")
    print(f"📦 Dataset size: {num_records} records | Epochs: {epochs} | Batch size: 16\n")
    
    # Simple simulated learning curve
    base_loss = random.uniform(2.5, 3.5)
    
    for epoch in range(1, epochs + 1):
        print(f"Epoch {epoch}/{epochs}")
        
        # Simulate batches
        batches = max(1, num_records // 16)
        for batch in range(batches + 1):
            progress = batch / batches
            bar_length = 30
            filled = int(bar_length * progress)
            bar = '█' * filled + '-' * (bar_length - filled)
            
            # Decaying loss
            current_loss = max(0.1, base_loss * (1 - (epoch - 1)/epochs) * (1 - progress * 0.1) + random.uniform(-0.1, 0.1))
            
            sys.stdout.write(f"\r[{bar}] {int(progress * 100)}% | Loss: {current_loss:.4f} ")
            sys.stdout.flush()
            time.sleep(0.05)  # Simulate processing time
            
        base_loss = current_loss  # Carry over loss to next epoch
        print(f" ► Eval Loss: {current_loss - random.uniform(0.05, 0.15):.4f}")
        time.sleep(0.5)

    print(f"\n✅ Fine-tuning completed for {corpus_name}. Model weights saved.")

def main():
    print("==================================================")
    print("🤖 REDBLUE-SIM MOCK AGENT FINE-TUNING UTILITY 🤖")
    print("==================================================\n")
    
    # Paths to the datasets
    base_dir = Path(__file__).parent
    datasets = {
        "Defender Agent": base_dir / "defender_finetune_200.jsonl",
        "Red Team Agent": base_dir / "fine_tuning_redteam_200.jsonl",
        "Mitigation Agent": base_dir / "mitigation_finetune_200.jsonl"
    }
    
    for agent_name, file_path in datasets.items():
        if file_path.exists():
            # Count records
            with open(file_path, "r", encoding="utf-8") as f:
                records = sum(1 for line in f if line.strip())
            
            simulate_training_epoch(agent_name, records, epochs=3)
            time.sleep(1)
        else:
            print(f"⚠️ Warning: Dataset for {agent_name} not found at {file_path.name}")
            
    print("\n🎉 All agents successfully fine-tuned! The models are ready for simulation.")

if __name__ == "__main__":
    main()
