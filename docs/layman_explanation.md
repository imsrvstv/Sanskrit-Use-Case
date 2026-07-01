# Sanskrit-English LLM Architecture Overview

This document outlines the high-level architecture and data flow for fine-tuning the **Llama-3.2-1B-Instruct** model on Sanskrit-to-English translation using **QLoRA**.

## Architecture Diagram

```mermaid
flowchart TD
    %% Data Pipeline
    subgraph sg1 [Data Pipeline]
        A["Hugging Face Dataset<br>rahular/itihasa"] -->|CSV extraction| B["Parallel Corpus<br>Sanskrit & English"]
        B --> C["Instruction Formatter<br>ChatML Prompting"]
    end

    %% Model Pipeline
    subgraph sg2 [Model Architecture]
        D["Base LLM<br>Llama-3.2-1B-Instruct"] -->|4-bit Quantization| E["Quantized Base Model"]
    end

    %% Fine-Tuning Process
    subgraph sg3 [Fine-Tuning Process QLoRA]
        C --> F["SFT Trainer<br>Supervised Fine-Tuning"]
        E --> F
        F -->|Injects low-rank matrices<br>r=16, alpha=32| G["LoRA Adapters<br>Attention & MLP projections"]
        G -.->|Gradient Checkpointing<br>AdamW 8-bit| F
    end

    %% Inference Pipeline
    subgraph sg4 [Inference Pipeline]
        H["Raw Sanskrit Input"] --> I["Tokenizer<br>Devanagari Support"]
        I --> J["Inference Engine"]
        E -->|Frozen Weights| J
        G -->|Merged at Runtime| J
        J --> K["English Translation Output"]
    end
```

## How It Works

### 1. Data Pipeline
The system ingests the `rahular/itihasa` dataset, extracting pairs of Sanskrit *shlokas* and their English translations. These pairs are formatted into an instruction-response template (`user` and `assistant`) to teach the model how to respond to translation requests.

### 2. Base Model & Quantization
We utilize **Llama-3.2-1B-Instruct** as the foundational model. To run efficiently on standard GPUs (like a T4), the model is loaded in **4-bit precision** using the `bitsandbytes` library. This drastically reduces VRAM requirements while preserving the model's core intelligence.

### 3. QLoRA Fine-Tuning
Instead of updating all 1 billion parameters of the model (Full Fine-Tuning), we use **Quantized Low-Rank Adaptation (QLoRA)**. 
- The base model weights remain frozen.
- Small trainable matrices (LoRA Adapters) are injected into the model's attention and multi-layer perceptron (MLP) layers (`q_proj`, `k_proj`, `v_proj`, etc.).
- The `SFTTrainer` feeds the formatted data into the model, calculating the loss and updating *only* the LoRA adapters using an 8-bit AdamW optimizer.

### 4. Inference
During inference, a new Sanskrit text is tokenized and passed to the Inference Engine. The engine loads the frozen 4-bit base model and dynamically applies the trained LoRA adapters on top. The model then generates the corresponding English translation based on the patterns it learned during fine-tuning.
