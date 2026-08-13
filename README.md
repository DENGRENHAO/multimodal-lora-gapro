# Faster and Stronger LoRA? Integrating LoRA-GA Initialization with LoRA-Pro Gradient Correction on MLLMs
A unified framework for training and evaluating vision-language models (LLaVA-1.5-7B and Qwen3-VL-8B) with multiple parameter-efficient fine-tuning methods on VQA v2 and COCO Captions tasks.

![Architecture](docs/architecture.png)

The core idea: **LoRA-GA** improves the *initialization* of LoRA adapters and **LoRA-Pro** corrects the *gradient* during optimization — this project combines both on multimodal LLMs and measures whether the combination trains faster and reaches higher accuracy than either alone. Full write-up in [`docs/final_report.pdf`](docs/final_report.pdf); results poster in [`docs/poster.pdf`](docs/poster.pdf).

## Key Features
- **Multiple Models**: Support for LLaVA-1.5-7B and Qwen3-VL-8B
- **Multiple Tasks**: VQA v2 (Visual Question Answering) and COCO Captions (Image Captioning)
- **Multiple Methods**: 
  - Standard LoRA
  - LoRA-GA (Better Initialization)
  - LoRA-Pro (Better Optimization)
  - LoRA-Pro + LoRA-GA (combined approach)
- **Vision-Language Connector Training**: Optional full fine-tuning of the multi-modal projector (LLaVA only)
- **Comprehensive Evaluation**: Official VQA accuracy metrics and CIDEr-D for image captioning

## Project Structure
```
.
├── train.py                    # Unified training script
├── evaluate.py                 # Unified evaluation script
├── data_process.py             # Dataset loading and preprocessing
├── vqa_evaluator.py            # VQA evaluation metrics (official VQA accuracy)
├── deepspeed_zero2.json        # DeepSpeed ZeRO-2 config for LoRA-Pro
├── figs/                       # Training loss curves (per model × task)
├── train_results/              # wandb-exported training metrics (CSV)
└── docs/                       # Report, poster, architecture diagram
```

LoRA-GA and LoRA-Pro are third-party libraries pulled in during installation (see below),
not vendored here. Model checkpoints and dataset outputs are produced at runtime.

## Training curves

Training loss for each model × task combination is in [`figs/`](figs/) and the raw metrics in
[`train_results/`](train_results/):

| | VQA v2 | COCO Captions |
|---|---|---|
| LLaVA-1.5-7B | `llava_vqa_training_loss.png` (+ connector variant) | `llava_coco_training_loss.png` |
| Qwen3-VL-8B | `qwen_vqa_training_loss.png` | `qwen_coco_training_loss.png` |

## Installation

### Prerequisites
- Python 3.10+
- CUDA 12.0+

1. Install PyTorch
    ```bash
    pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu129
    ```
2. Install Flash Attention (Optional but Recommended)
    ```bash
    wget "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp310-cp310-linux_x86_64.whl"
    pip install flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp310-cp310-linux_x86_64.whl
    ```
3. Install Core Dependencies
    ```bash
    pip install --upgrade pip wheel setuptools
    pip install psutil ninja
    pip install datasets==3.6.0
    pip install transformers accelerate peft pillow
    pip install wandb
    pip install aac-metrics
    ```
4. Install LoRA-GA PEFT Library
    ```bash
    git clone https://github.com/Outsider565/LoRA-GA.git
    cd LoRA-GA
    pip install -e peft
    cd ..
    ```
5. Install DeepSpeed (for LoRA-Pro)
    ```bash
    git clone https://github.com/mrflogs/LoRA-Pro.git
    cd LoRA-Pro
    pip install -e DeepSpeed-0.15.1
    cd ..
    ```

### Important: Connector Training with LoRA-Pro

If you want to use `--train_connector` with LoRA-Pro or LoRA-Pro+LoRA-GA methods, you need to modify the DeepSpeed source code to handle non-LoRA parameters properly.

**Required Modification:**
Edit `LoRA-Pro/DeepSpeed-0.15.1/deepspeed/runtime/zero/stage_1_and_2.py` and update the `lorapro_full_adjustment` method to include safety checks:

```python
@torch.no_grad()
def lorapro_full_adjustment(self, partition_id):
    if (0 not in self.averaged_gradients or 
        self.averaged_gradients[0] is None or 
        len(self.averaged_gradients[0]) == 0):
        return
    
    num_grads = len(self.averaged_gradients[0])
    if num_grads % 2 != 0:
        return
    
    beta1 = 0.9
    beta2 = 0.999
    
    for idx, (grad_A_orin, grad_B_orin) in enumerate(zip(
        self.averaged_gradients[0][::2], 
        self.averaged_gradients[0][1::2]
    )):
        A = self.params_in_partition[0][2 * idx]
        B = self.params_in_partition[0][2 * idx + 1]
        
        # Skip adjustment if shapes are incompatible
        if (grad_A_orin.shape != A.shape or 
            grad_B_orin.shape != B.shape or
            len(A.shape) != 2 or 
            len(B.shape) != 2 or
            A.shape[0] != B.shape[1]):
            continue
        
        MAX_LORA_RANK = 128 
        if A.shape[0] > MAX_LORA_RANK:
            continue
        
        # ... rest of the method implementation
```

**Why this is needed:**

When `--train_connector` is enabled, the model includes both LoRA parameters (paired A/B matrices) and non-LoRA parameters (connector weights). The original LoRA-Pro gradient adjustment assumes all parameters are LoRA pairs. Without this modification, training with `--train_connector` won't work correctly when using LoRA-Pro or LoRA-Pro+LoRA-GA methods.

## Usage
### Environment Configuration
Set the following environment variables before training:
```bash
export WANDB_API_KEY='your_wandb_api_key_here'
```

### Training
The `train.py` script provides a unified interface for training with different methods and models.

#### Basic Arguments

```bash
python train.py \
  --model_type {llava|qwen} \
  --method {lora|lorapro|loraga|lorapro-loraga} \
  --task {vqa_v2|coco_captions} \
  [OPTIONS]
```

#### Available Arguments

**Required:**
- `--model_type`: Model architecture (`llava` or `qwen`)
- `--method`: Training method (`lora`, `lorapro`, `loraga`, `lorapro-loraga`)
- `--task`: Training task (`vqa_v2` or `coco_captions`)

**Optional:**
- `--model_name`: Model path (default: auto-selected based on model_type)
- `--output_dir`: Output directory (default: `./outputs`)
- `--seed`: Random seed for reproducibility (default: 42)
- `--lr`: Learning rate (default: 2e-5)
- `--lora_r`: LoRA rank (default: 8)
- `--lora_alpha`: LoRA alpha (default: 16)
- `--num_epochs`: Number of training epochs (default: 1)
- `--batch_size`: Per-device batch size (default: auto-select)
- `--grad_accum_steps`: Gradient accumulation steps (default: auto-select)
- `--train_connector`: Enable connector training (LLaVA only)

**Dataset Options:**
- `--use_train_subset`: Use subset of training data
- `--train_samples`: Number of training samples (default: 20000)
- `--use_val_subset`: Use subset of validation data
- `--val_samples`: Number of validation samples (default: 5000)

#### Training Examples

**1. LLaVA with Standard LoRA on VQA v2:**
```bash
python train.py \
  --model_type llava \
  --method lora \
  --task vqa_v2 \
  --use_train_subset \
  --train_samples 20000
```

**2. LLaVA with LoRA-GA on VQA v2:**
```bash
python train.py \
  --model_type llava \
  --method loraga \
  --task vqa_v2 \
  --use_train_subset \
  --train_samples 20000
```

**3. LLaVA with LoRA-Pro on COCO Captions (requires DeepSpeed):**
```bash
torchrun --nproc_per_node=1 train.py \
  --model_type llava \
  --method lorapro \
  --task coco_captions \
  --use_train_subset \
  --train_samples 20000
```

**4. LLaVA with LoRA-Pro + LoRA-GA on VQA v2:**
```bash
torchrun --nproc_per_node=1 train.py \
  --model_type llava \
  --method lorapro-loraga \
  --task vqa_v2 \
  --use_train_subset \
  --train_samples 20000
```

**5. LLaVA with Connector Training (Full Projector Fine-tuning):**
```bash
python train.py \
  --model_type llava \
  --method lora \
  --task vqa_v2 \
  --use_train_subset \
  --train_samples 20000 \
  --train_connector
```

**6. Qwen3-VL with LoRA on VQA v2:**
```bash
python train.py \
  --model_type qwen \
  --method lora \
  --task vqa_v2 \
  --use_train_subset \
  --train_samples 20000
```

**7. Qwen3-VL with LoRA-Pro + LoRA-GA on COCO Captions:**
```bash
torchrun --nproc_per_node=1 train.py \
  --model_type qwen \
  --method lorapro-loraga \
  --task coco_captions \
  --use_train_subset \
  --train_samples 20000
```

### Evaluation

The `evaluate.py` script evaluates trained models on validation datasets.

#### Basic Arguments

```bash
python evaluate.py \
  --task {vqa_v2|coco_captions} \
  --model_type {llava|qwen} \
  --methods {zero-shot,lora,lorapro,loraga,lorapro-loraga} \
  [OPTIONS]
```

#### Available Arguments

**Required:**
- `--task`: Evaluation task (`vqa_v2` or `coco_captions`)
- `--model_type`: Model architecture (`llava` or `qwen`)

**Optional:**
- `--methods`: Methods to evaluate (default: all methods)
- `--connector`: Use connector-trained models (LLaVA only)
- `--seed`: Random seed (default: 42)
- `--use_val_subset`: Use subset of validation data
- `--val_samples`: Number of validation samples (default: 5000)

#### Evaluation Examples

**1. Evaluate all methods on VQA v2:**
```bash
python evaluate.py \
  --task vqa_v2 \
  --model_type llava \
  --use_val_subset \
  --val_samples 5000
```

**2. Evaluate specific methods on COCO Captions:**
```bash
python evaluate.py \
  --task coco_captions \
  --model_type llava \
  --methods zero-shot lora loraga \
  --use_val_subset \
  --val_samples 5000
```

**3. Evaluate connector-trained models:**
```bash
python evaluate.py \
  --task vqa_v2 \
  --model_type llava \
  --methods lora lorapro \
  --connector
```
## Context

Final project for the Multimodal AI course at NTU (Fall 2025), taught by Prof. Shao-Yuan Lo; a four-person team project. I was responsible for studying LoRA-GA and LoRA-Pro, integrating them into the combined LoRA-GA-Pro method, and the analysis; my teammates ran the other experiments and wrote the report. This repository contains my own code — the unified training/evaluation framework combining LoRA-GA and LoRA-Pro on LLaVA and Qwen-VL; the LoRA-GA and LoRA-Pro libraries are third-party. Cleaned up and documented for release.
