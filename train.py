"""
Unified training script for LLaVA-1.5-7B and Qwen3-VL-8B with multiple LoRA methods
Supports: lora, lorapro, loraga, lorapro-loraga
Tasks: VQAv2, COCO Captions
"""

import os
import wandb
import torch
import random
import logging
import argparse
import numpy as np
from transformers import (
    AutoProcessor, 
    LlavaForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
    TrainingArguments,
    Trainer,
    set_seed as transformers_set_seed
)
from peft import LoraConfig, get_peft_model, LoraGAConfig
from peft.utils.lora_ga_utils import (
    estimate_gradient, 
    LoraGAContext, 
    save_loraga_model_init, 
    save_loraga_model_final
)

from data_process import (
    load_task_datasets,
    VQADataCollator,
    prepare_gradient_estimation_dataloader
)

log = logging.getLogger(__name__)
torch.set_float32_matmul_precision("high")


def set_seed(seed):
    """Comprehensive seed setting for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)
    transformers_set_seed(seed)
    print(f"All seeds set to {seed} for reproducibility")

def setup_lora_model(model, method, lora_r, lora_alpha, target_modules, named_grad=None, train_connector=False, model_type='llava'):
    """Setup model with specified LoRA method"""
    use_rslora = method in ['lorapro', 'lorapro-loraga']
    use_loraga = method in ['loraga', 'lorapro-loraga']
    
    target_pattern = f".*language_model.*({'|'.join(target_modules)})"
    
    if use_loraga:
        config = LoraGAConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.,
            bias="none",
            target_modules=target_pattern,
            task_type="CAUSAL_LM",
            use_rslora=use_rslora,
            modules_to_save=["multi_modal_projector"] if train_connector and model_type == 'llava' else None,
        )
        
        with LoraGAContext(model=model, named_grad=named_grad):
            model = get_peft_model(model=model, peft_config=config)
    else:
        config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.,
            bias="none",
            target_modules=target_pattern,
            task_type="CAUSAL_LM",
            use_rslora=use_rslora,
            modules_to_save=["multi_modal_projector"] if train_connector and model_type == 'llava' else None,
        )
        model = get_peft_model(model, config)
    
    # Cast LoRA parameters to float32
    for name, module in model.named_modules():
        if "lora_" in name:
            module.to(torch.float32)
    
    return model


def load_model_and_processor(model_type, model_name, use_deepspeed):
    """Load model and processor based on model type"""
    device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)} if use_deepspeed else "auto"
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    print(f"Loading model on device {device_map} with local_rank {local_rank} and world_size {world_size}")
    
    if model_type == 'llava':
        model = LlavaForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map=device_map
        )
    elif model_type == 'qwen':
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            # attn_implementation="flash_attention_2",  # Uncomment for better performance
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    
    processor = AutoProcessor.from_pretrained(model_name)
    processor.tokenizer.padding_side = "right"
    
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    
    model.gradient_checkpointing_enable()
    
    return model, processor


def main():
    parser = argparse.ArgumentParser(description='Train vision-language models with different LoRA methods')
    parser.add_argument('--model_type', type=str, required=True,
                        choices=['llava', 'qwen'],
                        help='Model type: llava or qwen')
    parser.add_argument('--method', type=str, required=True, 
                        choices=['lora', 'lorapro', 'loraga', 'lorapro-loraga'],
                        help='LoRA method to use')
    parser.add_argument('--task', type=str, default='vqa_v2',
                        choices=['vqa_v2', 'coco_captions'],
                        help='Task to train on (vqa_v2 or coco_captions)')
    parser.add_argument('--model_name', type=str, default=None,
                        help='Model name or path (default: auto-select based on model_type)')
    parser.add_argument('--output_dir', type=str, default="./outputs",
                        help='Output directory')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--lr', type=float, default=2e-5,
                        help='Learning rate')
    parser.add_argument('--lora_r', type=int, default=8,
                        help='LoRA rank')
    parser.add_argument('--lora_alpha', type=int, default=16,
                        help='LoRA alpha')
    parser.add_argument('--num_epochs', type=int, default=1,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Per device batch size (default: auto-select based on model)')
    parser.add_argument('--grad_accum_steps', type=int, default=None,
                        help='Gradient accumulation steps (default: auto-select)')
    parser.add_argument('--train_connector', action='store_true',
                        help='Enable full fine-tuning of vision-language connector (LLaVA only)')
    
    # Dataset arguments
    parser.add_argument('--use_train_subset', action='store_true',
                        help='Use subset of training data')
    parser.add_argument('--train_samples', type=int, default=20000,
                        help='Number of training samples when using subset')
    parser.add_argument('--use_val_subset', action='store_true',
                        help='Use subset of validation data')
    parser.add_argument('--val_samples', type=int, default=5000,
                        help='Number of validation samples when using subset')
    
    args = parser.parse_args()
    
    # Auto-select model name if not provided
    if args.model_name is None:
        if args.model_type == 'llava':
            args.model_name = "llava-hf/llava-1.5-7b-hf"
        elif args.model_type == 'qwen':
            args.model_name = "Qwen/Qwen3-VL-8B-Instruct"
    
    # Validate train_connector argument
    if args.train_connector and args.model_type != 'llava':
        print(f"Warning: --train_connector is only supported for LLaVA model, but model_type is '{args.model_type}'. This flag will be ignored.")
    
    # Set method-specific defaults
    use_deepspeed = args.method in ['lorapro', 'lorapro-loraga']
    optimizer = "adamw_torch" if args.train_connector or not use_deepspeed else "sgd"
    use_loraga = args.method in ['loraga', 'lorapro-loraga']
    
    # Auto-select batch size based on model type
    if args.batch_size is None:
        batch_size = 1
    else:
        batch_size = args.batch_size
    
    if args.grad_accum_steps is None:
        grad_accum_steps = 32 // int(os.getenv("WORLD_SIZE", "1"))
    else:
        grad_accum_steps = args.grad_accum_steps
    
    log.info(f"Set seed to {args.seed}")
    set_seed(args.seed)
    
    # Initialize Wandb
    model_short_name = args.model_name.split('/')[-1]
    connector_suffix = "_connector" if args.train_connector else ""
    wandb.init(
        project=f'{model_short_name}',
        name=f"{model_short_name}_{args.task}_{args.method}_{optimizer}_{args.num_epochs}epochs{connector_suffix}",
        group=f'{args.task.upper()}-Training',
        config=vars(args)
    )
    
    # Load model and processor
    print(f"Loading {args.model_type} model: {args.model_name}")
    model, processor = load_model_and_processor(args.model_type, args.model_name, use_deepspeed)
    
    # Load datasets
    print(f"Loading {args.task} datasets...")
    train_dataset, val_dataset, _ = load_task_datasets(
        task=args.task,
        use_train_subset=args.use_train_subset,
        use_val_subset=args.use_val_subset,
        seed=args.seed,
        train_samples=args.train_samples,
        val_samples=args.val_samples,
    )
    if train_dataset:
        print(f"Train samples: {len(train_dataset)}")
        
    if val_dataset:
        print(f"Val samples: {len(val_dataset)}")
    
    # LoRA-GA gradient estimation
    named_grad = None
    if use_loraga:
        print("\n" + "="*60)
        print("PHASE 1: LoRA-GA Gradient Estimation")
        print("="*60)
        
        grad_dataloader = prepare_gradient_estimation_dataloader(
            train_dataset, processor, task=args.task, batch_size=1, 
            num_samples=32, model_type=args.model_type
        )
        print("Estimating gradients...")
        named_grad = estimate_gradient(
            model=model,
            dataloader=grad_dataloader,
            accelerator=None,
            quant_flag=False,
        )
        print("✓ Gradient estimation complete!")
    
    # Setup LoRA model
    print("\n" + "="*60)
    print(f"PHASE 2: Applying {args.method.upper()} Configuration")
    if args.train_connector and args.model_type == 'llava':
        print("           + Connector Training Enabled")
    print("="*60)
    
    target_modules = ["q_proj", "k_proj", "v_proj"]
    model = setup_lora_model(model, args.method, args.lora_r, args.lora_alpha, 
                             target_modules, named_grad, args.train_connector, args.model_type)
    
    # Print trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n✓ Model configured successfully!")
    print(f"Trainable: {trainable_params:,} / Total: {total_params:,} parameters")
    print(f"({trainable_params/1e6:.3f}M / {total_params/1e6:.3f}M)")
    print("\nConfiguration:")
    model.print_trainable_parameters()
    
    # Print connector training status
    if args.train_connector and args.model_type == 'llava':
        if hasattr(model, 'multi_modal_projector') or (hasattr(model, 'base_model') and hasattr(model.base_model, 'multi_modal_projector')):
            connector = model.multi_modal_projector if hasattr(model, 'multi_modal_projector') else model.base_model.multi_modal_projector
            connector_params = sum(p.numel() for p in connector.parameters() if p.requires_grad)
            print(f"\nConnector (multi_modal_projector) trainable parameters: {connector_params:,} ({connector_params/1e6:.3f}M)")
    
    # Save initial state for LoRA-GA methods
    connector_suffix = "_connector" if args.train_connector else ""
    save_dir = f'./logs/{model_short_name}/{args.task}/{args.method}{connector_suffix}/{optimizer}'
    os.makedirs(save_dir, exist_ok=True)
    
    if use_loraga:
        save_loraga_model_init(model, save_dir=save_dir)
        processor.save_pretrained(save_dir)
        print(f"\n✓ Initial model state saved to: {save_dir}")
    
    # Training arguments
    train_args_dict = {
        'output_dir': f"{args.output_dir}/{model_short_name}_{args.task}_{args.method}{connector_suffix}",
        'logging_dir': "./transformers_logs",
        'do_train': True,
        'num_train_epochs': args.num_epochs,
        'per_device_train_batch_size': batch_size,
        'gradient_accumulation_steps': grad_accum_steps,
        'optim': optimizer,
        'logging_steps': 1,
        'bf16': True,
        'learning_rate': args.lr,
        'weight_decay': 0.,
        'warmup_ratio': 0.03,
        'lr_scheduler_type': "cosine",
        'report_to': "wandb",
        'label_names': ["labels"],
        'ddp_find_unused_parameters': False,
        'do_eval': True,
        'per_device_eval_batch_size': 1,
        'eval_strategy': "steps" if val_dataset else "no",
        'eval_steps': -1,
        'save_strategy': "no",
        'remove_unused_columns': False,
        'gradient_checkpointing': True,
        'max_grad_norm': 1.0,
        'dataloader_num_workers': 0,
        'dataloader_pin_memory': False,
        'seed': args.seed,
        'data_seed': args.seed,
    }
    
    # Add optimizer-specific args
    if optimizer == "adamw_torch":
        train_args_dict['adam_beta1'] = 0.9
        train_args_dict['adam_beta2'] = 0.999
    
    # Add DeepSpeed config for methods that need it
    if use_deepspeed:
        train_args_dict['deepspeed'] = "./deepspeed_zero2.json"
    
    train_args = TrainingArguments(**train_args_dict)
    
    print("\nTraining configuration:")
    print(f"  - Model: {args.model_type} ({model_short_name})")
    print(f"  - Task: {args.task}")
    print(f"  - Method: {args.method}")
    print(f"  - Optimizer: {optimizer}")
    print(f"  - Learning rate: {args.lr}")
    print(f"  - Epochs: {args.num_epochs}")
    print(f"  - LoRA rank: {args.lora_r}")
    print(f"  - LoRA alpha: {args.lora_alpha}")
    print(f"  - Batch size: {batch_size}")
    print(f"  - Gradient accumulation: {grad_accum_steps}")
    if args.train_connector and args.model_type == 'llava':
        print(f"  - Connector training: ENABLED")
    
    # Data collator
    data_collator = VQADataCollator(processor, task=args.task, model_type=args.model_type, max_length=1024 if args.model_type=='llava' else 512)
    
    # Trainer
    trainer = Trainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=processor.tokenizer,
        args=train_args,
        data_collator=data_collator,
    )
    
    # Train
    print("\n" + "="*60)
    print(f"Starting training with {args.method.upper()} on {args.task.upper()}...")
    if args.train_connector and args.model_type == 'llava':
        print("(with connector training)")
    print("="*60)
    trainer.train()
    
    # Save final model
    if use_loraga:
        save_loraga_model_final(model, save_dir=save_dir)
    else:
        model.save_pretrained(save_dir)
    
    processor.save_pretrained(save_dir)
    print(f"\n✓ Final model saved to: {save_dir}")
    
    wandb.finish()
    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()