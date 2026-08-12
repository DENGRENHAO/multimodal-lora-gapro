import os
os.environ["FSSPEC_TIMEOUT"] = "600"

import aiohttp
from torch.utils.data import DataLoader
from datasets import load_dataset
from PIL import Image
from tqdm.auto import tqdm

def load_task_datasets(task: str, use_train_subset: bool, use_val_subset: bool, seed: int, train_samples: int = 20000, val_samples: int = 5000):
    """
    Load datasets using streaming to avoid full extraction.
    For COCO Captions, also returns a reference map for evaluation.
    For validation, ensures unique images (cocoids) are selected.
    """
    load_kwargs = {
        "trust_remote_code": True, 
        "storage_options": {'client_kwargs': {'timeout': aiohttp.ClientTimeout(total=3600)}}
    }
    
    train_ds = None
    val_ds = None
    coco_reference_map = None
    
    if task == "vqa_v2":
        ds = load_dataset("HuggingFaceM4/VQAv2", **load_kwargs)
        if use_train_subset:
            train_ds = ds["train"]
        if use_val_subset:
            val_ds = ds["validation"]
    elif task == "coco_captions":
        ds = load_dataset("jxie/coco_captions", "default", **load_kwargs)
        if use_train_subset:
            train_ds = ds["train"]
        if use_val_subset:
            # First, build reference map from full validation set
            print("Building COCO reference map from full validation dataset...")
            full_val_ds = ds["validation"]
            coco_reference_map = build_coco_reference_map(full_val_ds)
            print(f"Reference map built with {len(coco_reference_map)} unique images")
            
            # Select unique images for validation
            print(f"Selecting {val_samples} unique images from validation set...")
            val_ds = select_unique_images(ds["validation"], coco_reference_map, val_samples, seed)
            print(f"Selected {len(val_ds)} samples representing {val_samples} unique images")
    else:
        raise ValueError(f"Unknown task: {task}")
    
    if use_train_subset:
        train_ds = train_ds.shuffle(seed=seed).select(range(train_samples))
    
    if use_val_subset and task != "coco_captions":
        val_ds = val_ds.shuffle(seed=seed).select(range(val_samples)) 
    
    return train_ds, val_ds, coco_reference_map


def build_coco_reference_map(dataset):
    """
    Build a map from image_id to all reference captions.
    Returns: dict mapping image_id -> list of captions
    """
    reference_map = {}
    
    print(f"Processing {len(dataset)} samples to build reference map...")
    for item in tqdm(dataset, total=len(dataset), desc="Building COCO reference map"):
        # Get image_id (try multiple possible field names)
        image_id = item.get('image_id') or item.get('cocoid') or item.get('id')
        if image_id is None:
            continue

        # Get caption
        caption_data = item.get('caption') or item.get('captions')
        if caption_data is None:
            continue

        # Handle different caption formats
        if isinstance(caption_data, list):
            captions = [c.strip() for c in caption_data]
        else:
            captions = [caption_data.strip()]

        # Add to reference map
        if image_id not in reference_map:
            reference_map[image_id] = []
        reference_map[image_id].extend(captions)
    
    # Remove duplicates for each image
    for image_id in reference_map:
        reference_map[image_id] = list(set(reference_map[image_id]))
    
    return reference_map


def select_unique_images(dataset, reference_map, num_images, seed):
    """
    Select one sample for each unique image (cocoid).
    
    Args:
        dataset: The validation dataset
        reference_map: Dictionary mapping image_id to captions
        num_images: Number of unique images to select
        seed: Random seed for reproducibility
    
    Returns:
        Dataset with one sample per unique image
    """
    import random
    random.seed(seed)
    
    # Get list of unique image IDs from reference map
    unique_image_ids = list(reference_map.keys())
    
    # Shuffle and select the desired number of unique images
    random.shuffle(unique_image_ids)
    selected_image_ids = set(unique_image_ids[:num_images])
    
    print(f"Selected {len(selected_image_ids)} unique image IDs")
    
    # Find the first sample for each selected image ID
    selected_indices = []
    seen_image_ids = set()
    
    for idx in tqdm(range(len(dataset)), desc="Finding samples for unique images"):
        item = dataset[idx]
        image_id = item.get('image_id') or item.get('cocoid') or item.get('id')
        
        if image_id in selected_image_ids and image_id not in seen_image_ids:
            selected_indices.append(idx)
            seen_image_ids.add(image_id)
            
            # Stop if we found all images
            if len(seen_image_ids) == len(selected_image_ids):
                break
    
    print(f"Found {len(selected_indices)} samples for {len(seen_image_ids)} unique images")
    
    # Return the selected subset
    return dataset.select(selected_indices)


class VQADataCollator:
    """Data collator for VQA/Captioning - supports both LLaVA and Qwen3-VL"""
    def __init__(self, processor, task='vqa_v2', max_length=1024, model_type='llava'):
        self.processor = processor
        self.task = task
        self.max_length = max_length
        self.model_type = model_type  # 'llava' or 'qwen'
        self.eos_token = processor.tokenizer.eos_token or ""
        
        # Get special token IDs for masking
        self.pad_token_id = processor.tokenizer.pad_token_id
        self.image_token_id = processor.tokenizer.convert_tokens_to_ids(
            processor.tokenizer.image_token
        ) if hasattr(processor.tokenizer, 'image_token') else None
    
    def __call__(self, features):
        if self.model_type == 'qwen':
            return self._collate_qwen(features)
        else:
            return self._collate_llava(features)
    
    def _collate_qwen(self, features):
        """Collate function for Qwen3-VL"""
        import torch
        import random
        import numpy as np
        
        torch.manual_seed(42)
        random.seed(42)
        np.random.seed(42)
        
        batch_messages = []
        question_ids = []
        
        for f in features:
            # Load image
            try:
                if 'image' in f:
                    if isinstance(f['image'], str):
                        img = Image.open(f['image']).convert('RGB')
                    else:
                        img = f['image'].convert('RGB')
                else:
                    raise ValueError("No image field found")
            except Exception as e:
                print(f"Error loading image: {e}")
                img = Image.new('RGB', (224, 224), color='white')
            
            # Build conversation based on task
            if self.task == 'vqa_v2':
                question = f['question']
                answer = f['multiple_choice_answer'].strip()
                
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {"type": "text", "text": f"Answer the question about the image.\nQuestion: {question}"},
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": answer},
                        ],
                    }
                ]
                
                if 'question_id' in f:
                    question_ids.append(f['question_id'])
                    
            elif self.task == 'coco_captions':
                caption_data = f['caption']
                if isinstance(caption_data, list):
                    caption = caption_data[0].strip()
                else:
                    caption = caption_data.strip()
                
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {"type": "text", "text": "Describe the image."},
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": caption},
                        ],
                    }
                ]
            else:
                raise ValueError(f"Unknown task: {self.task}")
            
            batch_messages.append(messages)
        
        # Process batch with Qwen3-VL processor
        batch = self.processor(
            text=[
                self.processor.apply_chat_template(
                    msg, 
                    tokenize=False, 
                    add_generation_prompt=False
                ) 
                for msg in batch_messages
            ],
            images=[msg[0]["content"][0]["image"] for msg in batch_messages],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        # Create labels (mask user prompts)
        labels = batch["input_ids"].clone()
        
        for i, msg in enumerate(batch_messages):
            # Create prompt-only version (without assistant response)
            prompt_messages = [msg[0]]  # Only user message
            prompt_text = self.processor.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True
            )
            
            # Process the prompt to get proper tokens including image tokens
            prompt_inputs = self.processor(
                text=prompt_text,
                images=msg[0]["content"][0]["image"],
                return_tensors="pt"
            )
            
            prompt_length = prompt_inputs["input_ids"].shape[1]
            
            # Mask prompt tokens
            labels[i, :prompt_length] = -100
        
        # Mask padding tokens
        labels[batch["attention_mask"] == 0] = -100
        
        batch["labels"] = labels
        
        if question_ids:
            batch["question_ids"] = question_ids
        
        return batch
    
    def _collate_llava(self, features):
        """Collate function for LLaVA"""
        images = []
        conversations = []
        question_ids = []
        
        for f in features:
            # Load image
            try:
                if 'image' in f:
                    if isinstance(f['image'], str):
                        img = Image.open(f['image']).convert('RGB')
                    else:
                        img = f['image'].convert('RGB')
                else:
                    raise ValueError("No image field found")
                images.append(img)
            except Exception as e:
                print(f"Error loading image: {e}")
                images.append(Image.new('RGB', (224, 224), color='white'))
            
            # Build conversation based on task
            if self.task == 'vqa_v2':
                question = f['question']
                answer = f['multiple_choice_answer'].strip()
                
                conversation = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": f"Answer the question about the image.\nQuestion: {question}"}
                        ]
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": answer + self.eos_token}]
                    }
                ]
                
                if 'question_id' in f:
                    question_ids.append(f['question_id'])
                    
            elif self.task == 'coco_captions':
                caption_data = f['caption']
                if isinstance(caption_data, list):
                    caption = caption_data[0].strip()
                else:
                    caption = caption_data.strip()
                
                conversation = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": "Describe the image."}
                        ]
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": caption + self.eos_token}]
                    }
                ]
            else:
                raise ValueError(f"Unknown task: {self.task}")
            
            conversations.append(conversation)
        
        # Apply chat template
        prompts = self.processor.apply_chat_template(
            conversations,
            add_generation_prompt=False,
            tokenize=False,
        )
        
        # Process batch
        batch = self.processor(
            images=images,
            text=prompts,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        images.clear()
        
        # Create labels
        input_ids = batch["input_ids"]
        labels = input_ids.clone()
        
        # 1) Mask padding tokens
        if self.pad_token_id is not None:
            labels[labels == self.pad_token_id] = -100
        
        # 2) Mask image tokens
        if self.image_token_id is not None:
            labels[labels == self.image_token_id] = -100
        
        # 3) Mask user prompt (only train on assistant response)
        assistant_marker = "ASSISTANT:"
        assistant_tokens = self.processor.tokenizer.encode(
            assistant_marker, add_special_tokens=False
        )
        
        B, L = labels.size()
        for i in range(B):
            seq = input_ids[i].tolist()
            
            # Find assistant marker
            start_idx = None
            for s in range(L - len(assistant_tokens) + 1):
                if seq[s:s + len(assistant_tokens)] == assistant_tokens:
                    start_idx = s + len(assistant_tokens)
                    break
            
            if start_idx is not None:
                # Mask everything before assistant response
                labels[i, :start_idx] = -100
                
                # Optionally cut after EOS
                eos_id = self.processor.tokenizer.eos_token_id
                if eos_id is not None:
                    eos_positions = [idx for idx, tok in enumerate(seq) if tok == eos_id]
                    if eos_positions:
                        last_eos = eos_positions[-1]
                        labels[i, last_eos + 1:] = -100
            else:
                # If marker not found, mask everything (safety)
                labels[i, :] = -100
        
        batch["labels"] = labels
        
        if question_ids:
            batch["question_ids"] = question_ids
        
        return batch


def prepare_gradient_estimation_dataloader(train_dataset, processor, task='vqa_v2', 
                                           batch_size=1, num_samples=32, model_type='llava'):
    """Prepare dataloader for LoRA-GA gradient estimation"""
    import random
    
    if len(train_dataset) > num_samples:
        indices = random.sample(range(len(train_dataset)), num_samples)
        grad_dataset = train_dataset.select(indices)
    else:
        grad_dataset = train_dataset
    
    data_collator = VQADataCollator(processor, task=task, model_type=model_type)
    
    dataloader = DataLoader(
        grad_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=data_collator,
        num_workers=0,
        pin_memory=False
    )
    
    return dataloader