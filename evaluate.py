"""
Unified evaluation script for vision-language models on VQA v2 and COCO Captions
Supports: zero-shot, LoRA, LoRA-Pro, LoRA-GA, LoRA-Pro+GA
"""

import os
import json
import torch
import argparse
from PIL import Image
from tqdm import tqdm
from peft import PeftModel
from aac_metrics.functional import cider_d
from aac_metrics.utils.tokenization import preprocess_mono_sents, preprocess_mult_sents
from transformers import AutoProcessor, LlavaForConditionalGeneration, Qwen3VLForConditionalGeneration

from data_process import load_task_datasets
from vqa_evaluator import evaluate_vqa_predictions


def load_model(model_path, model_type, is_peft=False, method_name="zero-shot"):
    """Load vision-language model with optional PEFT adapter"""
    print(f"Loading {model_type} {method_name} model from {model_path}...")
    
    base_paths = {'llava': "llava-hf/llava-1.5-7b-hf", 'qwen': "Qwen/Qwen3-VL-8B-Instruct"}
    model_classes = {'llava': LlavaForConditionalGeneration, 'qwen': Qwen3VLForConditionalGeneration}
    
    base_model_path = base_paths[model_type]
    model_class = model_classes[model_type]
    
    if is_peft:
        base_model = model_class.from_pretrained(base_model_path, torch_dtype=torch.bfloat16, device_map="auto")
        model = PeftModel.from_pretrained(base_model, model_path, torch_dtype=torch.bfloat16)
        processor = AutoProcessor.from_pretrained(model_path)
        print(f"Successfully loaded {method_name} adapter")
    else:
        model = model_class.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="auto")
        processor = AutoProcessor.from_pretrained(model_path)
    
    model.eval()
    return model, processor


def generate_predictions_llava(model, processor, dataset, task, coco_reference_map=None):
    """Generate predictions for LLaVA model"""
    predictions, references, ids, skipped = ([] if task == 'coco_captions' else {}), ([] if task == 'coco_captions' else None), [], 0
    
    print(f"Generating predictions for {len(dataset)} samples...")
    
    for idx in tqdm(range(len(dataset))):
        item = dataset[idx]
        
        try:
            image = Image.open(item['image']).convert('RGB') if isinstance(item['image'], str) else item['image'].convert('RGB')
        except Exception as e:
            print(f"\nWarning: Error loading image at index {idx}: {e}")
            skipped += 1
            continue
        
        # Task-specific prompt construction
        if task == 'vqa_v2':
            question_id = item.get('question_id')
            if question_id is None:
                skipped += 1
                continue
            prompt_text = f"Answer the question about the image.\nQuestion: {item['question']}"
        else:  # coco_captions
            prompt_text = "Describe this image in detail."
        
        conversation = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]},
            {"role": "assistant", "content": [{"type": "text", "text": ""}]}
        ]
        
        prompt = processor.apply_chat_template([conversation], add_generation_prompt=False, tokenize=False)[0]
        if "ASSISTANT:" in prompt:
            prompt = prompt.split("ASSISTANT:")[0] + "ASSISTANT:"
        
        inputs = processor(text=prompt, images=image, return_tensors="pt", padding=True).to(model.device)
        
        with torch.no_grad():
            output_ids = model.generate(
                **inputs, max_new_tokens=64, do_sample=False, num_beams=1,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=processor.tokenizer.eos_token_id
            )
        
        generated_text = processor.batch_decode(output_ids, skip_special_tokens=True)[0]
        pred = generated_text.split("ASSISTANT:")[-1].strip() if "ASSISTANT:" in generated_text else generated_text.strip()
        
        if task == 'vqa_v2':
            predictions[question_id] = pred
        else:  # coco_captions
            predictions.append(pred)
            
            # Get image_id
            image_id = item.get('image_id') or item.get('cocoid') or item.get('id', idx)
            ids.append(image_id)
            
            # Get all 5 reference captions from the reference map
            if coco_reference_map and image_id in coco_reference_map:
                ref_captions = coco_reference_map[image_id]
            else:
                # Fallback to captions in current item
                captions = item.get('caption') or item.get('captions', [])
                if isinstance(captions, str):
                    captions = [captions]
                ref_captions = captions
            
            references.append(ref_captions)
    
    if skipped > 0:
        print(f"\nSkipped {skipped} samples due to errors")
    
    return (predictions, references, ids) if task == 'coco_captions' else (predictions, None, None)


def generate_predictions_qwen(model, processor, dataset, task, coco_reference_map=None):
    """Generate predictions for Qwen3-VL model"""
    predictions, references, ids, skipped = ([] if task == 'coco_captions' else {}), ([] if task == 'coco_captions' else None), [], 0
    
    print(f"Generating predictions for {len(dataset)} samples...")
    
    for idx in tqdm(range(len(dataset))):
        item = dataset[idx]
        
        try:
            image = Image.open(item['image']).convert('RGB') if isinstance(item['image'], str) else item['image'].convert('RGB')
        except Exception as e:
            print(f"\nWarning: Error loading image at index {idx}: {e}")
            skipped += 1
            continue
        
        # Task-specific prompt construction
        if task == 'vqa_v2':
            question_id = item.get('question_id')
            if question_id is None:
                skipped += 1
                continue
            prompt_text = f"Answer the question about the image.\nQuestion: {item['question']}"
        else:  # coco_captions
            prompt_text = "Describe this image in detail."
        
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt_text}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=prompt, images=image, return_tensors="pt", padding=True).to(model.device)
        
        with torch.no_grad():
            output_ids = model.generate(
                **inputs, max_new_tokens=64, do_sample=False, num_beams=1,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=processor.tokenizer.eos_token_id
            )
        
        input_length = inputs['input_ids'].shape[1]
        generated_ids = output_ids[:, input_length:]
        pred = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        
        if task == 'vqa_v2':
            predictions[question_id] = pred
        else:  # coco_captions
            predictions.append(pred)
            
            # Get image_id
            image_id = item.get('image_id') or item.get('cocoid') or item.get('id', idx)
            ids.append(image_id)
            
            # Get all 5 reference captions from the reference map
            if coco_reference_map and image_id in coco_reference_map:
                ref_captions = coco_reference_map[image_id]
            else:
                # Fallback to captions in current item
                captions = item.get('caption') or item.get('captions', [])
                if isinstance(captions, str):
                    captions = [captions]
                ref_captions = captions
            
            references.append(ref_captions)
    
    if skipped > 0:
        print(f"\nSkipped {skipped} samples due to errors")
    
    return (predictions, references, ids) if task == 'coco_captions' else (predictions, None, None)


def generate_predictions(model, processor, dataset, model_type, task, coco_reference_map=None):
    """Route to appropriate prediction function"""
    if model_type == 'llava':
        return generate_predictions_llava(model, processor, dataset, task, coco_reference_map)
    else:
        return generate_predictions_qwen(model, processor, dataset, task, coco_reference_map)


def evaluate_coco(candidates, mult_references):
    """Evaluate COCO Captions using CIDEr-D metric"""    
    print("\nPreprocessing with PTBTokenizer...")
    candidates = [str(c).replace('\n', ' ').replace('\r', ' ').strip() for c in candidates]
    candidates_processed = preprocess_mono_sents(candidates)
    mult_references = [[str(ref).replace('\n', ' ').replace('\r', ' ').strip() for ref in refs] for refs in mult_references]
    references_processed = preprocess_mult_sents(mult_references)
    
    print("Computing CIDEr-D...")
    cider_corpus, _ = cider_d(candidates_processed, references_processed)
    
    return {'cider_d': cider_corpus['cider_d'].item()}


def evaluate_vqa(predictions_dict, val_dataset):
    """Evaluate VQA using official VQA accuracy metric"""
    return evaluate_vqa_predictions(predictions_dict, val_dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, required=True, choices=['vqa_v2', 'coco_captions'],
                       help="Evaluation task: vqa_v2 or coco_captions")
    parser.add_argument("--model_type", type=str, required=True, choices=['llava', 'qwen'],
                       help="Model type: llava or qwen")
    parser.add_argument("--methods", type=str, nargs='+',
                       default=['zero-shot', 'lora', 'lorapro', 'loraga', 'lorapro-loraga'],
                       choices=['zero-shot', 'lora', 'lorapro', 'loraga', 'lorapro-loraga'],
                       help="Methods to evaluate")
    parser.add_argument('--connector', action='store_true',
                        help='Use connector module (if applicable)')
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    # Arguments for load_task_datasets
    parser.add_argument("--use_val_subset", action='store_true', 
                       help="Use subset of validation data")
    parser.add_argument("--val_samples", type=int, default=5000, 
                       help="Number of unique images for COCO or total samples for VQA")
    
    args = parser.parse_args()
    
    # Set output directory
    output_dir = f"./evaluation_results/{args.model_type}_{args.task}"
    os.makedirs(output_dir, exist_ok=True)
    
    # Load dataset using load_task_datasets from data_process.py
    print(f"Loading {args.task} dataset...")
    _, val_dataset, coco_reference_map = load_task_datasets(
        task=args.task,
        use_train_subset=False,
        use_val_subset=args.use_val_subset,
        seed=args.seed,
        val_samples=args.val_samples,
    )
    
    print(f"Evaluating on {len(val_dataset)} samples")
    if args.task == 'coco_captions':
        if coco_reference_map:
            print(f"COCO reference map contains {len(coco_reference_map)} unique images")
            # Count unique images in val_dataset
            unique_images = set()
            for i in range(len(val_dataset)):
                item = val_dataset[i]
                image_id = item.get('image_id') or item.get('cocoid') or item.get('id')
                if image_id:
                    unique_images.add(image_id)
            print(f"Validation dataset contains {len(unique_images)} unique images")
    
    # Model configurations
    base_paths = {'llava': "llava-hf/llava-1.5-7b-hf", 'qwen': "Qwen/Qwen3-VL-8B-Instruct"}
    base_model_path = base_paths[args.model_type]
    model_short_name = base_model_path.split('/')[-1]
    
    connector_suffix = ""
    if args.connector:
        connector_suffix = "_connector"
    
    # Default optimizer per method (empty means no optimizer segment in path)
    optimizers = {
        'lora': 'adamw_torch',
        'lorapro': 'sgd',
        'loraga': 'adamw_torch',
        'lorapro-loraga': 'sgd'
    }
    
    # If connector is used, force all optimizer folders to adamw_torch
    if args.connector:
        for k in optimizers:
            optimizers[k] = 'adamw_torch'
    
    model_configs = {
        'zero-shot': {'path': base_model_path, 'is_peft': False},
        'lora': {'path': f"./logs/{model_short_name}/{args.task}/lora{connector_suffix}/{optimizers['lora']}", 'is_peft': True},
        'lorapro': {'path': f"./logs/{model_short_name}/{args.task}/lorapro{connector_suffix}/{optimizers['lorapro']}", 'is_peft': True},
        'loraga': {'path': f"./logs/{model_short_name}/{args.task}/loraga{connector_suffix}/{optimizers['loraga']}", 'is_peft': True},
        'lorapro-loraga': {'path': f"./logs/{model_short_name}/{args.task}/lorapro-loraga{connector_suffix}/{optimizers['lorapro-loraga']}", 'is_peft': True}
    }
    
    results_summary = {}
    
    # Evaluate each method
    for method_name in args.methods:
        print("\n" + "="*70)
        print(f"Evaluating {args.model_type.upper()} - {method_name.upper()} on {args.task.upper()}")
        print("="*70)
        
        config = model_configs[method_name]
        model, processor = load_model(config['path'], args.model_type, config['is_peft'], method_name)
        method_name += connector_suffix
        
        if processor.tokenizer.pad_token is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
        
        # Generate predictions
        predictions, references, ids = generate_predictions(
            model, processor, val_dataset, args.model_type, args.task, 
            coco_reference_map=coco_reference_map
        )
        
        # Evaluate
        if args.task == 'coco_captions':
            print(f"\nGenerated {len(predictions)} predictions for {len(set(ids))} unique images")
            
            # Verify reference caption counts
            ref_counts = [len(r) for r in references]
            print(f"Reference captions per image - Min: {min(ref_counts)}, Max: {max(ref_counts)}, Avg: {sum(ref_counts)/len(ref_counts):.1f}")
            
            # Show sample predictions with all reference captions
            for i, (p, r, img_id) in enumerate(zip(predictions[:3], references[:3], ids[:3])):
                print(f"\nSample {i+1} (Image ID: {img_id}):")
                print(f"  Prediction: {p}")
                print(f"  References ({len(r)} captions):")
                for j, ref in enumerate(r, 1):
                    print(f"    {j}. {ref}")
            
            eval_results = evaluate_coco(predictions, references)
            results_summary[method_name] = {
                'num_evaluated': len(predictions),
                'num_unique_images': len(set(ids)),
                'cider_d': eval_results['cider_d'],
                'sample_predictions': [
                    {'image_id': img_id, 'predicted_caption': pred, 'reference_captions': refs}
                    for img_id, pred, refs in list(zip(ids, predictions, references))[:10]
                ]
            }
        else:  # vqa_v2
            eval_results = evaluate_vqa(predictions, val_dataset)
            results_summary[method_name] = {
                'accuracy': eval_results['overall'],
                'num_evaluated': eval_results['num_evaluated'],
                'detailed_metrics': eval_results
            }
        
        del model
        torch.cuda.empty_cache()
    
    # Print summary
    print("\n" + "="*70)
    print(f"EVALUATION SUMMARY - {args.model_type.upper()} on {args.task.upper()}")
    print("="*70)
    
    for method_name, method_results in results_summary.items():
        print(f"\n{method_name.upper()}:")
        if args.task == 'coco_captions':
            print(f"  Evaluated on {method_results['num_unique_images']} unique images")
            print(f"  CIDEr-D: {method_results['cider_d']:.4f}")
        else:
            print(f"  Evaluated on {method_results['num_evaluated']} samples")
            print(f"  Accuracy: {method_results['accuracy']:.2f}")
    
    # Comparative analysis
    if len(results_summary) > 1:
        print("\n" + "="*70)
        print("COMPARATIVE ANALYSIS")
        print("="*70)
        
        metric_key = 'cider_d' if args.task == 'coco_captions' else 'accuracy'
        
        if 'zero-shot' in results_summary and 'lora' in results_summary:
            baseline = results_summary['zero-shot'][metric_key]
            lora_score = results_summary['lora'][metric_key]
            fmt = ".4f" if args.task == 'coco_captions' else ".2f"
            print(f"LoRA vs Zero-shot: {lora_score - baseline:+{fmt}}")
        
        if 'lora' in results_summary:
            lora_score = results_summary['lora'][metric_key]
            for method in ['lorapro', 'loraga', 'lorapro-loraga']:
                if method in results_summary:
                    method_score = results_summary[method][metric_key]
                    method_label = method.replace('lorapro-loraga', 'LoRA-Pro+GA').replace('lorapro', 'LoRA-Pro').replace('loraga', 'LoRA-GA')
                    fmt = ".4f" if args.task == 'coco_captions' else ".2f"
                    print(f"{method_label} vs LoRA: {method_score - lora_score:+{fmt}}")
    
    # Save results
    methods = "_".join(results_summary.keys())
    summary_file = os.path.join(output_dir, f"{methods}_evaluation_summary.json")
    with open(summary_file, 'w') as f:
        json.dump(results_summary, f, indent=2)
    print(f"\nComplete results saved to {summary_file}")


if __name__ == "__main__":
    main()