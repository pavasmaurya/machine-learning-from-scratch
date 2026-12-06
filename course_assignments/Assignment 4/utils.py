import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import List, Dict, Any

def calculate_exact_match(predicted_seqs: List[List[int]], 
                          truth_seqs: List[List[int]], 
                          ignore_idx: int) -> float:
    """
    Computes Sequence Accuracy: 1.0 if the entire path matches, 0.0 otherwise.
    """
    assert len(predicted_seqs) == len(truth_seqs), "Batch sizes do not match"
    
    match_count = 0
    total_samples = len(predicted_seqs)
    
    if total_samples == 0:
        return 0.0
    
    for pred_row, truth_row in zip(predicted_seqs, truth_seqs):
        # Filter out padding tokens to compare only the actual path
        clean_pred = [x for x in pred_row if x != ignore_idx]
        clean_truth = [x for x in truth_row if x != ignore_idx]
        
        # Exact list comparison
        if clean_pred == clean_truth:
            match_count += 1
            
    return match_count / total_samples


def calculate_token_f1(predicted_seqs: List[List[int]], 
                       truth_seqs: List[List[int]], 
                       ignore_idx: int) -> Dict[str, float]:
    """
    Computes token-level Precision, Recall, and F1 based on positional matches.
    """
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    
    for pred_row, truth_row in zip(predicted_seqs, truth_seqs):
        # clean the sequences
        p_clean = [x for x in pred_row if x != ignore_idx]
        t_clean = [x for x in truth_row if x != ignore_idx]
        
        len_p = len(p_clean)
        len_t = len(t_clean)
        min_len = min(len_p, len_t)
        
        # 1. Compare overlapping positions (Positional Accuracy)
        for i in range(min_len):
            if p_clean[i] == t_clean[i]:
                true_positives += 1
            else:
                # Mismatch at specific index: 
                # The model predicted X but should have been Y.
                # This counts as a False Positive (predicted X incorrectly)
                # AND a False Negative (missed Y)
                false_positives += 1
                false_negatives += 1
                
        # 2. Handle Length Mismatches
        # If prediction is longer, all extra tokens are False Positives
        if len_p > len_t:
            false_positives += (len_p - len_t)
            
        # If truth is longer, all missed tokens are False Negatives
        if len_t > len_p:
            false_negatives += (len_t - len_p)

    # Compute Macro Metrics
    epsilon = 1e-12 # avoid division by zero
    
    precision = true_positives / (true_positives + false_positives + epsilon)
    recall = true_positives / (true_positives + false_negatives + epsilon)
    f1 = 2 * (precision * recall) / (precision + recall + epsilon)
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def evaluate_model(model: nn.Module,
                   data_loader: DataLoader,
                   padding_token: int,
                   eos_token: int,
                   device: torch.device,
                   max_generate_len: int = 60) -> Dict[str, float]:
    model.eval()
    accumulated_preds = []
    accumulated_truths = []
    
    with torch.no_grad():
        for maze_input_batch, maze_input_lens, correct_path_batch, correct_path_lens in data_loader:
            maze_input_batch = maze_input_batch.to(device)
            maze_input_lens = maze_input_lens.to(device)
            correct_path_batch = correct_path_batch.to(device)
            
            # Run Inference
            logits, _ = model(
                input_ids=maze_input_batch,
                input_lengths=maze_input_lens,
                target_ids=correct_path_batch,
                max_target_len=max_generate_len, 
                teacher_forcing_prob=0.0 
            )
            
            predicted_ids = logits.argmax(dim=-1)
            
            for i in range(predicted_ids.size(0)):
                pred_list = predicted_ids[i].cpu().tolist()
                
                # SCENARIO B FIX: Use the full truth (do not skip index 0)
                # Truth is [(0,3), (0,4) ... <PATH_END>]
                raw_truth = correct_path_batch[i].cpu().tolist()
                
                clean_truth = []
                for t in raw_truth:
                    if t == eos_token: break 
                    if t == padding_token: break
                    clean_truth.append(t)
                
                clean_pred = []
                for t in pred_list:
                    if t == eos_token: break
                    clean_pred.append(t)
                
                accumulated_preds.append(clean_pred)
                accumulated_truths.append(clean_truth)
                
    seq_acc = calculate_exact_match(accumulated_preds, accumulated_truths, padding_token)
    token_metrics = calculate_token_f1(accumulated_preds, accumulated_truths, padding_token)
    
    return {
        'sequence_accuracy': seq_acc,
        'token_precision': token_metrics['precision'],
        'token_recall': token_metrics['recall'],
        'token_f1': token_metrics['f1']
    }