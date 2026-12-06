import sys
import torch
import pandas as pd
import numpy as np
import re
import json
import torch.nn as nn
from typing import List, Tuple, Dict, Optional

# Import your model class (Ensure rnn.py is in the same folder)
try:
    from rnn import MazeRNN
except ImportError:
    print("Error: rnn.py not found. Please make sure rnn.py contains the MazeRNN class.")
    sys.exit(1)

# ==========================================
# 1. CONSTANTS & HELPERS
# ==========================================

COORD_RE = re.compile(r'^\(\s*(\d+)\s*,\s*(\d+)\s*\)$')

STR_TO_INT = {
    '<PAD>': 0, '<UNK>': 1, '<ADJLIST_START>': 2, '<ADJLIST_END>': 3, 
    '<ORIGIN_START>': 4, '<ORIGIN_END>': 5, '<TARGET_START>': 6, '<TARGET_END>': 7, 
    '<PATH_START>': 8, '<PATH_END>': 9, '<-->': 10, ';': 11, 
    '(0,0)': 12, '(0,1)': 13, '(0,2)': 14, '(0,3)': 15, '(0,4)': 16, '(0,5)': 17, 
    '(1,0)': 18, '(1,1)': 19, '(1,2)': 20, '(1,3)': 21, '(1,4)': 22, '(1,5)': 23, 
    '(2,0)': 24, '(2,1)': 25, '(2,2)': 26, '(2,3)': 27, '(2,4)': 28, '(2,5)': 29, 
    '(3,0)': 30, '(3,1)': 31, '(3,2)': 32, '(3,3)': 33, '(3,4)': 34, '(3,5)': 35, 
    '(4,0)': 36, '(4,1)': 37, '(4,2)': 38, '(4,3)': 39, '(4,4)': 40, '(4,5)': 41, 
    '(5,0)': 42, '(5,1)': 43, '(5,2)': 44, '(5,3)': 45, '(5,4)': 46, '(5,5)': 47, 
    'forkless': 48, 'forked': 49
}

INT_TO_STR = {
    0: '<PAD>', 1: '<UNK>', 2: '<ADJLIST_START>', 3: '<ADJLIST_END>', 
    4: '<ORIGIN_START>', 5: '<ORIGIN_END>', 6: '<TARGET_START>', 7: '<TARGET_END>', 
    8: '<PATH_START>', 9: '<PATH_END>', 10: '<-->', 11: ';', 
    12: '(0,0)', 13: '(0,1)', 14: '(0,2)', 15: '(0,3)', 16: '(0,4)', 17: '(0,5)', 
    18: '(1,0)', 19: '(1,1)', 20: '(1,2)', 21: '(1,3)', 22: '(1,4)', 23: '(1,5)', 
    24: '(2,0)', 25: '(2,1)', 26: '(2,2)', 27: '(2,3)', 28: '(2,4)', 29: '(2,5)', 
    30: '(3,0)', 31: '(3,1)', 32: '(3,2)', 33: '(3,3)', 34: '(3,4)', 35: '(3,5)', 
    36: '(4,0)', 37: '(4,1)', 38: '(4,2)', 39: '(4,3)', 40: '(4,4)', 41: '(4,5)', 
    42: '(5,0)', 43: '(5,1)', 44: '(5,2)', 45: '(5,3)', 46: '(5,4)', 47: '(5,5)', 
    48: 'forkless', 49: 'forked'
}

def parse_token_list(s: str) -> List[str]:
    if not isinstance(s, str): return []
    s = s.strip()
    if s.startswith("[") and s.endswith("]"): s_inner = s[1:-1].strip()
    else: s_inner = s
    s_inner = re.sub(r"'([^']*)'", r'"\1"', s_inner)
    try: return [str(x).strip() for x in json.loads("[" + s_inner + "]")]
    except: return []

def coord_to_token(token: str) -> str:
    if COORD_RE.match(token): return token.strip()
    return token

def tokenize_sequence_list(seq_tokens: List[str], str_to_int: Dict[str,int]) -> List[int]:
    expanded = []
    for tok in seq_tokens:
        expanded.append(coord_to_token(tok))
    unk_id = str_to_int.get("<UNK>")
    ids = [str_to_int.get(t, unk_id) for t in expanded]
    return ids 

# ==========================================
# 2. MAIN EXECUTION
# ==========================================
if __name__ == '__main__':
    # Fallback for testing, remove or ensure args provided
    if len(sys.argv) < 5:
        print("Usage: python eval.py <model_path> <model_type> <data_path> <output_path>")
        sys.exit(1)

    model_path = sys.argv[1]
    data_path  = sys.argv[3]
    output_path = sys.argv[4]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. Load Data
    DATA = pd.read_csv(data_path)
    
    pad_idx = STR_TO_INT["<PAD>"]
    path_start_idx = STR_TO_INT["<PATH_START>"]
    path_end_idx = STR_TO_INT["<PATH_END>"]
    vocab_size = len(STR_TO_INT)

    # 2. Load Model
    model = MazeRNN(
        vocab_size=vocab_size,
        pad_idx=pad_idx,
        path_start_idx=path_start_idx,
        path_end_idx=path_end_idx,
        embed_dim=128,
        hidden_dim=512,
        enc_layers=2,
        dec_layers=2,
        dropout=0.0,
        device=device
    ).to(device)

    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state' in checkpoint:
        model.load_state_dict(checkpoint['model_state'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()

    # 3. Inference
    print("Generating predictions...")
    output_paths = []
    
    # Pre-parse inputs
    input_seqs_lists = DATA["input_sequence"].astype(str).apply(parse_token_list).tolist()
    BATCH_SIZE = 32
    
    with torch.no_grad():
        for i in range(0, len(input_seqs_lists), BATCH_SIZE):
            batch_raw = input_seqs_lists[i : i + BATCH_SIZE]
            
            # Tokenize
            batch_ids = [tokenize_sequence_list(seq, STR_TO_INT) for seq in batch_raw]
            
            lengths = [len(x) for x in batch_ids]
            max_len = max(lengths) if lengths else 0
            
            if max_len == 0:
                output_paths.extend(["[]"] * len(batch_raw))
                continue

            # Pad
            padded_batch = torch.full((len(batch_ids), max_len), pad_idx, dtype=torch.long)
            for j, seq in enumerate(batch_ids):
                if len(seq) > 0:
                    padded_batch[j, :len(seq)] = torch.tensor(seq, dtype=torch.long)
            
            padded_batch = padded_batch.to(device)
            lengths_tensor = torch.tensor(lengths, dtype=torch.long).to(device)
            # Forward Pass
            dummy_target = torch.full((padded_batch.size(0), 1), path_start_idx, dtype=torch.long, device=device)
            logits, _ = model(
                input_ids=padded_batch, 
                input_lengths=lengths_tensor, 
                target_ids=dummy_target, 
                max_target_len=60, 
                teacher_forcing_prob=0.0
            )
            
            preds = logits.argmax(dim=-1)
            
            # Decode
            for j in range(preds.size(0)):
                tokens = []
                for uid in preds[j].cpu().tolist():
                    t = INT_TO_STR.get(uid, "<UNK>")
                    if t == "<PATH_END>" or t == "<PAD>":
                        break
                    tokens.append(t)
                output_paths.append(str(tokens))

    # 4. Save Output
    DATA['output_path'] = output_paths
    output_df = DATA[['input_sequence', 'output_path']] if 'input_sequence' in DATA.columns else DATA
    
    output_df.to_csv(output_path, index=False)
