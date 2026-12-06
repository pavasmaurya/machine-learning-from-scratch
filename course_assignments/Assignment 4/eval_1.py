import sys
import torch
import pandas as pd
import numpy as np
import math
import torch.nn as nn
import os
from typing import List, Dict, Optional
from transformerCollab import PositionalEncoding, MazeTransformer

# ==========================================
# 1. HARDCODED VOCABULARY
# ==========================================
# Derived directly from your training session output
VOCAB= {
    '<PAD>': 0, 
    '<SOS>': 1, 
    '<EOS>': 2, 
    '<ADJLIST_START>': 3, 
    '(3,5)': 4, 
    '<-->': 5, 
    '(2,5)': 6, 
    ';': 7, 
    '(3,2)': 8, 
    '(3,3)': 9, 
    '(3,4)': 10, 
    '(0,4)': 11, 
    '(1,4)': 12, 
    '(2,3)': 13, 
    '(2,4)': 14, 
    '(1,5)': 15, 
    '(0,1)': 16, 
    '(0,0)': 17, 
    '(0,2)': 18, 
    '(2,2)': 19, 
    '(1,3)': 20, 
    '(1,0)': 21, 
    '(1,2)': 22, 
    '(0,3)': 23, 
    '<ADJLIST_END>': 24, 
    '<ORIGIN_START>': 25, 
    '<ORIGIN_END>': 26, 
    '<TARGET_START>': 27, 
    '<TARGET_END>': 28, 
    '<PATH_START>': 29, 
    '<DIST_1>': 30, 
    '(5,4)': 31, 
    '(5,3)': 32, 
    '(5,2)': 33, 
    '(3,1)': 34, 
    '(3,0)': 35, 
    '(4,0)': 36, 
    '(5,0)': 37, 
    '(4,2)': 38, 
    '(4,1)': 39, 
    '(5,5)': 40, 
    '(4,5)': 41, 
    '(2,1)': 42, 
    '(2,0)': 43, 
    '(5,1)': 44, 
    '(0,5)': 45, 
    '(4,4)': 46, 
    '(4,3)': 47, 
    '(1,1)': 48, 
    '<DIST_4>': 49, 
    '<DIST_8>': 50, 
    '<DIST_2>': 51, 
    '<DIST_7>': 52, 
    '<DIST_6>': 53, 
    '<DIST_3>': 54, 
    '<DIST_5>': 55, 
    '<DIST_10>': 56, 
    '<DIST_9>': 57, 
    '<PATH_END>': 58
}

def getManhattanDistToken(originToken, targetToken):
    try:
        p1 = eval(originToken)
        p2 = eval(targetToken)
        dist = abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])
        return f'<DIST_{dist}>'
    except:
        return '<DIST_UNK>'

def preprocess_input_seq(seq_str: str) -> List[str]:
    """Parses input string list and appends distance token like training."""
    try:
        # Use python's eval to parse the string representation of the list
        token_list = eval(seq_str)
        
        # Add Manhattan Distance Token (Same logic as MazeDataset)
        if '<ORIGIN_START>' in token_list and '<TARGET_START>' in token_list:
            try:
                originStartIdx = token_list.index('<ORIGIN_START>') + 1
                targetStartIdx = token_list.index('<TARGET_START>') + 1
                origToken = token_list[originStartIdx]
                targToken = token_list[targetStartIdx]
                distToken = getManhattanDistToken(origToken, targToken)
                token_list.append(distToken)
            except ValueError:
                pass # If indices not found
        
        return token_list
    except Exception:
        return []

# ==========================================
# 3. MAIN EXECUTION
# ==========================================

if __name__ == '__main__':
    if len(sys.argv) < 5:
        print("Usage: python eval.py <model_path> <model_type> <data_path> <output_path>")
        sys.exit(1)

    model_path = sys.argv[1]
    model_type = sys.argv[2] # Not strictly used logic-wise, but required by signature
    data_path  = sys.argv[3]
    output_path = sys.argv[4]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. Load Model & Vocabulary from Checkpoint
    try:
        checkpoint = torch.load(model_path, map_location=device)     
        vocab = VOCAB
        inv_vocab = {v: k for k, v in vocab.items()}
        
        # Extract Hyperparams (or use defaults if missing)
        hp = checkpoint.get('hyperparams', {})
        dModel = hp.get('dModel', 128)
        nHead = hp.get('nHead', 8)
        numLayers = hp.get('numLayers', 6)
        dimFeedforward = hp.get('dimFeedforward', 512)
        dropout = 0.0 # Turn off dropout for evaluation
        
        # Initialize Model
        model = MazeTransformer(
            vocabSize=len(vocab),
            dModel=dModel,
            nHead=nHead,
            numLayers=numLayers,
            dimFeedforward=dimFeedforward,
            dropout=dropout
        ).to(device)
        
        # Load Weights
        model.load_state_dict(checkpoint['model_state'])
        model.eval()
        
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

    # 2. Load Data
    try:
        DATA = pd.read_csv(data_path)
    except Exception as e:
        sys.exit(1)

    # 3. Inference Loop
    pad_idx = vocab.get('<PAD>', 0)
    sos_idx = vocab.get('<SOS>', 1) # Default to 1 if not found
    eos_idx = vocab.get('<EOS>', 2) # Default to 2 if not found
    
    output_paths = []
    max_len = 60
    
    # Process sample by sample (Simpler for greedy decoding logic)
    with torch.no_grad():
        for idx, row in DATA.iterrows():
            # Preprocess Input
            raw_input = row['input_sequence']
            token_list = preprocess_input_seq(raw_input)
            
            # Convert to IDs
            input_ids = [vocab.get(t, vocab.get('<UNK>', 0)) for t in token_list]
            src = torch.tensor([input_ids], dtype=torch.long).to(device) # [1, L]
            
            # Encoder Pass (Done once per sample)
            memory = model.encode(src)
            
            # Greedy Decoder
            # Start with <SOS>
            ys = torch.ones(1, 1).fill_(sos_idx).type(torch.long).to(device)
            
            generated_tokens = []
            
            for i in range(max_len):
                # Create mask for current decoder sequence
                tgt_mask = (model.generateSquareSubsequentMask(ys.size(1))
                            .type(torch.bool)).to(device)
                
                # Decoder Pass
                out = model.decode(ys, memory, tgt_mask)
                
                # Project to vocab
                out = model.outputProjection(out)
                
                # Get last token prob
                prob = out[-1, :, :] # [Batch=1, Vocab]
                
                # Greedy choice
                _, next_word = torch.max(prob, dim=1)
                next_word_item = next_word.item()
                
                # Append to sequence
                ys = torch.cat([ys, torch.ones(1, 1).type_as(src.data).fill_(next_word_item)], dim=1)
                
                # Check EOS
                if next_word_item == eos_idx:
                    break
                
                # Convert to string token
                token_str = inv_vocab.get(next_word_item, '<UNK>')
                generated_tokens.append(token_str)
            
            # Store result as string representation of list
            output_paths.append(str(generated_tokens))

    # 4. Save Output
    DATA['output_path'] = output_paths
    
    # Save full dataframe or specific columns
    DATA.to_csv(output_path, index=False)