"""
Maze-Solving Transformer: Local Version
Architecture: Separate Encoder-Decoder
Features: Seq2Seq Accuracy Metric + Greedy Decoding
Style: Strict CamelCase
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import math
from typing import List, Tuple, Dict
import matplotlib.pyplot as plt
from tqdm import tqdm  # Changed from tqdm.notebook for local terminal support
import os

# ============================================================================
# CONFIGURATION & HYPERPARAMETERS
# ============================================================================

# Local directory setup
currentDir = os.getcwd()
inputDir = os.path.join(currentDir, 'data')
outputDir = os.path.join(currentDir, 'results')

# Ensure directories exist
os.makedirs(inputDir, exist_ok=True)
os.makedirs(outputDir, exist_ok=True)

trainFileName = 'train_6x6_mazes.csv'
testFileName = 'test_6x6_mazes.csv'

dModel = 128
nHead = 8
numLayers = 6
dimFeedforward = 512
dropoutRate = 0.1

batchSize = 32
totalEpochs = 20
learningRate = 1e-4

# Enhanced Device Selection (CUDA / MPS / CPU)
if torch.cuda.is_available():
    deviceType = 'cuda'
elif torch.backends.mps.is_available():
    deviceType = 'mps' # Apple Silicon support
else:
    deviceType = 'cpu'

device = torch.device(deviceType)
print(f"Running on device: {device}")

# ============================================================================
# DATASET & UTILITIES
# ============================================================================

def getManhattanDistToken(originToken, targetToken):
    try:
        p1 = eval(originToken)
        p2 = eval(targetToken)
        dist = abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])
        return f'<DIST_{dist}>'
    except:
        return '<DIST_UNK>'

class MazeDataset(Dataset):
    def __init__(self, csvPath: str, vocab: Dict[str, int] = None, buildVocab: bool = False):
        self.df = pd.read_csv(csvPath)
        self.inputSequences = []
        self.outputPaths = []
        
        print(f"Loading data from {csvPath}...")
        
        for _, row in self.df.iterrows():
            inputSeq = eval(row['input_sequence'])
            outputPath = eval(row['output_path'])
            
            try:
                originStartIdx = inputSeq.index('<ORIGIN_START>') + 1
                targetStartIdx = inputSeq.index('<TARGET_START>') + 1
                origToken = inputSeq[originStartIdx]
                targToken = inputSeq[targetStartIdx]
                distToken = getManhattanDistToken(origToken, targToken)
                inputSeq.append(distToken)
            except:
                pass

            self.inputSequences.append(inputSeq)
            self.outputPaths.append(outputPath)
        
        if buildVocab:
            self.vocab = self._buildVocab()
        else:
            self.vocab = vocab
            
    def _buildVocab(self):
        vocabDict = {'<PAD>': 0, '<SOS>': 1, '<EOS>': 2}
        for seq in self.inputSequences + self.outputPaths:
            for token in seq:
                if token not in vocabDict: 
                    vocabDict[token] = len(vocabDict)
        return vocabDict

    def __len__(self): 
        return len(self.inputSequences)
    
    def __getitem__(self, idx):
        return {
            'input': [self.vocab.get(t, 0) for t in self.inputSequences[idx]],
            'output': [self.vocab.get(t, 0) for t in self.outputPaths[idx]]
        }

def collateFn(batch):
    maxInputLen = max(len(x['input']) for x in batch)
    maxOutputLen = max(len(x['output']) for x in batch)
    
    inputs = [x['input'] + [0]*(maxInputLen - len(x['input'])) for x in batch]
    outputs = [x['output'] + [0]*(maxOutputLen - len(x['output'])) for x in batch]
    
    srcPadMask = (torch.tensor(inputs) == 0)
    tgtPadMask = (torch.tensor(outputs) == 0)

    return {
        'src': torch.tensor(inputs),
        'tgt': torch.tensor(outputs),
        'srcPadMask': srcPadMask,
        'tgtPadMask': tgtPadMask
    }

# ============================================================================
# TRANSFORMER COMPONENTS
# ============================================================================

class PositionalEncoding(nn.Module):
    def __init__(self, dModel, maxLen=5000):
        super().__init__()
        pe = torch.zeros(maxLen, dModel)
        position = torch.arange(0, maxLen, dtype=torch.float).unsqueeze(1)
        divTerm = torch.exp(torch.arange(0, dModel, 2).float() * (-math.log(10000.0) / dModel))
        pe[:, 0::2] = torch.sin(position * divTerm)
        pe[:, 1::2] = torch.cos(position * divTerm)
        self.register_buffer('pe', pe.unsqueeze(1))

    def forward(self, x):
        return x + self.pe[:x.size(0)]

class MazeTransformer(nn.Module):
    def __init__(self, vocabSize, dModel=dModel, nHead=nHead, 
                 numLayers=numLayers, dimFeedforward=dimFeedforward, dropout=dropoutRate):
        super().__init__()
        
        self.dModel = dModel
        self.embedding = nn.Embedding(vocabSize, dModel, padding_idx=0)
        self.posEncoder = PositionalEncoding(dModel)
        
        # Separated Encoder
        encoderLayer = nn.TransformerEncoderLayer(
            d_model=dModel, nhead=nHead, 
            dim_feedforward=dimFeedforward, dropout=dropout
        )
        self.encoder = nn.TransformerEncoder(encoderLayer, num_layers=numLayers)

        # Separated Decoder
        decoderLayer = nn.TransformerDecoderLayer(
            d_model=dModel, nhead=nHead, 
            dim_feedforward=dimFeedforward, dropout=dropout
        )
        self.decoder = nn.TransformerDecoder(decoderLayer, num_layers=numLayers)
        
        self.outputProjection = nn.Linear(dModel, vocabSize)

    def generateSquareSubsequentMask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, src, tgt, srcKeyPaddingMask=None, tgtKeyPaddingMask=None):
        src = src.transpose(0, 1)
        tgt = tgt.transpose(0, 1)

        srcEmb = self.posEncoder(self.embedding(src) * math.sqrt(self.dModel))
        tgtEmb = self.posEncoder(self.embedding(tgt) * math.sqrt(self.dModel))

        memory = self.encoder(srcEmb, src_key_padding_mask=srcKeyPaddingMask)

        tgtMask = self.generateSquareSubsequentMask(tgt.size(0)).to(tgt.device)

        output = self.decoder(
            tgtEmb, 
            memory, 
            tgt_mask=tgtMask,
            tgt_key_padding_mask=tgtKeyPaddingMask,
            memory_key_padding_mask=srcKeyPaddingMask 
        )

        return self.outputProjection(output)

# ============================================================================
# METRICS
# ============================================================================

def calculateTokenAccuracy(logits, targets, padIdx=0):
    """Calculates accuracy per individual token."""
    preds = torch.argmax(logits, dim=-1)
    mask = targets != padIdx
    correct = (preds == targets) & mask
    return correct.sum().float() / mask.sum().float()

def calculateSeqAccuracy(logits, targets, padIdx=0):
    """
    Calculates Sequence-to-Sequence Accuracy.
    A sequence is correct ONLY if ALL non-padding tokens match perfectly.
    """
    targetsT = targets.transpose(0, 1)
    preds = torch.argmax(logits, dim=-1) 
    
    mask = (targetsT != padIdx)
    mismatched = (preds != targetsT) & mask
    hasError = mismatched.any(dim=0) 
    
    totalCorrectSeqs = (~hasError).sum().item()
    return totalCorrectSeqs / targets.size(0)

# ============================================================================
# TRAINING LOGIC
# ============================================================================

def trainEpoch(model, dataloader, optimizer, criterion, device):
    model.train()
    totalLoss = 0
    totalTokenAcc = 0
    totalSeqAcc = 0
    
    # Using standard tqdm for local execution
    for batch in tqdm(dataloader, desc="Training", leave=False):
        src = batch['src'].to(device)
        tgt = batch['tgt'].to(device)
        srcPad = batch['srcPadMask'].to(device)
        tgtPad = batch['tgtPadMask'].to(device)

        tgtInput = tgt[:, :-1]
        tgtOutput = tgt[:, 1:]
        tgtPadInput = tgtPad[:, :-1]

        optimizer.zero_grad()
        logits = model(src, tgtInput, srcKeyPaddingMask=srcPad, tgtKeyPaddingMask=tgtPadInput)
        
        seqAcc = calculateSeqAccuracy(logits, tgtOutput)
        
        logitsFlat = logits.transpose(0, 1).reshape(-1, logits.size(-1))
        tgtOutFlat = tgtOutput.reshape(-1)
        
        loss = criterion(logitsFlat, tgtOutFlat)
        tokenAcc = calculateTokenAccuracy(logitsFlat, tgtOutFlat)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        totalLoss += loss.item()
        totalTokenAcc += tokenAcc.item()
        totalSeqAcc += seqAcc
        
    return (totalLoss / len(dataloader), 
            totalTokenAcc / len(dataloader), 
            totalSeqAcc / len(dataloader))

def evaluate(model, dataloader, criterion, device):
    model.eval()
    totalLoss = 0
    totalTokenAcc = 0
    totalSeqAcc = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            src = batch['src'].to(device)
            tgt = batch['tgt'].to(device)
            srcPad = batch['srcPadMask'].to(device)
            tgtPad = batch['tgtPadMask'].to(device)

            tgtInput = tgt[:, :-1]
            tgtOutput = tgt[:, 1:]
            tgtPadInput = tgtPad[:, :-1]

            logits = model(src, tgtInput, srcKeyPaddingMask=srcPad, tgtKeyPaddingMask=tgtPadInput)
            
            seqAcc = calculateSeqAccuracy(logits, tgtOutput)
            
            logitsFlat = logits.transpose(0, 1).reshape(-1, logits.size(-1))
            tgtOutFlat = tgtOutput.reshape(-1)
            
            loss = criterion(logitsFlat, tgtOutFlat)
            tokenAcc = calculateTokenAccuracy(logitsFlat, tgtOutFlat)
            
            totalLoss += loss.item()
            totalTokenAcc += tokenAcc.item()
            totalSeqAcc += seqAcc
            
    return (totalLoss / len(dataloader), 
            totalTokenAcc / len(dataloader), 
            totalSeqAcc / len(dataloader))

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("="*50)
    print("MAZE SOLVER TRANSFORMER (LOCAL)")
    print("="*50)

    # 1. Prepare Data
    trainPath = os.path.join(inputDir, trainFileName)
    testPath = os.path.join(inputDir, testFileName)

    if not os.path.exists(trainPath):
        print("\n[INFO] Generating dummy data for local test...")
        # Generating slightly more dummy data for stability
        dummyDf = pd.DataFrame({
            'input_sequence': ["['<SOS>', '<ORIGIN_START>', '(0,0)', '<TARGET_START>', '(2,2)', '<EOS>']"] * 200,
            'output_path': ["['<SOS>', '(0,0)', '(0,1)', '(0,2)', '(1,2)', '(2,2)', '<EOS>']"] * 200
        })
        dummyDf.to_csv(trainPath, index=False)
        dummyDf.to_csv(testPath, index=False)

    trainDs = MazeDataset(trainPath, buildVocab=True)
    testDs = MazeDataset(testPath, vocab=trainDs.vocab)
    
    # Num_workers=0 is safer for local Windows/Mac runs to avoid multiprocessing issues
    trainLoader = DataLoader(trainDs, batch_size=batchSize, shuffle=True, collate_fn=collateFn, num_workers=0)
    testLoader = DataLoader(testDs, batch_size=batchSize, shuffle=False, collate_fn=collateFn, num_workers=0)

    print(f"\nVocabulary Size: {len(trainDs.vocab)}")

    # 2. Initialize Model
    model = MazeTransformer(len(trainDs.vocab)).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.Adam(model.parameters(), lr=learningRate)

    # 3. Training Loop
    history = {
        'trainLoss': [], 'testLoss': [], 
        'trainTokenAcc': [], 'testTokenAcc': [],
        'trainSeqAcc': [], 'testSeqAcc': []
    }

    print("\nStarting Training...")
    try:
        for epoch in range(totalEpochs):
            trainLoss, trainTokAcc, trainSeqAcc = trainEpoch(model, trainLoader, optimizer, criterion, device)
            testLoss, testTokAcc, testSeqAcc = evaluate(model, testLoader, criterion, device)
            
            history['trainLoss'].append(trainLoss)
            history['testLoss'].append(testLoss)
            history['trainTokenAcc'].append(trainTokAcc)
            history['testTokenAcc'].append(testTokAcc)
            history['trainSeqAcc'].append(trainSeqAcc)
            history['testSeqAcc'].append(testSeqAcc)
            
            print(f"Epoch {epoch+1:02d} | Loss: {trainLoss:.4f} | TokAcc: {trainTokAcc:.4f} | SeqAcc: {trainSeqAcc:.4f} | ValSeqAcc: {testSeqAcc:.4f}")
    except KeyboardInterrupt:
        print("\n[INFO] Training interrupted by user. Saving current state...")

    # 4. Save & Plot Results
    # Save model with vocabulary and hyperparameters for eval.py compatibility
    checkpoint = {
        'model_state': model.state_dict(),
        'vocab': trainDs.vocab,
        'hyperparams': {
            'dModel': dModel,
            'nHead': nHead,
            'numLayers': numLayers,
            'dimFeedforward': dimFeedforward,
            'dropout': dropoutRate
        }
    }
    torch.save(checkpoint, os.path.join(outputDir, 'maze_transformer.pth'))
    
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))
    
    # Plot 1: Loss
    ax1.plot(history['trainLoss'], label='Train Loss', color='tab:blue')
    ax1.plot(history['testLoss'], label='Val Loss', color='tab:orange')
    ax1.set_title('Loss vs Epochs')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Token Accuracy
    ax2.plot(history['trainTokenAcc'], label='Train Token Acc', color='tab:green')
    ax2.plot(history['testTokenAcc'], label='Val Token Acc', color='tab:red')
    ax2.set_title('Token Accuracy vs Epochs')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Seq2Seq Accuracy
    ax3.plot(history['trainSeqAcc'], label='Train Seq Acc', color='purple')
    ax3.plot(history['testSeqAcc'], label='Val Seq Acc', color='brown')
    ax3.set_title('Seq2Seq Accuracy vs Epochs')
    ax3.set_xlabel('Epochs')
    ax3.set_ylabel('Full Sequence Accuracy')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plotPath = os.path.join(outputDir, 'training_metrics.png')
    plt.savefig(plotPath)
    # plt.show() # Commented out for headless environments, remove if running in IDE
    print(f"Plots saved to {plotPath}")

if __name__ == '__main__':
    main()