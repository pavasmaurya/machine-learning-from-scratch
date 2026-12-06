import pandas as pd
import re
import matplotlib.pyplot as plt
import numpy as np
import re
import json
from pathlib import Path
from typing import List, Tuple, Dict, Any
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from typing import Tuple, Optional
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset


COORD_RE = re.compile(r'^\(\s*(\d+)\s*,\s*(\d+)\s*\)$')
# tokens that must appear in the vocab
DEFAULT_SPECIAL_TOKENS = [
    "<PAD>", "<UNK>",
    "<ADJLIST_START>", "<ADJLIST_END>",
    "<ORIGIN_START>", "<ORIGIN_END>",
    "<TARGET_START>", "<TARGET_END>",
    "<PATH_START>", "<PATH_END>",
    "<-->",
    ";",
]

TOKEN_EXTRACTOR = re.compile(
    r'\(\s*\d+\s*,\s*\d+\s*\)'   # (i,j)
    r'|<-->'                    # arrow token
    r'|<[^>]+>'                 # angle-bracket tokens like <ADJLIST START>
    r'|;'                       # semicolon token
    r'|[^,\s]+'                 # fallback: any non-comma non-space token
)


def parse_token_list(s: str) -> List[str]:
    if not isinstance(s, str):
        return []

    s = s.strip()

    # strip surrounding brackets if needed
    if s.startswith("[") and s.endswith("]"):
        s_inner = s[1:-1].strip()
    else:
        s_inner = s

    # Convert single quotes into JSON double quotes 
    # pattern: '...'
    s_inner = re.sub(r"'([^']*)'", r'"\1"', s_inner)

    json_str = "[" + s_inner + "]"

    try:
        lst = json.loads(json_str)
        return [str(x).strip() for x in lst]
    except Exception as e:
        print("JSON PARSE ERROR:", e)
        print("Problematic string:", json_str)
        return []

def coord_to_token(token: str) -> str:
    """Return '(i,j)' as a single token string, else return token unchanged."""
    if COORD_RE.match(token):
        return token.strip()
    else:
        return token


def build_vocab_from_dfs(dfs: List[pd.DataFrame]) -> Tuple[Dict[str,int], Dict[int,str]]:
    vocab = []

    # predetermined specials 
    vocab.extend(DEFAULT_SPECIAL_TOKENS)

    seen = set(vocab)

    # ------------------------------------------
    # Add coordinate tokens (i,j) for all 36 grid points
    # ------------------------------------------
    for i in range(6):
        for j in range(6):
            tok = f"({i},{j})"
            vocab.append(tok)
            seen.add(tok)

    # ------------------------------------------
    # Add maze_type tokens only (forked / forkless)
    # ------------------------------------------
    for df in dfs:
        if "maze_type" in df.columns:
            for raw in df["maze_type"].dropna().astype(str):
                tok = raw.strip()
                if tok not in seen:
                    vocab.append(tok)
                    seen.add(tok)

    # remove duplicates while preserving order
    vocab = list(dict.fromkeys(vocab))

    str_to_int = {tok: idx for idx, tok in enumerate(vocab)}
    int_to_str = {idx: tok for tok, idx in enumerate(vocab)}

    return str_to_int, int_to_str

def tokenize_sequence_list(seq_tokens: List[str], str_to_int: Dict[str,int]) -> Tuple[List[str], List[int]]:
    expanded = []
    for tok in seq_tokens:
        parts = coord_to_token(tok)
        expanded.append(parts) 
    unk_id = str_to_int.get("<UNK>")
    ids = [str_to_int.get(t, unk_id) for t in expanded]
    return expanded, ids

def preprocess_csv(train_csv: str, test_csv: str = None) -> Dict[str, Any]:
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv) if test_csv is not None else None

    dfs_for_vocab = [train_df]
    if test_df is not None:
        dfs_for_vocab.append(test_df)

    str_to_int, int_to_str = build_vocab_from_dfs(dfs_for_vocab)

    assert "<PAD>" in str_to_int and "<UNK>" in str_to_int, "PAD and UNK must be in vocab"

    def process_df(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["_parsed_input"] = df["input_sequence"].astype(str).apply(parse_token_list)
        df["_parsed_output"] = df["output_path"].astype(str).apply(parse_token_list)
        input_tokens_col = []
        input_ids_col = []
        output_tokens_col = []
        output_ids_col = []

        for inp_list, out_list in zip(df["_parsed_input"], df["_parsed_output"]):
            inp_tokens, inp_ids = tokenize_sequence_list(inp_list, str_to_int)
            out_tokens, out_ids = tokenize_sequence_list(out_list, str_to_int)
            input_tokens_col.append(inp_tokens)
            input_ids_col.append(inp_ids)
            output_tokens_col.append(out_tokens)
            output_ids_col.append(out_ids)

        df["input_tokens"] = input_tokens_col
        df["input_ids"] = input_ids_col
        df["output_tokens"] = output_tokens_col
        df["output_ids"] = output_ids_col

        df = df.drop(columns=["_parsed_input", "_parsed_output"], errors="ignore")
        return df

    train_df_proc = process_df(train_df)
    test_df_proc = process_df(test_df) if test_df is not None else None

    return {"train_df": train_df_proc, "test_df": test_df_proc, "str_to_int": str_to_int, "int_to_str": int_to_str}

class MazeDataset(Dataset):
    """
    Expects a pandas DataFrame with columns:
      - input_ids : List[int]
      - output_ids: List[int]
    """
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.loc[idx]
        input_seq = torch.tensor(row["input_ids"], dtype=torch.long)
        target_seq = torch.tensor(row["output_ids"], dtype=torch.long)
        return {"input": input_seq, "target": target_seq}


import torch
import torch.nn as nn
from typing import Optional, Tuple
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

class MazeRNN(nn.Module):
    """
    Simplified MazeRNN that uses only token embeddings.
    Encoder is UNIDIRECTIONAL RNN, decoder is unidirectional RNN with additive attention.
    """

    def __init__(
        self,
        vocab_size: int,
        pad_idx: int,
        path_start_idx: int,
        path_end_idx: int = None,
        embed_dim: int = 128,
        hidden_dim: int = 512,
        enc_layers: int = 2,
        dec_layers: int = 2,
        dropout: float = 0.1,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.device = device or torch.device("cpu")

        # bookkeeping
        self.vocab_size = vocab_size
        self.pad_idx = pad_idx
        self.path_start_idx = path_start_idx
        self.path_end_idx = path_end_idx
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim

        # token embedding
        self.token_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.embedding_dropout = nn.Dropout(dropout)

        # encoder: UNIDIRECTIONAL RNN
        self.enc_rnn = nn.RNN(
            input_size=embed_dim,
            hidden_size=hidden_dim, 
            num_layers=enc_layers,
            batch_first=True,
            bidirectional=False, 
            nonlinearity="tanh",
            dropout=dropout if enc_layers > 1 else 0.0
        )

        # decoder: unidirectional RNN; input is token-embedding concat attention-context
        self.dec_rnn = nn.RNN(
            input_size=embed_dim + hidden_dim,
            hidden_size=hidden_dim,
            num_layers=dec_layers,
            batch_first=True,
            bidirectional=False,
            nonlinearity="tanh",
            dropout=dropout if dec_layers > 1 else 0.0
        )

        # additive (Bahdanau) attention
        self.attn_enc = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.attn_dec = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.attn_v = nn.Linear(hidden_dim, 1, bias=False)

        # output projection to vocab
        self.out_proj = nn.Linear(hidden_dim, vocab_size)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.token_embed.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        for name, p in self.enc_rnn.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(p)
        for name, p in self.dec_rnn.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(p)

    # Embedding
    def embed_inputs(self, input_ids: torch.LongTensor, compose_pairs: bool = False) -> Tuple[torch.Tensor, torch.LongTensor]:
        device = input_ids.device
        emb = self.token_embed(input_ids)             # [b, L, E]
        emb = self.embedding_dropout(emb)
        lengths = (input_ids != self.pad_idx).sum(dim=1)
        return emb, lengths

    # Encoder
    def encode(self, input_ids: torch.LongTensor, input_lengths: torch.LongTensor) -> Tuple[torch.Tensor, torch.Tensor, torch.LongTensor]:
        """
        input_ids: [b, input_len]
        """
        emb, used_lengths = self.embed_inputs(input_ids, compose_pairs=False)
        packed = pack_padded_sequence(emb, used_lengths.cpu(), batch_first=True, enforce_sorted=False)
        
        packed_out, h_n = self.enc_rnn(packed)
        enc_out, _ = pad_packed_sequence(packed_out, batch_first=True)
        # h_n shape: [num_layers, batch, hidden_dim]
        dec_init_hidden = h_n 
        
        return enc_out, dec_init_hidden, used_lengths

    # Attention
    def compute_attention(self, enc_outputs: torch.Tensor, dec_hidden_top: torch.Tensor, mask: Optional[torch.Tensor]):
        enc_term = self.attn_enc(enc_outputs)                # [b, input_len, H]
        dec_term = self.attn_dec(dec_hidden_top).unsqueeze(1)  # [b,1,H]
        score = self.attn_v(torch.tanh(enc_term + dec_term)).squeeze(-1)  # [b, input_len]
        if mask is not None:
            score = score.masked_fill(~mask, float('-inf'))
        weights = torch.softmax(score, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), enc_outputs).squeeze(1)  # [b, H]
        return context, weights

    # Decoder
    def decode(
        self,
        enc_out: torch.Tensor,
        enc_mask: torch.Tensor,
        target_ids: torch.LongTensor,
        max_target_len: int,
        teacher_forcing: bool,
        dec_init_hidden: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        
        batch_size = target_ids.size(0)
        device = target_ids.device

        hidden = dec_init_hidden 

        if teacher_forcing:
            sos_tokens = torch.full((batch_size, 1), self.path_start_idx, dtype=torch.long, device=self.device)
            
            # Prepend SOS to the target IDs (excluding the last token to match length)
            # Input:  [SOS, y1, y2, y3 ...] 
            # Output: [y1,  y2, y3, END ...]
            dec_inputs = torch.cat([sos_tokens, target_ids[:, :-1]], dim=1)
            
            emb, _ = self.embed_inputs(dec_inputs)
            target_len = emb.size(1) 
            
            logits_steps = []
            attn_steps = []
            
            for t in range(target_len):
                emb_t = emb[:, t, :]
                dec_top = hidden[-1] # Top layer hidden state
                
                context, attn_w = self.compute_attention(enc_out, dec_top, enc_mask)
                
                # Input Feeding: Concat embedding + context
                rnn_in = torch.cat([emb_t, context], dim=-1).unsqueeze(1)
                
                out, hidden = self.dec_rnn(rnn_in, hidden)
                
                logit = self.out_proj(out.squeeze(1))
                logits_steps.append(logit.unsqueeze(1))
                attn_steps.append(attn_w.unsqueeze(1))
                
            return torch.cat(logits_steps, dim=1), torch.cat(attn_steps, dim=1)
        
        else:
            # Autoregressive
            # Initialize strictly with <PATH_START>
            prev_tokens = torch.full((batch_size,), self.path_start_idx, dtype=torch.long, device=self.device)
            logits_steps = []
            attn_steps = []
            
            for t in range(max_target_len):
                emb_prev, _ = self.embed_inputs(prev_tokens.unsqueeze(1))
                emb_prev = emb_prev.squeeze(1)
                
                dec_top = hidden[-1]
                context, attn_w = self.compute_attention(enc_out, dec_top, enc_mask)
                
                rnn_in = torch.cat([emb_prev, context], dim=-1).unsqueeze(1)
                out, hidden = self.dec_rnn(rnn_in, hidden)
                
                logit = self.out_proj(out.squeeze(1))
                logits_steps.append(logit.unsqueeze(1))
                attn_steps.append(attn_w.unsqueeze(1))
                
                prev_tokens = logit.argmax(dim=-1)

            return torch.cat(logits_steps, dim=1), torch.cat(attn_steps, dim=1)

    # Forward wrapper
    def forward(
        self,
        input_ids: torch.LongTensor,
        input_lengths: torch.LongTensor,
        target_ids: torch.LongTensor,
        max_target_len: Optional[int] = None,
        teacher_forcing_prob: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        enc_out, dec_init_hidden, enc_lengths = self.encode(input_ids, input_lengths)
        
        batch_size, enc_len, _ = enc_out.size()
        idxs = torch.arange(enc_len, device=enc_out.device).unsqueeze(0).expand(batch_size, -1)
        enc_mask = idxs < enc_lengths.unsqueeze(1)  # [b, enc_input_len]

        use_teacher = torch.rand(1).item() < teacher_forcing_prob
        if max_target_len is None:
            max_target_len = target_ids.size(1)

        logits, attns = self.decode(enc_out, enc_mask, target_ids, max_target_len, teacher_forcing=use_teacher, dec_init_hidden=dec_init_hidden)
        return logits, attns

def collate_batch(samples: List[Dict[str, torch.Tensor]], pad_idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pads a batch of samples.
    Returns: input_batch [b, max_input], input_lens [b], target_batch [b, max_target], target_lens [b]
    """
    inputs = [s["input"] for s in samples]
    targets = [s["target"] for s in samples]
    b = len(inputs)
    input_lens = [s.size(0) for s in inputs]
    target_lens = [t.size(0) for t in targets]
    max_input = max(input_lens)
    max_target = max(target_lens)

    input_batch = torch.full((b, max_input), pad_idx, dtype=torch.long)
    target_batch = torch.full((b, max_target), pad_idx, dtype=torch.long)

    for i, s in enumerate(inputs):
        input_batch[i, : s.size(0)] = s
    for i, t in enumerate(targets):
        target_batch[i, : t.size(0)] = t

    return input_batch, torch.tensor(input_lens, dtype=torch.long), target_batch, torch.tensor(target_lens, dtype=torch.long)


# -------------------------
# Small metric helpers
# -------------------------
def align_targets_to_logits(target_batch: torch.LongTensor, T: int, pad_idx: int, device: torch.device) -> torch.LongTensor:
    b = target_batch.size(0)
    target_aligned = target_batch
    
    if target_aligned.size(1) == T:
        return target_aligned
    if target_aligned.size(1) > T:
        return target_aligned[:, :T]
    pad_extra = torch.full((b, T - target_aligned.size(1)), pad_idx, dtype=torch.long, device=device)
    return torch.cat([target_aligned.to(device), pad_extra], dim=1)


def token_accuracy_from_logits(logits: torch.Tensor, target_ids: torch.LongTensor, pad_idx: int) -> float:
    """
    logits: [b, T, V], target_ids: [b, T]
    returns scalar accuracy (float)
    """
    preds = logits.argmax(dim=-1)
    mask = target_ids != pad_idx
    correct = (preds == target_ids) & mask
    denom = mask.sum().item()
    return (correct.sum().item() / (denom + 1e-12))


def sequence_accuracy(logits: torch.Tensor, target_ids: torch.LongTensor, pad_idx: int) -> float:
    """
    Exact-match sequence accuracy (compares up to true target length for each sample).
    """
    preds = logits.argmax(dim=-1)
    b = preds.size(0)
    exact = 0
    for i in range(b):
        true_len = (target_ids[i] != pad_idx).sum().item()
        if true_len == 0:
            continue
        if preds[i, :true_len].tolist() == target_ids[i, :true_len].tolist():
            exact += 1
    return exact / float(b)


def train(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    pad_idx: int,
    epochs: int = 20,
    lr: float = 1e-4,
    teacher_forcing_prob: float = 0.5,
    grad_clip: float = 1.0,
    device: torch.device = None,
    save_path: str = "best_model.pth",
) -> Dict[str, Any]:
    """
    Train loop for MazeRNN with test set evaluation.
    Returns: dict with best model path, best_test_seq_acc, best_epoch.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx, reduction="mean")

    best_test_seq_acc = -1.0
    best_epoch = -1

    for epoch in range(1, epochs + 1):
        # ---- train epoch ----
        model.train()
        total_loss = 0.0
        total_tok_acc = 0.0
        total_seq_acc = 0.0
        n = 0

        for input_batch, input_lens, target_batch, target_lens in train_loader:
            input_batch = input_batch.to(device)
            target_batch = target_batch.to(device)
            input_lens = input_lens.to(device)

            optimizer.zero_grad()
            logits, _ = model(input_batch, input_lens, target_batch, teacher_forcing_prob=teacher_forcing_prob)
            b, T, V = logits.shape
            target_trim = align_targets_to_logits(target_batch, T, pad_idx, device)
            loss = criterion(logits.reshape(-1, V), target_trim.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            total_loss += loss.item() * b 
            total_tok_acc += token_accuracy_from_logits(logits, target_trim, pad_idx) * b
            total_seq_acc += sequence_accuracy(logits, target_trim, pad_idx) * b
            n += b

        train_loss = total_loss / max(n, 1)
        train_tok = total_tok_acc / max(n, 1)
        train_seq = total_seq_acc / max(n, 1)

        # ---- test evaluation ----
        model.eval()
        test_loss = 0.0
        test_tok = 0.0
        test_seq = 0.0
        m = 0
        with torch.no_grad():
            for input_batch, input_lens, target_batch, target_lens in test_loader:
                input_batch = input_batch.to(device)
                target_batch = target_batch.to(device)
                input_lens = input_lens.to(device)

                logits, _ = model(input_batch, input_lens, target_batch, teacher_forcing_prob=0.0)
                b, T, V = logits.shape
                target_trim = align_targets_to_logits(target_batch, T, pad_idx, device)
                loss = criterion(logits.reshape(-1, V), target_trim.reshape(-1))

                test_loss += loss.item() * b
                test_tok += token_accuracy_from_logits(logits, target_trim, pad_idx) * b
                test_seq += sequence_accuracy(logits, target_trim, pad_idx) * b
                m += b

        test_loss /= max(m, 1)
        test_tok /= max(m, 1)
        test_seq /= max(m, 1)

        print(f"Epoch {epoch}/{epochs} | train_loss {train_loss:.4f} tok_acc {train_tok:.4f} seq_acc {train_seq:.4f} "
              f"| test_loss {test_loss:.4f} tok_acc {test_tok:.4f} seq_acc {test_seq:.4f}")

        # save best model based on test accuracy
        if test_seq > best_test_seq_acc:
            best_test_seq_acc = test_seq
            best_epoch = epoch
            torch.save({"epoch": epoch, "model_state": model.state_dict()}, save_path)
            print(f"  Saved best model -> {save_path}")

    return {"best_model_path": save_path, "best_test_seq_acc": best_test_seq_acc, "best_epoch": best_epoch}