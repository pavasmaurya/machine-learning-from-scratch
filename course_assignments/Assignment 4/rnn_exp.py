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

def coord_to_rowcol_tokens(tok: str) -> List[str]:
    m = COORD_RE.match(tok)
    if m:
        r = int(m.group(1))
        c = int(m.group(2))
        return [f"ROW_{r}", f"COL_{c}"]
    else:
        return [tok]
# building vocab from dataframes, including special handling for coordinate tokens
def build_vocab_from_dfs(dfs: List[pd.DataFrame], extra_special: List[str] = None) -> Tuple[Dict[str,int], Dict[int,str]]:
    vocab = []
    extra_special = extra_special or []

    # strictly predetermined vocabulary
    vocab.extend(DEFAULT_SPECIAL_TOKENS)
    vocab.extend(extra_special)

    # add ROW_0..ROW_5 and COL_0..COL_5
    for i in range(6):
        vocab.append(f"ROW_{i}")
    for j in range(6):
        vocab.append(f"COL_{j}")

    # add maze_type tokens ONLY
    seen = set(vocab)
    for df in dfs:
        for raw in df["maze_type"].dropna().astype(str):
            tok = raw.strip()
            if tok not in seen:
                vocab.append(tok)
                seen.add(tok)

    vocab = list(dict.fromkeys(vocab))
    str_to_int = {tok: idx for idx, tok in enumerate(vocab)}
    int_to_str = {idx: tok for tok, idx in str_to_int.items()}

    return str_to_int, int_to_str

def tokenize_sequence_list(seq_tokens: List[str], str_to_int: Dict[str,int]) -> Tuple[List[str], List[int]]:
    expanded = []
    for tok in seq_tokens:
        parts = coord_to_rowcol_tokens(tok)
        expanded.extend(parts)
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
        src = torch.tensor(row["input_ids"], dtype=torch.long)
        tgt = torch.tensor(row["output_ids"], dtype=torch.long)
        return {"src": src, "tgt": tgt}


class MazeRNN(nn.Module):


    def __init__(
        self,
        vocab_size: int,
        pad_idx: int,
        path_start_idx: int,
        path_end_idx: int,
        row0_idx: int,
        col0_idx: int,
        n_rows: int = 6,
        n_cols: int = 6,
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
        self.row0_idx = row0_idx
        self.col0_idx = col0_idx
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.path_start_idx = path_start_idx
        self.path_end_idx = path_end_idx

        # embeddings
        # generic token embedding (for special tokens and fallback)
        self.token_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        # small embeddings for rows and cols to compose coordinates
        self.row_embed = nn.Embedding(n_rows, embed_dim)
        self.col_embed = nn.Embedding(n_cols, embed_dim)
        self.embed_dropout = nn.Dropout(dropout)

        # encoder: bidirectional RNN
        assert hidden_dim % 2 == 0, "hidden_dim must be divisible by 2 for bidirectional encoder"
        self.enc_rnn = nn.RNN(
            input_size=embed_dim,
            hidden_size=hidden_dim // 2,
            num_layers=enc_layers,
            batch_first=True,
            bidirectional=True,
            nonlinearity="tanh",
            dropout=dropout if enc_layers > 1 else 0.0,
        )

        # decoder: unidirectional RNN
        # decoder input is embedding concatenated with attention context (we'll use context dim == hidden_dim)
        self.dec_rnn = nn.RNN(
            input_size=embed_dim + hidden_dim,
            hidden_size=hidden_dim,
            num_layers=dec_layers,
            batch_first=True,
            bidirectional=False,
            nonlinearity="tanh",
            dropout=dropout if dec_layers > 1 else 0.0,
        )

        # Bahdanau attention (additive)
        self.attn_enc = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.attn_dec = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.attn_v = nn.Linear(hidden_dim, 1, bias=False)

        # out projection
        self.out_proj = nn.Linear(hidden_dim, vocab_size)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.token_embed.weight)
        nn.init.xavier_uniform_(self.row_embed.weight)
        nn.init.xavier_uniform_(self.col_embed.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        for name, p in self.enc_rnn.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(p)
        for name, p in self.dec_rnn.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(p)

    # -------------------------
    # Embedding + composition
    # -------------------------
    def embed_inputs(self, input_ids: torch.LongTensor, compose_pairs: bool = True):

        bsz, seqlen = input_ids.shape
        device = input_ids.device

        row_start = self.row0_idx
        row_end   = self.row0_idx + self.n_rows
        col_start = self.col0_idx
        col_end   = self.col0_idx + self.n_cols

        #Identify ROW tokens, COL tokens
        is_row = (input_ids >= row_start) & (input_ids < row_end)
        is_col = (input_ids >= col_start) & (input_ids < col_end)

        #Detect coordinate pairs at positions t (row) and t+1 (col)
        # Use shifted masks
        row_at_t = is_row[:, :-1]          # [b, L-1]
        col_at_tp1 = is_col[:, 1:]         # [b, L-1]
        is_pair = row_at_t & col_at_tp1    # [b, L-1], True where (ROW_t, COL_t+1)

        # mark positions to skip: when composing a pair at t, we skip t+1
        skip_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        skip_mask[:, 1:] = is_pair        # skip position t+1 when it is second element of pair

        #Extract row indices & col indices for pairs (+ standalone row/col embeddings)
        row_indices = (input_ids - row_start).clamp(min=0)   # safe index
        col_indices = (input_ids - col_start).clamp(min=0)

        # embeddings lookup
        row_emb_all = self.row_embed(row_indices)  # [b, L, E]
        col_emb_all = self.col_embed(col_indices)  # [b, L, E]
        tok_emb_all = self.token_embed(input_ids)  # [b, L, E]

        #Build embeddings at each position BEFORE compression
        # If token is row-only → row_emb
        # If token is col-only → col_emb
        # Else → special token embedding
        base_emb = torch.where(is_row.unsqueeze(-1), row_emb_all, tok_emb_all)
        base_emb = torch.where(is_col.unsqueeze(-1), col_emb_all, base_emb)

        if not compose_pairs:
            # no compression → normal embedding
            lengths = (~(input_ids == self.pad_idx)).sum(dim=1)
            out = self.embed_dropout(base_emb)
            return out, lengths

        #Build composed embeddings for the *pair-start positions* t
        # composed_emb[t] = row_emb[t] + col_emb[t+1]
        composed_emb = base_emb[:, :-1, :] + col_emb_all[:, 1:, :]   # [b, L-1, E]
        # Construct final compressed sequences
        #For each pos t:
        #    if is_pair[t] == True use composed_emb[t]
        #    elif skip_mask[t]     skip completely (because it's part of a pair)
        #    else                  use base_emb[t]

        # Step A: create output containers
        # At most sequence length reduces by ~half, so we need dynamic packing per sample.
        compressed_list = []
        new_lengths = []

        for i in range(bsz):
            emb_list = []
            for t in range(seqlen):
                if skip_mask[i, t]:
                    continue
                if t < seqlen - 1 and is_pair[i, t]:
                    emb_list.append(composed_emb[i, t])
                else:
                    emb_list.append(base_emb[i, t])
            if len(emb_list) == 0:
                emb = base_emb[i, :1]     # fallback never triggered normally
            else:
                emb = torch.stack(emb_list, dim=0)  # [new_len, E]
            compressed_list.append(emb)
            new_lengths.append(emb.size(0))

        #Pad compressed sequences to common length
        max_len = max(new_lengths)
        out = input_ids.new_zeros((bsz, max_len, self.embed_dim), dtype=torch.float)

        for i, emb in enumerate(compressed_list):
            L = emb.size(0)
            out[i, :L, :] = emb

        out = self.embed_dropout(out)
        return out, torch.tensor(new_lengths, device=device)

    # Encoder
    def encode(self, src_ids: torch.LongTensor, src_lengths: torch.LongTensor) -> Tuple[torch.Tensor, torch.Tensor]:

        # compose embeddings for encoder (compose_pairs=True)
        emb, new_lengths = self.embed_inputs(src_ids, compose_pairs=True)  # [b, newL, E], [b]
        # pack using new_lengths
        packed = pack_padded_sequence(emb, new_lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, h_n = self.enc_rnn(packed)
        out, _ = pad_packed_sequence(packed_out, batch_first=True)  # [b, newL, hidden_dim]
        return out, h_n, new_lengths  # return new_lengths for masks

    # Attention computation
    def compute_attention(self, enc_outputs: torch.Tensor, dec_hidden_top: torch.Tensor, mask: Optional[torch.Tensor]):

        enc_term = self.attn_enc(enc_outputs)  # [b, src_len, H]
        dec_term = self.attn_dec(dec_hidden_top).unsqueeze(1)  # [b,1,H]
        score = self.attn_v(torch.tanh(enc_term + dec_term)).squeeze(-1)  # [b, src_len]
        if mask is not None:
            score = score.masked_fill(~mask, float('-inf'))
        weights = torch.softmax(score, dim=-1)  # [b, src_len]
        context = torch.bmm(weights.unsqueeze(1), enc_outputs).squeeze(1)  # [b, H]
        return context, weights

    # Decoder (supports teacher forcing probability)
    def decode(
        self,
        enc_out: torch.Tensor,
        enc_mask: torch.Tensor,
        tgt_ids: torch.LongTensor,
        max_tgt_len: int,
        teacher_forcing: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        bsz = tgt_ids.size(0)
        device = tgt_ids.device

        # convenience ranges
        row_start = self.row0_idx
        row_end = self.row0_idx + self.n_rows
        col_start = self.col0_idx
        col_end = self.col0_idx + self.n_cols
        vocab_size = self.vocab_size

        # optional path_start / path_end indices (may be set on the model)
        path_start_idx = getattr(self, "path_start_idx", None)
        path_end_idx = getattr(self, "path_end_idx", None)

        if teacher_forcing:
            # embed target tokens normally (no composition in decoder)
            emb = self.embed_inputs(tgt_ids, compose_pairs=False)[0]  # [b, T, E]
            tgt_len = emb.size(1)
            hidden = torch.zeros(self.dec_rnn.num_layers, bsz, self.hidden_dim, device=device)
            logits_steps = []
            attn_steps = []
            for t in range(tgt_len):
                emb_t = emb[:, t, :]  # [b, E]
                dec_top = hidden[-1]
                context, attn_w = self.compute_attention(enc_out, dec_top, enc_mask)
                rnn_in = torch.cat([emb_t, context], dim=-1).unsqueeze(1)
                out, hidden = self.dec_rnn(rnn_in, hidden)
                out = out.squeeze(1)
                logit = self.out_proj(out)  # [b, vocab]
                logits_steps.append(logit.unsqueeze(1))
                attn_steps.append(attn_w.unsqueeze(1))
            logits = torch.cat(logits_steps, dim=1)
            attns = torch.cat(attn_steps, dim=1)
            return logits, attns

        else:
            # autoregressive decoding (greedy) - uses previous prediction as next input
            # start token index: caller should supply tgt_ids with PATH_START as first column
            prev_tokens = tgt_ids[:, 0].clone()  # [b]
            hidden = torch.zeros(self.dec_rnn.num_layers, bsz, self.hidden_dim, device=device)
            logits_steps = []
            attn_steps = []

            # Precompute boolean masks for token types (for quick checks)
            # We'll compute these per-step based on prev_tokens.
            for t in range(max_tgt_len):
                # embed prev token as single-token batch
                emb_prev = self.embed_inputs(prev_tokens.unsqueeze(1), compose_pairs=False)[0].squeeze(1)  # [b, E]
                dec_top = hidden[-1]
                context, attn_w = self.compute_attention(enc_out, dec_top, enc_mask)
                rnn_in = torch.cat([emb_prev, context], dim=-1).unsqueeze(1)
                out, hidden = self.dec_rnn(rnn_in, hidden)
                out = out.squeeze(1)
                logit = self.out_proj(out)  # [b, vocab]

                # --- CONSTRAINED GRAMMAR: decide allowed next tokens per sample ---
                # Default: disallow everything, then enable allowed indices
                allowed = torch.zeros((bsz, vocab_size), dtype=torch.bool, device=device)

                # Determine token-type for prev_tokens (vectorized)
                prev = prev_tokens  # [b]
                is_prev_row = (prev >= row_start) & (prev < row_end)
                is_prev_col = (prev >= col_start) & (prev < col_end)
                is_prev_path_start = (path_start_idx is not None) and (prev == path_start_idx)

                # Case 1: previous is ROW -> next must be COL_*
                if is_prev_row.any():
                    idxs = torch.nonzero(is_prev_row).squeeze(-1)
                    if idxs.numel() > 0:
                        allowed[idxs.unsqueeze(1), torch.arange(col_start, col_end, device=device).unsqueeze(0)] = True

                # Case 2: previous is COL -> next should be ROW_* or allow PATH_END (if available)
                if is_prev_col.any():
                    idxs = torch.nonzero(is_prev_col).squeeze(-1)
                    if idxs.numel() > 0:
                        allowed[idxs.unsqueeze(1), torch.arange(row_start, row_end, device=device).unsqueeze(0)] = True
                        if path_end_idx is not None:
                            allowed[idxs, path_end_idx] = True

                # Case 3: previous is PATH_START or other special -> next should be ROW_*
                # Allow path_end only if you want immediate termination (usually not)
                others_mask = ~(is_prev_row | is_prev_col)
                if others_mask.any():
                    idxs = torch.nonzero(others_mask).squeeze(-1)
                    if idxs.numel() > 0:
                        allowed[idxs.unsqueeze(1), torch.arange(row_start, row_end, device=device).unsqueeze(0)] = True
                        # optionally allow PATH_END after PATH_START: enable if is_prev_path_start
                        if path_end_idx is not None and is_prev_path_start.any():
                            idxs_ps = torch.nonzero(is_prev_path_start).squeeze(-1)
                            if idxs_ps.numel() > 0:
                                allowed[idxs_ps, path_end_idx] = True

                # If nothing allowed for a particular sample (rare), fall back to allow entire vocab to avoid NaNs
                allowed_any = allowed.any(dim=1)
                if not allowed_any.all():
                    # enable all vocab entries for samples with empty allowed mask
                    empty_idxs = torch.nonzero(~allowed_any).squeeze(-1)
                    allowed[empty_idxs, :] = True

                # Mask logits for illegal tokens
                # Set disallowed positions to very negative before softmax/argmax
                masked_logit = logit.masked_fill(~allowed, float("-1e9"))

                # Append masked logits and attn
                logits_steps.append(masked_logit.unsqueeze(1))
                attn_steps.append(attn_w.unsqueeze(1))

                # next prev token = argmax(masked_logit)
                prev_tokens = masked_logit.argmax(dim=-1)  # [b]

            logits = torch.cat(logits_steps, dim=1)
            attns = torch.cat(attn_steps, dim=1)
            return logits, attns


    # Forward: encode + decode with internal teacher-forcing choice (Bernoulli p)
    def forward(
        self,
        src_ids: torch.LongTensor,
        src_lengths: torch.LongTensor,
        tgt_ids: torch.LongTensor,
        max_tgt_len: Optional[int] = None,
        teacher_forcing_prob: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        
        enc_out, enc_h, enc_new_lengths = self.encode(src_ids, src_lengths)
        bsz, enc_src_len, _ = enc_out.size()
        device = enc_out.device
        # build encoder mask from enc_new_lengths
        idxs = torch.arange(enc_src_len, device=device).unsqueeze(0).expand(bsz, -1)
        enc_mask = idxs < enc_new_lengths.unsqueeze(1)  # [b, enc_src_len]

        # decide TF or autoreg for the whole batch
        use_teacher = torch.rand(1).item() < teacher_forcing_prob
        if max_tgt_len is None:
            max_tgt_len = tgt_ids.size(1)

        logits, attns = self.decode(enc_out, enc_mask, tgt_ids, max_tgt_len, teacher_forcing=use_teacher)
        return logits, attns

def collate_batch(samples: List[Dict[str, torch.Tensor]], pad_idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pads a batch of samples.
    Returns: src_batch [b, max_src], src_lens [b], tgt_batch [b, max_tgt], tgt_lens [b]
    """
    srcs = [s["src"] for s in samples]
    tgts = [s["tgt"] for s in samples]
    b = len(srcs)
    src_lens = [s.size(0) for s in srcs]
    tgt_lens = [t.size(0) for t in tgts]
    max_src = max(src_lens)
    max_tgt = max(tgt_lens)

    src_batch = torch.full((b, max_src), pad_idx, dtype=torch.long)
    tgt_batch = torch.full((b, max_tgt), pad_idx, dtype=torch.long)

    for i, s in enumerate(srcs):
        src_batch[i, : s.size(0)] = s
    for i, t in enumerate(tgts):
        tgt_batch[i, : t.size(0)] = t

    return src_batch, torch.tensor(src_lens, dtype=torch.long), tgt_batch, torch.tensor(tgt_lens, dtype=torch.long)


# -------------------------
# Small metric helpers
# -------------------------
def align_targets_to_logits(tgt_batch: torch.LongTensor, T: int, pad_idx: int, device: torch.device) -> torch.LongTensor:
    """
    If logits length T differs from target length, trim or pad targets to T.
    """
    b = tgt_batch.size(0)
    if tgt_batch.size(1) == T:
        return tgt_batch
    if tgt_batch.size(1) > T:
        return tgt_batch[:, :T]
    pad_extra = torch.full((b, T - tgt_batch.size(1)), pad_idx, dtype=torch.long, device=device)
    return torch.cat([tgt_batch.to(device), pad_extra], dim=1)


def token_accuracy_from_logits(logits: torch.Tensor, tgt_ids: torch.LongTensor, pad_idx: int) -> float:
    """
    logits: [b, T, V], tgt_ids: [b, T]
    returns scalar accuracy (float)
    """
    preds = logits.argmax(dim=-1)
    mask = tgt_ids != pad_idx
    correct = (preds == tgt_ids) & mask
    denom = mask.sum().item()
    return (correct.sum().item() / (denom + 1e-12))


def sequence_accuracy(logits: torch.Tensor, tgt_ids: torch.LongTensor, pad_idx: int) -> float:
    """
    Exact-match sequence accuracy (compares up to true target length for each sample).
    """
    preds = logits.argmax(dim=-1)
    b = preds.size(0)
    exact = 0
    for i in range(b):
        true_len = (tgt_ids[i] != pad_idx).sum().item()
        if true_len == 0:
            continue
        if preds[i, :true_len].tolist() == tgt_ids[i, :true_len].tolist():
            exact += 1
    return exact / float(b)


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    pad_idx: int,
    epochs: int = 20,
    lr: float = 1e-4,
    teacher_forcing_prob: float = 0.5,
    grad_clip: float = 1.0,
    patience: int = 3,
    device: torch.device = None,
    save_path: str = "best_model.pth",
) -> Dict[str, Any]:
    """
    Train loop for MazeRNN. Leaves data loading to caller (not internal).
    Returns: dict with best model path, best_val_seq_acc, best_epoch.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx, reduction="sum")

    best_val_seq_acc = -1.0
    best_epoch = -1
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        # ---- train epoch ----
        model.train()
        total_loss = 0.0
        total_tok_acc = 0.0
        total_seq_acc = 0.0
        n = 0

        for src_batch, src_lens, tgt_batch, tgt_lens in train_loader:
            src_batch = src_batch.to(device)
            tgt_batch = tgt_batch.to(device)
            src_lens = src_lens.to(device)

            optimizer.zero_grad()
            logits, _ = model(src_batch, src_lens, tgt_batch, teacher_forcing_prob=teacher_forcing_prob)
            b, T, V = logits.shape
            tgt_trim = align_targets_to_logits(tgt_batch, T, pad_idx, device)
            loss = criterion(logits.view(-1, V), tgt_trim.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            total_loss += loss.item()
            total_tok_acc += token_accuracy_from_logits(logits, tgt_trim, pad_idx) * b
            total_seq_acc += sequence_accuracy(logits, tgt_trim, pad_idx) * b
            n += b

        train_loss = total_loss / max(n, 1)
        train_tok = total_tok_acc / max(n, 1)
        train_seq = total_seq_acc / max(n, 1)

        # ---- validation ----
        model.eval()
        val_loss = 0.0
        val_tok = 0.0
        val_seq = 0.0
        m = 0
        with torch.no_grad():
            for src_batch, src_lens, tgt_batch, tgt_lens in val_loader:
                src_batch = src_batch.to(device)
                tgt_batch = tgt_batch.to(device)
                src_lens = src_lens.to(device)

                logits, _ = model(src_batch, src_lens, tgt_batch, teacher_forcing_prob=0.0)
                b, T, V = logits.shape
                tgt_trim = align_targets_to_logits(tgt_batch, T, pad_idx, device)
                loss = criterion(logits.view(-1, V), tgt_trim.view(-1))

                val_loss += loss.item()
                val_tok += token_accuracy_from_logits(logits, tgt_trim, pad_idx) * b
                val_seq += sequence_accuracy(logits, tgt_trim, pad_idx) * b
                m += b

        val_loss /= max(m, 1)
        val_tok /= max(m, 1)
        val_seq /= max(m, 1)

        print(f"Epoch {epoch}/{epochs} | train_loss {train_loss:.4f} tok_acc {train_tok:.4f} seq_acc {train_seq:.4f} "
              f"| val_loss {val_loss:.4f} tok_acc {val_tok:.4f} seq_acc {val_seq:.4f}")

        # early stopping / checkpoint
        if val_seq > best_val_seq_acc:
            best_val_seq_acc = val_seq
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save({"epoch": epoch, "model_state": model.state_dict()}, save_path)
            print(f"  Saved best model -> {save_path}")
        else:
            epochs_no_improve += 1
            print(f"  No improvement for {epochs_no_improve} epochs.")

        if epochs_no_improve >= patience:
            print("Early stopping triggered.")
            break

    return {"best_model_path": save_path, "best_val_seq_acc": best_val_seq_acc, "best_epoch": best_epoch}






