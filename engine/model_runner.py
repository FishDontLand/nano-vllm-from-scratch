import torch
import torch.nn as nn
from .sequence import Sequence
from model.paged_cache import AttentionContext, PagedKVCache

class ModelRunner:
  def __init__(self, model: nn.Module, num_blocks: int, block_size: int=256):
    self.device = model.lm_head.weight.device
    self.block_size = block_size
    self.num_blocks = num_blocks
    self.kv_pool = torch.empty(
      2, model.num_hidden_layers, num_blocks, block_size, model.num_kv_heads, model.head_dim,
      device=self.device,
      dtype=model.lm_head.weight.dtype
    )
    self.paged_caches = []
    for i in range(model.num_hidden_layers):
      self.paged_caches.append(
        PagedKVCache(
          k_cache=self.kv_pool[0, i],
          v_cache=self.kv_pool[1, i]
        )
      )
    self.model = model.eval()

  def prepare_prefill(self, seqs: list[Sequence]) -> tuple[torch.Tensor, torch.Tensor, AttentionContext]:
    input_ids = []
    positions = []
    cu_seq_lens = [0]
    slot_mapping = []
    max_seq_len = 0
    for seq in seqs:
      if seq.block_table:
        for idx in range(len(seq.block_table)):
          start_idx = seq.block_table[idx] * self.block_size
          if idx < len(seq.block_table) - 1:
            end_idx = start_idx + self.block_size
            slot_mapping += range(start_idx, end_idx)
          else:
            end_idx = start_idx + len(seq) - (len(seq.block_table) - 1) * self.block_size
            slot_mapping += range(start_idx, end_idx)
        
        input_ids += seq.token_ids
        cu_seq_lens.append(cu_seq_lens[-1] + len(seq))
        positions += range(len(seq))
        max_seq_len = max(max_seq_len, len(seq))
      else:
        assert len(seq) == 0, "sequence not assigned with blocks!"

    input_ids = torch.tensor(input_ids, dtype=torch.int64, device=self.device)
    positions = torch.tensor(positions, dtype=torch.int64, device=self.device)
    slot_mapping = torch.tensor(slot_mapping, dtype=torch.int64, device=self.device)
    cu_seq_lens = torch.tensor(cu_seq_lens, dtype=torch.int32, device=self.device)

    context = AttentionContext(
      is_prefill=True,
      slot_mapping=slot_mapping,
      cu_seqlens=cu_seq_lens,
      max_seqlen=max_seq_len,
    )

    return input_ids, positions, context

  def prepare_decode(self, seqs: list[Sequence]) -> tuple[torch.Tensor, torch.Tensor, AttentionContext]:
    input_ids = []
    positions = []
    slot_mapping = []
    max_block_table_size = 0
    
    for seq in seqs:
      input_ids.append(seq.completion_token_ids[-1])
      positions.append(len(seq) - 1)
      slot_mapping.append(seq.block_table[-1] * self.block_size + len(seq) - (len(seq.block_table) - 1) * self.block_size - 1)
      max_block_table_size = max(max_block_table_size, len(seq.block_table))

    block_tables = -torch.ones(len(seqs), max_block_table_size, dtype=torch.int32, device=self.device)
    for i in range(len(seqs)):
      block_tables[i, :len(seqs[i].block_table)] = torch.tensor(seqs[i].block_table, dtype=torch.int32, device=self.device)

    input_ids = torch.tensor(input_ids, dtype=torch.int64, device=self.device)
    positions = torch.tensor(positions, dtype=torch.int64, device=self.device)
    slot_mapping = torch.tensor(slot_mapping, dtype=torch.int64, device=self.device)
      
    context = AttentionContext(
      is_prefill=False,
      slot_mapping=slot_mapping,
      context_lens=torch.tensor([len(s) for s in seqs], dtype=torch.int32, device=self.device),
      block_tables=block_tables
    )

    return input_ids, positions, context


  @torch.inference_mode()
  def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
    if is_prefill:
      input_ids, positions, context = self.prepare_prefill(seqs)
    else:
      input_ids, positions, context = self.prepare_decode(seqs)

    embedding = self.model(
      input_ids, 
      positions, 
      caches=self.paged_caches,
      attention_context=context
    )

    if is_prefill:
      last_embedding = embedding[context.cu_seqlens[1:] - 1]
    else:
      last_embedding = embedding
    
    logits = self.model.compute_logits(last_embedding)
    max_arg = torch.argmax(logits, dim=-1)
    return max_arg.tolist()
  


