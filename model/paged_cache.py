import torch 
from dataclasses import dataclass

class PagedKVCache:
    def __init__(self, k_cache: torch.Tensor, v_cache: torch.Tensor):
        self.k_cache = k_cache
        self.v_cache = v_cache

    def write(self, k: torch.Tensor, v: torch.Tensor, slot_mapping: torch.Tensor) -> None:
        k_cache_flatten = self.k_cache.view(-1, *self.k_cache.size()[2:])
        v_cache_flatten = self.v_cache.view(-1, *self.v_cache.size()[2:])
        is_written = torch.where(slot_mapping < 0, False, True)
        slot_mapping_filtered = slot_mapping[is_written]
        k_cache_flatten[slot_mapping_filtered, :, :] = k[is_written]
        v_cache_flatten[slot_mapping_filtered, :, :] = v[is_written]
        return

@dataclass
class AttentionContext:
    is_prefill: bool
    slot_mapping: torch.Tensor
    cu_seqlens: torch.Tensor | None=None
    max_seqlen: int = 0
    context_lens: torch.Tensor | None=None
    block_tables: torch.Tensor | None = None
    

    