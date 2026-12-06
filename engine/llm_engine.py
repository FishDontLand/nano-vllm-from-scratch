import torch
import torch.nn as nn
from .block_manager import BlockManager
from .model_runner import ModelRunner
from .sequence import Sequence
import timeit

class LLMEngine:
  def __init__(self, model: nn.Module, num_blocks: int,
               max_seq_len: int, block_size: int=256):
    self.model = model
    self.block_manager = BlockManager(num_blocks, block_size)
    self.model_runner = ModelRunner(model, num_blocks, block_size)
    self.max_seq_len = max_seq_len
    self.last_stats = dict()
    self.profile_stat = dict()
    assert self.max_seq_len <= self.model.max_seq_len

  def generate(self, prompts: list[list[int]], max_new_tokens: int, eos_token_id: int, profile: bool=False) -> list[list[int]]:
    if profile:
      torch.cuda.synchronize()
      self.profile_stat = dict()
      start = timeit.default_timer()

    seq_lst = []
    outputs = [None] * len(prompts)
    seq_idx = []

    try:
      for i in range(len(prompts)):
        p = prompts[i]
        seq = Sequence(p, max_new_tokens, eos_token_id, self.max_seq_len)
        if not seq.is_finished():
          self.block_manager.allocate(seq)
          seq_lst.append(seq)
          seq_idx.append(i)
        else:
          outputs[i] = seq.completion_token_ids

              
      peak_assigned_blocks = 0
      peak_cached_tokens = 0
      output_tokens = 0
      decode_tokens = 0
      
      for model_steps in range(max_new_tokens):
        if len(seq_lst) == 0:
          break

        if model_steps == 0:
          next_tokens = self.model_runner.run(
            seq_lst, is_prefill=True
          )
  
          if profile:
            torch.cuda.synchronize()
            end = timeit.default_timer()
            self.profile_stat['ttft'] = end - start
        else:
          next_tokens = self.model_runner.run(
            seq_lst, is_prefill=False
          )
          decode_tokens += len(next_tokens)
        output_tokens += len(next_tokens)
        
        assigned_blocks = self.block_manager.num_blocks - len(self.block_manager.free_blocks)
        peak_assigned_blocks = max(peak_assigned_blocks, assigned_blocks)
        self.last_stats['peak_assigned_blocks'] = peak_assigned_blocks

        cached_tokens = 0
        for seq in seq_lst:
          cached_tokens += len(seq)
        peak_cached_tokens = max(peak_cached_tokens, cached_tokens)
        self.last_stats['peak_cached_tokens'] = peak_cached_tokens
        
        self.last_stats['model_steps'] = model_steps + 1

        to_drop = set()
        for idx in range(len(seq_lst)):
          token = next_tokens[idx]
          seq = seq_lst[idx]
          seq.append_token(token)
          if seq.is_finished():
            to_drop.add(idx)
            outputs[seq_idx[idx]] = seq.completion_token_ids
            self.block_manager.deallocate(seq)
       
        seq_idx = [seq_idx[idx] for idx in range(len(seq_lst)) if idx not in to_drop]
        seq_lst = [seq_lst[idx] for idx in range(len(seq_lst)) if idx not in to_drop]
        
        for seq in seq_lst:
          self.block_manager.allocate(seq)

      for seq, idx in zip(seq_lst, seq_idx):
        self.block_manager.deallocate(seq)
        outputs[idx] = seq.completion_token_ids

      if profile:
        torch.cuda.synchronize()
        end = timeit.default_timer()
        self.profile_stat['end_time'] = end - start
        self.profile_stat['allocate_memory'] = self.model_runner.kv_pool.numel() * self.model_runner.kv_pool.element_size()
        self.profile_stat['peak_assigned_memory'] = self.last_stats['peak_assigned_blocks'] * self.block_manager.block_size * self.model_runner.kv_pool.element_size()
        self.profile_stat['output_tokens'] = output_tokens
        self.profile_stat['decode_tokens'] = decode_tokens
      return outputs
        
    except Exception as e:
      for seq in seq_lst:
        self.block_manager.free_blocks = list(range(self.block_manager.num_blocks))

      raise e
        
