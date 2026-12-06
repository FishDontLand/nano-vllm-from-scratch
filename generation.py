import torch
import torch.nn as nn
from model.cache import KVCache 
from model.batching import pack_prompts, batch_prompts
import timeit

def generate_greedy(
    model: nn.Module,
    input_ids: torch.Tensor | list[list[int]],
    max_new_tokens: int,
    eos_token_id: int,
    max_seq_len: int,
    use_cache: bool = False,
    return_embedding: bool = False,
    profile: bool = False
) -> tuple[list[list[int]], list[torch.Tensor], dict]:
  
  profile_stat = dict()
  if profile:
      torch.cuda.synchronize()
      start = timeit.default_timer()

  if type(input_ids) == list:
    input_ids, _ = batch_prompts(input_ids, device=model.lm_head.weight.device)

  embedding_cache = []
  
  if input_ids.size()[-1] >= max_seq_len:
    if profile:
      profile_stat = {
        'ttft': None,
        'end_time': timeit.default_timer() - start,
        'output_tokens': 0,
        'decode_tokens': 0
      }
    return [], embedding_cache, profile_stat
  

  if input_ids.size()[-1] + max_new_tokens > max_seq_len:
     raise ValueError(f"Generated more tokens than capacity!")

  init_seq_len = input_ids.size()[1]
  batch_size = input_ids.size()[0]

  eos_positions = torch.tensor(max_new_tokens - 1, dtype=torch.long, device=input_ids.device).repeat(batch_size)
  has_eos_reached = torch.tensor(False, device=input_ids.device).repeat(batch_size)

  if use_cache:
    
    kv_caches = []
    allocate_memory = 0
    for _ in range(model.num_hidden_layers):
      cache = KVCache(
        input_ids.size()[0],
        min(max_seq_len, input_ids.size()[-1] + max_new_tokens),
        model.num_kv_heads,
        model.head_dim
        )
      allocate_memory += cache.k_cache.numel() * cache.k_cache.element_size() + cache.v_cache.numel() + cache.v_cache.element_size()
      cache.to(input_ids.device)

      kv_caches.append(cache)

    if profile:
      profile_stat['allocate_memory'] = allocate_memory
    
  else:
    kv_caches = None

  with torch.inference_mode():
    model.eval()

    positions = torch.arange(0, input_ids.size()[-1])
    positions = positions.to(input_ids.device)
    positions = positions.repeat(batch_size).view(*input_ids.size())
    
    for i in range(max_new_tokens):
      if use_cache and i > 0:
        embeddings = model(max_arg, positions=positions, caches=kv_caches)
      else:
        embeddings = model(input_ids, positions=positions, caches=kv_caches)
      last_embedding = embeddings[:, [-1], :]
      if return_embedding:
        embedding_cache.append(last_embedding)
      logits = model.compute_logits(last_embedding)
      max_arg = torch.argmax(logits, dim=-1)
      
      if i == 0 and profile:
        torch.cuda.synchronize()
        end = timeit.default_timer()
        profile_stat['ttft'] = end - start

      input_ids = torch.concat([input_ids, max_arg], dim=-1)
      if use_cache:
        positions = torch.tensor(init_seq_len + i, device=input_ids.device, dtype=torch.long).repeat(batch_size, 1)
      else:
        positions = torch.concat([positions,  torch.tensor(init_seq_len + i, device=input_ids.device, dtype=torch.long).repeat(batch_size, 1)], dim=-1)

      is_eos_reached = (max_arg.view(batch_size) == eos_token_id)
      has_eos_reached = has_eos_reached | is_eos_reached
      eos_positions = torch.where(is_eos_reached & (i < eos_positions), i, eos_positions)

      if has_eos_reached.all().item():
        break


    eos_positions = eos_positions.tolist()
    output_ids = input_ids[:, init_seq_len:].tolist()
    outputs = []
    for output, end_position in zip(output_ids, eos_positions):
       outputs.append(output[:(end_position + 1)])

    if profile:
      torch.cuda.synchronize()
      end = timeit.default_timer()
      profile_stat['end_time'] = end - start
      profile_stat['output_tokens'] = sum([len(o) for o in outputs])
      profile_stat['decode_tokens'] = profile_stat['output_tokens'] - input_ids.size()[0]

    return outputs, embedding_cache, profile_stat
  
def generate_greedy_varlen(
    model: nn.Module,
    prompts: list[list[int]],
    max_new_tokens: int,
    eos_token_id: int,
    max_seq_len: int,
    profile: bool=False,
) -> tuple[list[list[int]], dict]:

  profile_stat = dict()
  if profile:
    torch.cuda.synchronize()
    start = timeit.default_timer()
  filtered_prompts = [p for p in prompts if len(p) < max_seq_len]
  is_kept_idx = torch.tensor(
    [i for i in range(len(prompts)) if len(prompts[i]) < max_seq_len],
    dtype=torch.long,
    device=model.lm_head.weight.device
  )

  generations = [[] for _ in range(len(prompts))]

  if len(filtered_prompts) == 0:
    if profile:
      profile_stat = {
        'ttft': None,
        'end_time': timeit.default_timer() - start,
        'output_tokens': 0,
        'decode_tokens': 0,
      }
    return generations, profile_stat

  total_len = sum([min(max_new_tokens + len(p), max_seq_len) for p in filtered_prompts])

  kv_caches = []
  allocate_memory = 0
  for _ in range(model.num_hidden_layers):

    cache = KVCache(
      1,
      total_len,
      model.num_kv_heads,
      model.head_dim
    )
    allocate_memory += cache.k_cache.numel() * cache.k_cache.element_size() + cache.v_cache.numel() * cache.v_cache.element_size()
    cache.to(model.lm_head.weight.device)
    kv_caches.append(cache)

  if profile:
    profile_stat['allocate_memory'] = allocate_memory
 
  packed_prompts, positions, cum_len, _ = pack_prompts(filtered_prompts, model.lm_head.weight.device, max_seq_len)
  init_last_positions = cum_len[1:] - 1
  prompt_not_end = torch.ones_like(
    init_last_positions, device=init_last_positions.device, dtype=torch.bool
  )

  output_tokens = 0
  decode_tokens = 0
  
  with torch.inference_mode():
    model.eval()
    for i in range(max_new_tokens):
      if i == 0:
        embeddings = model(packed_prompts, positions=positions, caches=kv_caches, cum_seq_lens=cum_len, max_prompt_len=max_seq_len)
        last_embedding = embeddings[init_last_positions, :]

      else:
        new_q_len = torch.where(prompt_not_end, 1, 0)
        q_cum_len = new_q_len.cumsum(dim=-1, dtype=torch.int32)
        q_cum_len = torch.concat([
          torch.zeros(*q_cum_len.size()[:-1], 1, dtype=q_cum_len.dtype, device=q_cum_len.device),
          q_cum_len
        ], dim=-1)
        embeddings = model(packed_prompts, positions=positions, caches=kv_caches, cum_seq_lens=q_cum_len, max_prompt_len=max_seq_len)
        last_embedding = embeddings

        decode_tokens += len(last_embedding)

      output_tokens += len(last_embedding)
      logits = model.compute_logits(last_embedding)
      packed_prompts = torch.argmax(logits, dim=-1)

      if i == 0 and profile:
        torch.cuda.synchronize()
        end = timeit.default_timer()
        profile_stat['ttft'] = end - start
      
      update_idx_lst = is_kept_idx[prompt_not_end].tolist()
      packed_prompts_lst = packed_prompts.tolist()
      for idx, token_id in zip(update_idx_lst, packed_prompts_lst):
        generations[idx].append(token_id)

      generated_prompt_len = torch.where(
        prompt_not_end, 1, 0
      )
      
      cum_len[1:] += generated_prompt_len.cumsum(dim=-1)
      packed_prompt_len = (cum_len[1:] - cum_len[:-1])[prompt_not_end]

      condition = (packed_prompts != eos_token_id) & (packed_prompt_len < max_seq_len)
      prompt_not_end[prompt_not_end.clone()] = condition
      if not prompt_not_end.any().item():
        break

      positions = packed_prompt_len[condition] - 1

      packed_prompts = packed_prompts[condition]

    if profile:
      torch.cuda.synchronize()
      end = timeit.default_timer()
      profile_stat['end_time'] = end - start
      profile_stat['output_tokens'] = output_tokens
      profile_stat['decode_tokens'] = decode_tokens


  return generations, profile_stat
        

      


      



