import torch
import torch.nn as nn
import numpy as np
from model import batching
import timeit
import argparse

from transformers import AutoTokenizer
from utils.loader import build_model_from_config, load_weights
from pathlib import Path
from generation import generate_greedy_varlen, generate_greedy

from engine.llm_engine import LLMEngine

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

def load_test_config(path: str, batch_choice: list[list[int]], seed:int=23123) -> tuple[nn.Module, AutoTokenizer, list[list[list[int]]]]:
    np.random.seed(seed)

    path = Path(path)
    config_path = path / 'config.json'
    model = build_model_from_config(config_path)
    load_weights(model, path)
    model.to(DEVICE)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True, local_files_only=True)

    token_ids = []
    for batch_seq in batch_choice:
        prompts = []
        for seq_len in batch_seq:
            sample = np.random.randint(
                low=0,
                high=len(tokenizer) - 1,
                size=seq_len,
            )
            
            sample[sample >= tokenizer.eos_token_id] += 1
            sample = sample.tolist()
            prompts.append(sample)
        token_ids.append(prompts)

    return model, tokenizer, token_ids

def aggregate_stats(stat_lst: list[dict]):
    output = dict()
    if 'ttft' in stat_lst[0]:
        output['ttft'] = np.mean([stat['ttft'] for stat in stat_lst])
    if 'end_time' in stat_lst[0]:
        output['end_time'] = np.mean([stat['end_time'] for stat in stat_lst])
    if 'output_tokens' in stat_lst[0] and 'end_time' in stat_lst[0]:
        output['throughput'] = np.mean([stat['output_tokens'] / stat['end_time'] for stat in stat_lst])
    if 'decode_tokens' in stat_lst[0] and 'end_time' in stat_lst[0]:
        output['decode_throughput'] = np.mean([stat['decode_tokens'] / (stat['end_time'] - stat['ttft']) for stat in stat_lst])
    if 'allocate_memory' in stat_lst[0]:
        output['allocate_memory'] = np.mean([stat['allocate_memory'] for stat in stat_lst]) / (2 ** 20)

    return output

def benchmark(model: nn.Module, tokenizer: AutoTokenizer, batch_prompts: list[list[list[int]]], max_new_tokens:int, method: str, warmup_steps: int=5, eval_steps: int=10, max_seq_len: int=1024):
    benchmark_stat_lst = []

    for batch_id, prompts in enumerate(batch_prompts):
        if method == 'batch':
            model.eval()
            for _ in range(warmup_steps):
                generate_greedy(
                    model=model,
                    input_ids=prompts,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=tokenizer.eos_token_id,
                    max_seq_len=max_seq_len,
                    use_cache=False
                )
            engine = None

            
            profile_stat_lst = []
            
            for _ in range(eval_steps):
                output, _, profile_stat = generate_greedy(
                    model=model,
                    input_ids=prompts,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=tokenizer.eos_token_id,
                    max_seq_len=max_seq_len,
                    use_cache=False,
                    profile=True,
                )
                profile_stat_lst.append(profile_stat)
            
            benchmark_stat_lst.append(aggregate_stats(profile_stat_lst))

        elif method == 'naive_cache':

            for _ in range(warmup_steps):
                generate_greedy(
                    model=model,
                    input_ids=prompts,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=tokenizer.eos_token_id,
                    max_seq_len=max_seq_len,
                    use_cache=True,
                )

            engine = None

            profile_stat_lst = []

            for _ in range(eval_steps):
                output, _, profile_stat = generate_greedy(
                    model=model,
                    input_ids=prompts,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=tokenizer.eos_token_id,
                    max_seq_len=max_seq_len,
                    use_cache=True,
                    profile=True
                )
                profile_stat_lst.append(profile_stat)


            benchmark_stat_lst.append(aggregate_stats(profile_stat_lst))

        elif method =='pack':
            for _ in range(warmup_steps):
                generate_greedy_varlen(
                    model=model,
                    prompts=prompts,
                    max_new_tokens=max_new_tokens,
                    max_seq_len=max_seq_len,
                    eos_token_id=tokenizer.eos_token_id
                )
            engine = None

            profile_stat_lst = []

            for _ in range(eval_steps):
                output, profile_stat = generate_greedy_varlen(
                    model=model,
                    prompts=prompts,
                    max_new_tokens=max_new_tokens,
                    max_seq_len=max_seq_len,
                    eos_token_id=tokenizer.eos_token_id,
                    profile=True
                )
                profile_stat_lst.append(profile_stat)

            benchmark_stat_lst.append(aggregate_stats(profile_stat_lst))

        elif method == 'engine':
            batch_size = len(prompts)
            prefill_tokens = sum([len(p) for p in prompts])
            max_tokens = prefill_tokens + batch_size * max_new_tokens
            block_size = 256
            blocks = max_tokens // batch_size 
            
            if blocks * batch_size < max_tokens:
                blocks += 1

            engine = LLMEngine(
                model=model,
                num_blocks=blocks,
                max_seq_len=max_seq_len,
                block_size=block_size
            )

            for _ in range(warmup_steps):
                engine.generate(
                    prompts, max_new_tokens=max_new_tokens,
                    eos_token_id=tokenizer.eos_token_id
                )

            profile_stat_lst = []

            for _ in range(eval_steps):
                output = engine.generate(
                    prompts, max_new_tokens=max_new_tokens,
                    eos_token_id=tokenizer.eos_token_id,
                    profile=True
                )
                profile_stat_lst.append(engine.profile_stat)

            del engine
            benchmark_stat_lst.append(aggregate_stats(profile_stat_lst))
            
        else:
            raise ValueError(f"Unsupported method: {method}")

    return benchmark_stat_lst



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="arguments for benchmarking")
    parser.add_argument("--path",
                        type=str,
                        required=True)
    
    parser.add_argument("--batch_size", 
                        help="sequence length for each batch",
                        action='append', nargs='+',
                        type=int, 
                        required=True)
    
    parser.add_argument("--max_new_tokens",
                        type=int,
                        required=True)

    parser.add_argument("--method",
                        type=str,
                        required=True)

    args = parser.parse_args()

    
    model, tokenizer, test_token_ids = load_test_config(args.path, args.batch_size)
    test_results = benchmark(model, tokenizer, test_token_ids, method=args.method, max_new_tokens=args.max_new_tokens)
    for idx, r in enumerate(test_results):
        print('*' * 20,  f'batch idx: {idx}', '*' * 20)
        for k, v in r.items():
            print(f'{k}, {v:.3f}')

    # model, tokenizer, test_token_ids = load_test_config('../checkpoints/Qwen3-0.6B', [[16, 32]])
    # benchmark(model, tokenizer, test_token_ids, max_new_tokens=5, max_seq_len=1024, method='pack', warmup_steps=0, eval_steps=1)
        

    









        
        