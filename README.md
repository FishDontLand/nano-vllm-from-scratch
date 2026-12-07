# High-Throughput Inference and Benchmark Engine

A single-GPU PyTorch implementation of Qwen3 inference, inspired by [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm). It runs greedy generation on variable-length prompts and uses a paged key/value (KV) cache to reuse attention state between tokens. On a four-request Qwen3-0.6B benchmark, the engine generated **118.7 output tokens/s**, compared with **34.5** for uncached batched generation on the same inputs.

## Run the engine

From the repository root, set up the environment on a Linux x86-64 machine with a CUDA GPU that supports FlashAttention 2 and BF16. The lockfile targets Python 3.12 and PyTorch 2.7.1 with CUDA 12.8.

```bash
uv sync --locked --python 3.12 --extra flash
source .venv/bin/activate
hf download Qwen/Qwen3-0.6B --local-dir ./checkpoints/Qwen3-0.6B
```

If you already have the checkpoint, use its directory below. The loader reads `config.json`, `model.safetensors`, and the tokenizer files locally.

```python
from pathlib import Path

from transformers import AutoTokenizer

from engine.llm_engine import LLMEngine
from utils.loader import build_model_from_config, load_weights

checkpoint = Path("checkpoints/Qwen3-0.6B")
tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
model = build_model_from_config(checkpoint / "config.json")
load_weights(model, checkpoint)
engine = LLMEngine(model.cuda().eval(), num_blocks=8, block_size=256, max_seq_len=1024)

prompts = ["The capital of France is", "Three applications of linear algebra are"]
prompt_ids = [tokenizer.encode(prompt) for prompt in prompts]
outputs = engine.generate(prompt_ids, max_new_tokens=32, eos_token_id=tokenizer.eos_token_id)
for completion in tokenizer.batch_decode(outputs, skip_special_tokens=True):
    print(completion)
```

`generate` returns one list of newly generated token IDs per prompt, in input order. Each request stops at its output budget, the sequence length limit, or a generated end-of-sequence token.

## How generation works

1. **Prefill.** The runner packs the prompts into one token tensor and records each prompt’s boundaries. One model pass fills the cache and predicts the first output token for every active request.
2. **Decode.** Each remaining request contributes one new token per step. The attention layer writes that token’s keys and values to its assigned slot. FlashAttention reads the sequence’s block table to attend to cached tokens in logical order.
3. **Block reuse.** Requests acquire fixed-size blocks from a shared GPU pool as they grow. When a request finishes, the engine returns its blocks to the pool and continues decoding the remaining requests.

The [engine loop](engine/llm_engine.py) manages request lifetimes. The [model runner](engine/model_runner.py) constructs slot mappings and block tables, and the [attention layer](model/layers.py) uses them during the forward pass.

## Reproduce the benchmark

Run from the repository root with the environment active. Set `CHECKPOINT` to your local model directory.

```bash
CHECKPOINT=./checkpoints/Qwen3-0.6B
for method in batch pack engine; do
  python -m examples.benchmark --path "$CHECKPOINT" --method "$method" \
    --batch_size 512 \
    --batch_size 256 256 256 256 \
    --max_new_tokens 64
done
```

Each occurrence of `--batch_size` defines one batch. Its values are **prompt lengths in tokens**. Thus `--batch_size 512` means one 512-token request. To exercise mixed lengths, append `--batch_size 32 128 256 512` to the benchmark command. The [benchmark driver](examples/benchmark.py) generates seeded token IDs, runs five warmups per batch and method, then reports the mean of ten timed runs.

| Method | What it measures |
| --- | --- |
| `batch` | Greedy generation that recomputes the full sequence at every step. Shorter prompts are right-padded, so equal-length prompts give the cleanest baseline. |
| `naive_cache` | Batched generation with a fixed-capacity KV cache per layer. |
| `pack` | Variable-length prefill and decode with a contiguous KV cache. |
| `engine` | Variable-length prefill and decode with a shared pool of KV blocks. |

### Recorded Qwen3-0.6B results

End-to-end throughput in generated tokens per second, summed across the batch. Both workloads allowed up to 64 new tokens per request.

| Workload | Uncached batch | Packed cache | Paged engine |
| --- | ---: | ---: | ---: |
| 1 request, 512 prompt tokens | 20.2 | 31.2 | 40.3 |
| 4 requests, 256 prompt tokens each | 34.5 | 90.6 | 118.7 |

On the four-request workload the engine delivered **3.4×** the uncached throughput and **1.3×** the packed-cache throughput. Its batch time to first token was **89 ms**, compared with **77 ms** uncached and **114 ms** packed.

- **`ttft`** measures seconds from the start of generation through the first token step. The benchmark loads the model before timing.
- **`throughput`** divides all generated tokens by total generation time (`end_time`).
- **`decode_throughput`** divides tokens generated after the first step by `end_time - ttft`. The four-request engine run reported 122.9 decode tokens/s.
- **`allocate_memory`** for the engine reports the entire preallocated KV pool in MiB. The engine separately records the peak number of blocks assigned to live requests in `engine.last_stats["peak_assigned_blocks"]`.

**Cache capacity example.** At BF16, one 256-token block holds 28 MiB of keys and values across all layers. For prompt lengths of 32, 128, 256, and 512 with a 64-token output budget each, the requests fit in 1 + 1 + 2 + 3 blocks, or **196 MiB**. Reserving 576 positions for each of the four requests would require **252 MiB** at the same precision. That is **22% less capacity** for this workload. This calculation concerns blocks assigned to requests within the pool. [Qwen3-0.6B model dimensions](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json)

## Tests

```bash
python -m pytest -q tests/test_paged_cache.py tests/test_paged_engine_lifecycle.py
```

These tests cover generation against individual requests, cache writes with skipped slots, growth across block boundaries, block reuse after one request finishes, and retry after a failed generation call. For the full suite, run `python -m pytest -q` from the repository root. Two integration tests use different checkpoint paths. The loader test reads `./checkpoints/Qwen3-0.6B`, and the cache test reads `../checkpoints/Qwen3-0.6B`. Both paths can point to the same model directory.
