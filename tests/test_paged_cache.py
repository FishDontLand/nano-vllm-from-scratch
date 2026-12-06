"""Focused tests for the paged KV-cache assignment.

Implementation imports are inside tests so VS Code can discover them before the
new modules exist. Checks use public methods and caller-owned inputs/outputs;
no private storage layout or free-block collection is required.
"""
import pytest
import torch

from generation import generate_greedy, generate_greedy_varlen
from model.qwen3 import Qwen3ForCausalLM
from tests.test_generation import tiny_qwen


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_block_manager_lifecycle():
    from engine.sequence import Sequence
    from engine.block_manager import BlockManager, CacheCapacityError

    manager = BlockManager(num_blocks=3, block_size=4)
    a = Sequence([1] * 4, 9, -1, 16)
    b = Sequence([2] * 4, 9, -1, 16)
    assert manager.blocks_needed(a) == manager.blocks_needed(b) == 1
    manager.allocate(a)
    manager.allocate(b)
    assert manager.blocks_needed(a) == manager.blocks_needed(b) == 0

    # Allocating an already-covered request must not consume another block.
    manager.allocate(a)
    for _ in range(4):
        a.append_token(1)
    assert manager.blocks_needed(a) == 1
    manager.allocate(a)
    assert manager.blocks_needed(a) == 0

    # The pool is full: A needs two blocks and B needs one.
    b.append_token(2)
    assert manager.blocks_needed(b) == 1
    with pytest.raises(CacheCapacityError):
        manager.allocate(b)
    assert manager.blocks_needed(a) == 0
    assert manager.blocks_needed(b) == 1

    manager.deallocate(a)
    assert manager.blocks_needed(a) == 2
    manager.allocate(b)
    assert manager.blocks_needed(b) == 0

    # Successful allocation proves that the released capacity is reusable.
    c = Sequence([3] * 4, 1, -1, 16)
    manager.allocate(c)
    with pytest.raises(CacheCapacityError):
        manager.allocate(a)
    manager.deallocate(c)
    manager.deallocate(b)
    manager.deallocate(b)

    # Releasing everything (including a repeated release) restores exactly
    # the original capacity. No inspection of a free-list or counter is needed.
    full = Sequence([4] * 12, 1, -1, 16)
    manager.allocate(full)
    assert manager.blocks_needed(full) == 0
    with pytest.raises(CacheCapacityError):
        manager.allocate(c)
    manager.deallocate(full)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@torch.inference_mode()
def test_paged_cache_write(dtype):
    from model.paged_cache import PagedKVCache

    torch.manual_seed(812)
    # Non-power-of-two head width, strided input rows, and a skipped slot.
    pool = torch.randn(2, 3, 256, 3, 8, device="cuda", dtype=dtype)
    expected = pool.clone().view(2, -1, 3, 8)
    k = torch.randn(6, 3, 8, device="cuda", dtype=dtype)[::2]
    v = torch.randn(6, 3, 8, device="cuda", dtype=dtype)[::2]
    slots = torch.tensor([767, 1, -1], device="cuda", dtype=torch.int64)
    cache = PagedKVCache(pool[0], pool[1])
    cache.write(k, v, slots)

    expected[0, [767, 1]] = k[:2]
    expected[1, [767, 1]] = v[:2]
    # This checks all untouched slots as well as the new writes.
    torch.testing.assert_close(pool, expected.view_as(pool), rtol=0, atol=0)


@requires_cuda
@pytest.mark.parametrize("eos,budget", [(0, 5), (6, 6)], ids=["eos", "capacity"])
def test_paged_generation_matches_individual(tiny_qwen, eos, budget):
    from engine.llm_engine import LLMEngine

    prompts = [[1, 3], [2, 4, 6], [2], [0] * 8]
    original = [p.copy() for p in prompts]
    expected = []
    for prompt in prompts:
        available = min(budget, 8 - len(prompt))
        expected.append([] if available <= 0 else generate_greedy(
            tiny_qwen, torch.tensor([prompt], device="cuda"), available,
            eos, 8, use_cache=False)[0][0])

    engine = LLMEngine(tiny_qwen, num_blocks=3, max_seq_len=8)
    for _ in range(2):
        assert engine.generate(prompts, budget, eos) == expected
    assert engine.generate(prompts, 0, eos) == [[], [], [], []]
    assert generate_greedy_varlen(tiny_qwen, prompts, budget, eos, 8)[0] == expected
    assert prompts == original


@requires_cuda
@torch.inference_mode()
def test_paged_runner_growth_and_reuse():
    from engine.sequence import Sequence
    from engine.block_manager import BlockManager, CacheCapacityError
    from engine.model_runner import ModelRunner

    torch.manual_seed(42)
    model = Qwen3ForCausalLM(32, 2, 32, 48, 4, 2, 16,
                            1e-6, 10000.0, 800, False).cuda().half().eval()
    runner = ModelRunner(model, num_blocks=5, block_size=256)
    manager = BlockManager(num_blocks=5, block_size=256)
    histories = {}

    def request(prompt):
        seq = Sequence(prompt, 10, -1, 800)
        histories[id(seq)] = list(prompt)
        return seq

    def run_and_compare(seqs, is_prefill):
        expected = []
        for seq in seqs:
            # Track inputs/outputs outside Sequence instead of inspecting how
            # the learner represents prompt and completion tokens internally.
            ids = torch.tensor([histories[id(seq)]], device="cuda")
            hidden = model(ids)[:, -1]
            expected.append(model.compute_logits(hidden).argmax(-1).item())
        actual = runner.run(seqs, is_prefill)
        assert actual == expected
        for seq, token in zip(seqs, actual):
            seq.append_token(token)
            histories[id(seq)].append(token)
            assert len(seq) == len(histories[id(seq)])

    a, b = request([1] * 255), request([2] * 257)
    for seq in [a, b]:
        manager.allocate(seq)
    run_and_compare([a, b], True)

    # A crosses a page boundary; request order changes between model steps.
    for order in ([b, a], [a, b]):
        for seq in order:
            manager.allocate(seq)
        run_and_compare(order, False)

    # Occupy the remaining capacity before releasing A. A new request must
    # then fit in released capacity while B retains its history.
    dummy = request([3])
    manager.allocate(dummy)
    c = request([4, 5, 6])
    with pytest.raises(CacheCapacityError):
        manager.allocate(c)
    manager.deallocate(a)
    manager.allocate(c)
    run_and_compare([c], True)
    for seq in [c, b]:
        manager.allocate(seq)
    run_and_compare([c, b], False)

    for seq in [b, c, dummy]:
        manager.deallocate(seq)
    full = Sequence([1] * (5 * 256), 1, -1, 1536)
    manager.allocate(full)
    with pytest.raises(CacheCapacityError):
        manager.allocate(c)
    manager.deallocate(full)


@requires_cuda
@torch.inference_mode()
def test_paged_runner_continues_after_request_finishes():
    """A finishes during decode; B continues, then shares the runner with C.

    The caller owns completion handling and block release. Finished requests
    are removed from subsequent runner calls, not represented by dummy slots.
    Every prediction is checked against an independent full-history forward.
    """
    from engine.sequence import Sequence
    from engine.block_manager import BlockManager, CacheCapacityError
    from engine.model_runner import ModelRunner

    torch.manual_seed(42)
    model = Qwen3ForCausalLM(32, 2, 32, 48, 4, 2, 16,
                            1e-6, 10000.0, 800, False).cuda().half().eval()
    # Each request needs one block throughout this test. With two blocks,
    # admitting C requires the capacity released by A.
    runner = ModelRunner(model, num_blocks=2, block_size=256)
    manager = BlockManager(num_blocks=2, block_size=256)
    histories = {}

    def request(prompt, budget):
        seq = Sequence(prompt, budget, -1, 800)
        histories[id(seq)] = list(prompt)
        return seq

    def finished(seq):
        # Both a method and a property are supported by the assignment.
        value = seq.is_finished
        return value() if callable(value) else value

    def run_and_compare(seqs, is_prefill):
        expected = []
        for seq in seqs:
            assert not finished(seq)
            manager.allocate(seq)
            ids = torch.tensor([histories[id(seq)]], device="cuda")
            hidden = model(ids)[:, -1]
            expected.append(model.compute_logits(hidden).argmax(-1).item())
        if expected == [4, 21]:
            print('here')
        actual = runner.run(seqs, is_prefill)
        assert actual == expected
        for seq, token in zip(seqs, actual):
            seq.append_token(token)
            histories[id(seq)].append(token)
            assert len(seq) == len(histories[id(seq)])

    a = request([1, 7, 3], budget=2)
    b = request([2, 9, 4, 6, 8], budget=10)
    run_and_compare([a, b], is_prefill=True)
    assert not finished(a) and not finished(b)
    run_and_compare([a, b], is_prefill=False)
    assert finished(a) and not finished(b)
    assert len(a.completion_token_ids) == 2
    a_completion = list(a.completion_token_ids)
    a_length = len(a)

    c = request([4, 5, 6, 7], budget=4)
    with pytest.raises(CacheCapacityError):
        manager.allocate(c)
    manager.deallocate(a)

    # Batch shrinks from two requests to one. B must retain its own history.
    for _ in range(2):
        run_and_compare([b], is_prefill=False)
        assert not finished(b)

    # C's prefill overwrites released capacity while B's cache remains live.
    run_and_compare([c], is_prefill=True)
    for order in ([c, b], [b, c]):
        run_and_compare(order, is_prefill=False)
        assert not finished(b) and not finished(c)

    # Finishing/removal must not append more tokens to A or alter its output.
    assert finished(a)
    assert len(a) == a_length
    assert list(a.completion_token_ids) == a_completion
    assert len(b.completion_token_ids) == 6
    assert len(c.completion_token_ids) == 3

    for seq in [b, c]:
        manager.deallocate(seq)


@requires_cuda
@pytest.mark.parametrize("boundary_offset", [-1, 0, 1],
                         ids=["before-boundary", "at-boundary", "after-boundary"])
@torch.inference_mode()
def test_paged_runner_multiblock_lifecycle(boundary_offset):
    """Compare paged generation with full histories across block boundaries.

    Requests start around 256/512-token boundaries, grow during decode,
    finish at different steps, and release blocks for another multi-block
    request. The caller handles allocation, appending, and completion.
    """
    from engine.sequence import Sequence
    from engine.block_manager import BlockManager, CacheCapacityError
    from engine.model_runner import ModelRunner

    torch.manual_seed(42)
    model = Qwen3ForCausalLM(32, 2, 32, 48, 4, 2, 16,
                            1e-6, 10000.0, 800, False).cuda().half().eval()
    # The installed FlashAttention paged backend requires multiples of 256.
    block_size = 256
    runner = ModelRunner(model, num_blocks=7, block_size=block_size)
    manager = BlockManager(num_blocks=7, block_size=block_size)
    prompt_rng = torch.Generator().manual_seed(123)
    histories = {}
    completed = []

    def request(length, budget):
        prompt = torch.randint(0, 32, (length,), generator=prompt_rng).tolist()
        seq = Sequence(prompt, budget, -1, 800)
        histories[id(seq)] = list(prompt)
        return seq

    def finished(seq):
        value = seq.is_finished
        return value() if callable(value) else value

    def run_and_compare(seqs, is_prefill):
        expected = []
        for seq in seqs:
            assert not finished(seq)
            manager.allocate(seq)
            ids = torch.tensor([histories[id(seq)]], device="cuda")
            hidden = model(ids)[:, -1]
            expected.append(model.compute_logits(hidden).argmax(-1).item())
        actual = runner.run(seqs, is_prefill)
        assert actual == expected, (
            f"prefill={is_prefill}, history_lengths="
            f"{[len(histories[id(seq)]) for seq in seqs]}"
        )
        for seq, token in zip(seqs, actual):
            seq.append_token(token)
            histories[id(seq)].append(token)
            assert len(seq) == len(histories[id(seq)])
        for seq, output, length in completed:
            assert finished(seq)
            assert list(seq.completion_token_ids) == output
            assert len(seq) == length

    def release_finished(seq, expected_tokens):
        assert finished(seq)
        assert len(seq.completion_token_ids) == expected_tokens
        completed.append((seq, list(seq.completion_token_ids), len(seq)))
        manager.deallocate(seq)

    a = request(block_size + 17, budget=3)
    b = request(2 * block_size + boundary_offset, budget=8)
    d = request(block_size + boundary_offset, budget=5)
    run_and_compare([a, b, d], is_prefill=True)
    run_and_compare([d, a, b], is_prefill=False)
    run_and_compare([b, d, a], is_prefill=False)

    # At this point A uses 2 blocks, B uses 3, and D uses 2, including
    # any new blocks required by the boundary crossings during decode.
    c = request(block_size + 11, budget=6)
    with pytest.raises(CacheCapacityError):
        manager.allocate(c)
    release_finished(a, expected_tokens=3)

    run_and_compare([d, b], is_prefill=False)
    # C needs two blocks: it must fit using A's released capacity while
    # both surviving requests keep their existing multi-block histories.
    run_and_compare([c], is_prefill=True)
    run_and_compare([c, b, d], is_prefill=False)
    release_finished(d, expected_tokens=5)

    for order in ([b, c], [c, b], [b, c]):
        run_and_compare(order, is_prefill=False)
    release_finished(b, expected_tokens=8)
    run_and_compare([c], is_prefill=False)
    release_finished(c, expected_tokens=6)

    # All seven blocks must be available again. This allocation-only check
    # does not execute the model on the larger prompt.
    full = Sequence([1] * (7 * block_size), 1, -1, 8 * block_size)
    manager.allocate(full)
    manager.deallocate(full)
