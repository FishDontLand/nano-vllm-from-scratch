"""Engine lifecycle tests using public calls and returned token histories.

These tests do not require a particular allocator representation or block order.
"""
import pytest
import torch

from generation import generate_greedy
from model.qwen3 import Qwen3ForCausalLM

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture
def lifecycle_model():
    torch.manual_seed(42)
    return Qwen3ForCausalLM(
        32, 2, 32, 48, 4, 2, 16, 1e-6, 10000.0, 800, False
    ).cuda().half().eval()


def _check_retry(engine, model):
    # Two live requests consume the entire two-block pool. Repeated calls
    # check that the same engine remains usable after the failed call.
    prompts = [[1, 3, 5], [2, 4, 6, 8]]
    original = [p.copy() for p in prompts]
    expected = [
        generate_greedy(
            model, torch.tensor([p], device="cuda"), 3, -1, 800,
            use_cache=False
        )[0][0]
        for p in prompts
    ]
    for _ in range(2):
        assert engine.generate(prompts, 3, -1) == expected
    assert prompts == original


@pytest.mark.parametrize("failure_phase", ["prefill", "growth"])
@torch.inference_mode()
def test_engine_allocation_failure_then_retry(lifecycle_model, monkeypatch,
                                             failure_phase):
    from engine.llm_engine import LLMEngine
    from engine.block_manager import CacheCapacityError

    engine = LLMEngine(lifecycle_model, num_blocks=2, max_seq_len=800)
    calls = []
    original_run = engine.model_runner.run

    def record_run(seqs, is_prefill):
        calls.append(is_prefill)
        return original_run(seqs, is_prefill)

    if failure_phase == "prefill":
        # Three nonempty requests cannot fit into two blocks.
        prompts = [[1], [2], [3]]
    else:
        # Prefill fits; another decode step requires additional capacity.
        prompts = [[1] * 256, [2] * 255]
    original_prompts = [p.copy() for p in prompts]

    with monkeypatch.context() as patch:
        patch.setattr(engine.model_runner, "run", record_run)
        with pytest.raises(CacheCapacityError):
            engine.generate(prompts, 4, -1)

    assert calls == ([] if failure_phase == "prefill" else [True])
    assert prompts == original_prompts
    _check_retry(engine, lifecycle_model)


@pytest.mark.parametrize("failure_phase", ["prefill", "decode"])
@torch.inference_mode()
def test_engine_model_failure_then_retry(lifecycle_model, monkeypatch,
                                        failure_phase):
    from engine.llm_engine import LLMEngine

    engine = LLMEngine(lifecycle_model, num_blocks=2, max_seq_len=800)
    original_run = engine.model_runner.run
    injected_error = RuntimeError("test-injected model-step failure")
    calls = []
    fail_on_prefill = failure_phase == "prefill"
    prompts = [[1, 3], [2, 4, 6]]
    original_prompts = [p.copy() for p in prompts]

    def fail_after_execution(seqs, is_prefill):
        # Actually populate the cache before simulating a model-step failure.
        result = original_run(seqs, is_prefill)
        calls.append(is_prefill)
        if is_prefill == fail_on_prefill:
            raise injected_error
        return result

    with monkeypatch.context() as patch:
        patch.setattr(engine.model_runner, "run", fail_after_execution)
        with pytest.raises(RuntimeError) as caught:
            engine.generate(prompts, 4, -1)

    assert caught.value is injected_error
    assert calls == ([True] if fail_on_prefill else [True, False])
    assert prompts == original_prompts
    _check_retry(engine, lifecycle_model)


@pytest.mark.parametrize("finishing_first", [False, True],
                         ids=["continuing-first", "finishing-first"])
@torch.inference_mode()
def test_engine_completion_with_full_pool(lifecycle_model, monkeypatch,
                                         finishing_first):
    """A finishing request makes room for a survivor's next decode step."""
    from engine.llm_engine import LLMEngine

    engine = LLMEngine(lifecycle_model, num_blocks=2, max_seq_len=800)
    continuing_prompt = [1] * 256
    finishing_prompt = [2, 3]
    prompts = ([finishing_prompt, continuing_prompt] if finishing_first
               else [continuing_prompt, finishing_prompt])
    roles = (["finish", "continue"] if finishing_first
             else ["continue", "finish"])
    original_prompts = [p.copy() for p in prompts]
    original_run = engine.model_runner.run
    request_roles = {}
    calls = []

    def controlled_tokens(seqs, is_prefill):
        # Use the real runner for cache/attention execution. Override only
        # sampled tokens to make the desired EOS timing deterministic.
        if is_prefill:
            assert not calls
            assert len(seqs) == 2
            request_roles.update((id(seq), role) for seq, role in zip(seqs, roles))
        else:
            assert len(seqs) == 1
            assert request_roles[id(seqs[0])] == "continue"
        original_run(seqs, is_prefill)
        calls.append(is_prefill)
        step = len(calls)
        return [7 if request_roles[id(seq)] == "finish" else 3 + step
                for seq in seqs]

    with monkeypatch.context() as patch:
        patch.setattr(engine.model_runner, "run", controlled_tokens)
        actual = engine.generate(prompts, max_new_tokens=3, eos_token_id=7)

    expected = ([[7], [4, 5, 6]] if finishing_first
                else [[4, 5, 6], [7]])
    assert actual == expected
    assert calls == [True, False, False]
    assert prompts == original_prompts
    _check_retry(engine, lifecycle_model)
