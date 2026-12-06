from enum import Enum
from itertools import count

class SequenceStatus:
    FINISHED = 0
    RUNNING = 1
    WAITING = 2


class Sequence:
    _ids = count()

    def __init__(self, prompt: list[int], max_new_tokens: int,
                 eos_token_id: int, max_seq_len: int):
        self.token_ids = [t for t in prompt]
        self.num_prompt_tokens = len(self.token_ids)
        self.max_new_tokens = max_new_tokens
        self.eos_token_id = eos_token_id
        self.max_seq_len = max_seq_len
        self.seq_id = next(self._ids)
        self.num_cached_tokens = 0
        self.block_table = []
        self.status = SequenceStatus.FINISHED if max_new_tokens == 0 or self.num_prompt_tokens >= self.max_seq_len else SequenceStatus.WAITING
        self.completion_token_ids = []

    def __len__(self) -> int:
        return len(self.token_ids) + len(self.completion_token_ids)

    def is_finished(self) -> bool:
        return self.status == SequenceStatus.FINISHED

    def append_token(self, token_id: int) -> None:
        if self.is_finished():
            raise ValueError("Sequence already finished!")
        
        self.completion_token_ids.append(token_id)
        if len(self.completion_token_ids) >= self.max_new_tokens:
            self.status= SequenceStatus.FINISHED
        elif len(self) >= self.max_seq_len:
            self.status = SequenceStatus.FINISHED
        elif token_id == self.eos_token_id:
            self.status = SequenceStatus.FINISHED


    