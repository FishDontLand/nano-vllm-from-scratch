from .sequence import Sequence

class CacheCapacityError(RuntimeError):
    pass

class BlockManager:
    def __init__(self, num_blocks: int, block_size: int):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks = list(range(num_blocks))

    def blocks_needed(self, seq: Sequence) -> int:
        remain_tokens = len(seq) - len(seq.block_table) * self.block_size
        if remain_tokens <= 0:
            return 0
        
        additional_blocks = remain_tokens // self.block_size
        if additional_blocks * self.block_size < remain_tokens:
            additional_blocks += 1

        return additional_blocks

    def allocate(self, seq: Sequence) -> None:
        additional_blocks = self.blocks_needed(seq)

        if additional_blocks > len(self.free_blocks):
            raise CacheCapacityError

        for _ in range(additional_blocks):
            seq.block_table.append(self.free_blocks.pop())
        
    def deallocate(self, seq: Sequence) -> None:
        while seq.block_table:
            self.free_blocks.append(seq.block_table.pop())

        seq.num_cached_tokens = 0

    