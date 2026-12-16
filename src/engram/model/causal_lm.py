from engram.model.block.base import Block


class CausalLM:
    def __init__(self, block: Block, model_dim: int, vocab_size: int) -> None:
        super().__init__()
        self.block = block
