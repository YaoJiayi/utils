from allocator import (
    MemoryPage,
    MemoryChunk,
    BaseAllocator,
    NaiveAllocator,
    ContigAllocator
)

from transfer_channel import (
    CPUToGPUChannel,
)

class BaseMemoryTier:
    def __init__(self):
        pass


    def allocate_slots_in_gpu(self):
        pass

    def free(self):
        pass

    def try_hit_in_gpu(self):
        pass

    def try_hit_in_remote(self):
        pass

class GPUMemoryTier:
    def __init__(
        self,
        num_gpu_pages: int,
        gpu_page_size: int,
    ):
        self.gpu_allocator = NaiveAllocator(
            num_pages=num_gpu_pages,
            page_size=gpu_page_size
        )


    # TODO: Currently, assume write through to CPU.
    # That is, CPU will have whatever GPU has.
    # Futher, we assume there is no overhead in offloading as
    # prefill speed is always slower than io speed.
    def allocate_slots_in_gpu(
        self,
        req_id: str,
        tokens: list[int],
        num_new_tokens: int,
    ) -> bool:
        # Try allocate in gpu
        alloc_success = self.gpu_allocator.allocate_slots(
            req_id, tokens, num_new_tokens)
        
        return alloc_success
        

    def allocate_slots_in_remote(
        self,
        req_id: str,
        tokens: list[int],
        num_new_tokens: int,
    ) -> bool:
        return False
        

    def free_slots_in_gpu(
        self,
        req_id: str,
    ):
        self.gpu_allocator.free(req_id)
    
    def free_slots_in_remote(
        self,
        req_id: str,
    ):
        pass

    def try_hit_in_gpu(
        self,
        req_id: str,
        token_ids: list[int]
    ) -> int:
        num_gpu_hit_toks = self.gpu_allocator.try_hit(req_id, token_ids)
        print(f"GPU hit {num_gpu_hit_toks} tokens")
        return num_gpu_hit_toks

    def try_hit_in_remote(
        self,
        req_id: str,
        token_ids: list[int]
    ) -> tuple[int, float]:
        return 0, 0.0

class GPUCPUMemoryTier:
    def __init__(
        self,
        num_gpu_pages: int,
        num_cpu_pages: int,
        gpu_page_size: int,
        cpu_page_size: int,
    ):
        self.gpu_allocator = NaiveAllocator(
            num_pages=num_gpu_pages,
            page_size=gpu_page_size
        )
        self.cpu_allocator = NaiveAllocator(
            num_pages=num_cpu_pages,
            page_size=cpu_page_size
        )
        self.h2d_channel = CPUToGPUChannel()

        self.min_page_size = min(gpu_page_size, cpu_page_size)

        # TODO: remove this hard code
        self.size_per_tok = 8 * 128 * 2 * 32



    # TODO: Currently, assume write through to CPU.
    # That is, CPU will have whatever GPU has.
    # Futher, we assume there is no overhead in offloading as
    # prefill speed is always slower than io speed.
    def allocate_slots_in_gpu(
        self,
        req_id: str,
        tokens: list[int],
        num_new_tokens: int,
    ) -> bool:
        # Try allocate in gpu
        alloc_success = self.gpu_allocator.allocate_slots(
            req_id, tokens, num_new_tokens)
        
        return alloc_success
        

    def allocate_slots_in_remote(
        self,
        req_id: str,
        tokens: list[int],
        num_new_tokens: int,
    ) -> bool:
        # TODO: Try hit in cpu (i.e., remote) with mask
        num_cpu_hit_toks = self.cpu_allocator.try_hit(
            req_id, tokens, pin=False)

        # Try allocate (and put) in cpu
        # Need to free immediately since we assume
        # store doesn't take anytime.
        alloc_success = self.cpu_allocator.allocate_slots(
            req_id, tokens, len(tokens) - num_cpu_hit_toks)
        self.free_slots_in_remote(req_id)

        if not alloc_success:
            print("Remote allocation failed! Storing is skipped.")
        return alloc_success
        

    def free_slots_in_gpu(
        self,
        req_id: str,
    ):
        self.gpu_allocator.free(req_id)
    
    def free_slots_in_remote(
        self,
        req_id: str,
    ):
        self.cpu_allocator.free(req_id)

    def try_hit_in_gpu(
        self,
        req_id: str,
        token_ids: list[int]
    ) -> int:
        num_gpu_hit_toks = self.gpu_allocator.try_hit(req_id, token_ids)
        print(f"GPU hit {num_gpu_hit_toks} tokens")
        return num_gpu_hit_toks

    # TODO: remove this hard code
    def _num_tokens_to_size(
        self,
        num_tokens: int,
    ) -> int:
        return 0
    
    # TODO: support mask
    def try_hit_in_remote(
        self,
        req_id: str,
        token_ids: list[int],
        num_gpu_hit_toks: int,
        current_time: float,
    ) -> tuple[int, float]:
        num_cpu_hit_toks = self.cpu_allocator.try_hit(req_id, token_ids)
        if num_cpu_hit_toks <= num_gpu_hit_toks:
            print(f"Remote hit {num_cpu_hit_toks} tokens, no new hit")
            self.free_slots_in_remote(req_id)
            return 0, 0.0
    
        num_extra_hit_tokens = num_cpu_hit_toks - num_gpu_hit_toks
        alloc_success = self.gpu_allocator.allocate_slots(
            req_id, token_ids[:num_cpu_hit_toks], num_extra_hit_tokens)
        if not alloc_success:
            print("GPU allocation failed! Loading is skipped.")
            self.free_slots_in_remote(req_id)
            return 0, 0.0
        
        # Get transfer size and time
        transfer_size = num_extra_hit_tokens * self.size_per_tok
        transfer_time = self.h2d_channel.get_transfer_time(
            current_time, transfer_size)

        return num_extra_hit_tokens, transfer_time