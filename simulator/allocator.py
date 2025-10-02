from dataclasses import dataclass
from typing import Optional

@dataclass
class MemoryPage:
    page_id: int
    hash: Optional[int]

@dataclass
class MemoryChunk:
    chunk_id: int
    free_pages: list[MemoryPage]

class BaseAllocator:

    def allocate_slots(
        self, 
        req_id: int,
        tokens: list[int], # The last `num_new_tokens` toks in tokens are newly scheduled.
        num_new_tokens: int,
    ) -> list[int]:
        pass

    def free(
        self,
        req_id: int,
    ):
        pass

class NaiveAllocator(BaseAllocator):
    def __init__(
        self,
        num_pages: int,
        page_size: int,
    ):
        self.free_pages = [
            MemoryPage(
                page_id=i, 
                hash=None
            ) for i in range(num_pages)
        ]
        self.page_size = page_size

        self.req_id_to_pages_mapping: dict[str, list[MemoryPage]] = {}
        self.req_id_to_num_toks_mapping: dict[str, int] = {}

        self.hash_to_free_page_mapping: dict[int, MemoryPage] = {}

    def allocate_slots(
        self, 
        req_id: int,
        tokens: list[int], # The last `num_new_tokens` toks in tokens are newly scheduled.
        num_new_tokens: int,
    ) -> bool:
        # print("call to allocate slots")
        allocated_pages = self.req_id_to_pages_mapping.get(req_id, [])
        num_allocated_slots = self.req_id_to_num_toks_mapping.get(req_id, 0)

        num_new_pages = (num_allocated_slots + num_new_tokens - 1) // \
            self.page_size + 1 - len(allocated_pages)

        # Get prev hash
        prev_hash = None
        if len(allocated_pages) > 0:
            prev_hash = allocated_pages[-1].hash

        if num_new_pages <= 0:
            # Update hash if it's a full chunk
            if (num_allocated_slots + num_new_tokens) % self.page_size == 0:
                new_hash = hash((prev_hash, tokens[-self.page_size:]))
                assert len(allocated_pages) > 0
                allocated_pages[-1].hash = new_hash
                self.hash_to_free_page_mapping[new_hash] = allocated_pages[-1]
            return True

        if len(self.free_pages) < num_new_pages:
            return False
        
        # Update last unfull chunk's hash
        num_hashed_pages = num_allocated_slots // self.page_size
        prev_hash = None
        if num_allocated_slots % self.page_size != 0:
            assert allocated_pages[-1].hash is None, (
                "The last page should not be hashed yet"
            )
            if len(allocated_pages) > 1:
                prev_hash = allocated_pages[-2].hash
            last_chunk_start = num_hashed_pages * self.page_size
            last_chunk_end = (num_hashed_pages + 1) * self.page_size
            prev_hash = hash((
                prev_hash, 
                tuple(tokens[last_chunk_start: last_chunk_end])
            ))
            allocated_pages[-1].hash = prev_hash
            num_hashed_pages += 1
        
        # Update new allocated pages' hash
        new_allocated_pages = self.free_pages[:num_new_pages]
        for new_allocated_page in new_allocated_pages:
            self.hash_to_free_page_mapping.pop(new_allocated_page.hash, None)
            new_allocated_page.hash = None

            chunk_start = num_hashed_pages * self.page_size
            chunk_end = (num_hashed_pages + 1) * self.page_size
            if chunk_end > len(tokens):
                break
            new_hash = hash((
                prev_hash, 
                tuple(tokens[chunk_start: chunk_end])
            ))
            new_allocated_page.hash = new_hash
            prev_hash = new_hash
            num_hashed_pages += 1


        self.free_pages = self.free_pages[num_new_pages:]

        allocated_pages.extend(new_allocated_pages)
        self.req_id_to_pages_mapping[req_id] = allocated_pages

        self.req_id_to_num_toks_mapping[req_id] = \
            num_allocated_slots + num_new_tokens

        return True

    def free(
        self,
        req_id: int,
    ):
        # print("call to free")
        allocated_pages = self.req_id_to_pages_mapping.pop(req_id)
        for page in reversed(allocated_pages):
            self.free_pages.append(page)
            if page.hash is not None:
                self.hash_to_free_page_mapping[page.hash] = page
        self.req_id_to_num_toks_mapping.pop(req_id, None)
    
    def try_hit(
        self, 
        req_id: str,
        token_ids: list[int],
        pin: bool=True,
    ) -> int:
        # print("call to try_hit_in_gpu")
        num_hit_tokens = 0
        hit_pages = []
        hit_pages_indexes = set()
        prev_hash = None
        token_ids = tuple(token_ids)
        for i in range(0, len(token_ids), self.page_size):
            if i + self.page_size > len(token_ids):
                break
            curr_hash = hash((prev_hash, token_ids[i:i+self.page_size]))
            if curr_hash not in self.hash_to_free_page_mapping:
                break
            num_hit_tokens += self.page_size
            if pin:
                hit_page = self.hash_to_free_page_mapping.pop(curr_hash)
                hit_pages.append(hit_page)
                hit_pages_indexes.add(hit_page.page_id)
            prev_hash = curr_hash
        
        if pin:
            self.free_pages = [p for p in self.free_pages if p.page_id not in hit_pages_indexes]

            self.req_id_to_num_toks_mapping[req_id] = num_hit_tokens
            self.req_id_to_pages_mapping[req_id] = hit_pages

        return num_hit_tokens

class ContigAllocator(BaseAllocator):
    def __init__(
        self,
        num_pages: int,
        chunk_size: int,
        max_open_chunks: int,
    ):
        assert num_pages % chunk_size == 0

        self.num_chunks = num_pages // chunk_size
        assert self.num_chunks >= max_open_chunks

        self.free_pages = [i for i in range(num_pages)]
        self.free_chunks = [
            MemoryChunk(
                chunk_id=i,
                free_pages=[MemoryPage(
                        page_id=i * chunk_size + j, hash=None
                    ) for j in range(chunk_size)
                ]
            ) for i in range(self.num_chunks)
        ]
