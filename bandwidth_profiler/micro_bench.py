import torch
import random
import time
import lmcache.c_ops as lmc_ops
import ctypes
import math


num_pages = 20000
chunk_size = 2048
page_size = 16
num_layers = 32
num_heads = 8
head_size = 128
kv_shape = [num_layers, 2, num_pages, page_size, num_heads, head_size]
kv_caches = torch.zeros(kv_shape, dtype=torch.bfloat16, device="cuda")
kv_cache_pointers = [kv_caches[i].data_ptr() for i in range(num_layers)]
kv_cache_pointers = torch.tensor(kv_cache_pointers, dtype=torch.int64, device="cuda")


def bench_page_mem_cpy(num_iter, chunk_size, direction="d2h"):
    page_shape = [2, page_size, num_heads, head_size]
    num_pages = num_layers * chunk_size // page_size * num_iter

    tmp_gpu_buffers = [torch.zeros(page_shape, dtype=torch.bfloat16, device="cuda") for _ in range(num_pages)]
    pinned_buffers = [torch.zeros(page_shape, dtype=torch.bfloat16, pin_memory=True) for _ in range(num_pages)]
    
    torch.cuda.synchronize()

    start = time.time()
    if direction == "d2h":
        for i in range(num_pages):
            pinned_buffers[i].copy_(tmp_gpu_buffers[i], non_blocking=True)
            torch.cuda.synchronize()
    else:
        for i in range(num_pages):
            tmp_gpu_buffers[i].copy_(pinned_buffers[i], non_blocking=True)
            torch.cuda.synchronize()
    end = time.time()
    return end - start

# kvcaches -> gpu_buffer -> memobj
def bench_chunk_mem_buffer_cpy(num_iter, chunk_size, direction="d2h"):
    if num_layers > 1:
        chunk_shape = [2, num_layers, chunk_size, num_heads*head_size]
    else:
        chunk_shape = [2, chunk_size, num_heads*head_size]

    tmp_gpu_buffer = torch.zeros(chunk_shape, dtype=torch.bfloat16, device="cuda")
    pinned_buffer = torch.zeros(chunk_shape, dtype=torch.bfloat16, pin_memory=True)
    
    
    page_buffer_size = num_pages * page_size
    slot_mapping = random.sample(range(page_buffer_size), chunk_size*num_iter)
    slot_mapping = torch.tensor(slot_mapping, dtype=torch.int64, device="cuda")
    torch.cuda.synchronize()
    start = time.time()
    if direction == "d2h":
        for i in range(num_iter):
            if num_layers > 1:
                lmc_ops.multi_layer_kv_transfer(
                    tmp_gpu_buffer,
                    kv_cache_pointers,
                    slot_mapping[i*chunk_size:(i+1)*chunk_size],
                    kv_caches[0].device,
                    page_buffer_size,
                    True,
                    False,
                )
            elif num_layers == 1:
                import pdb; pdb.set_trace()
                lmc_ops.single_layer_kv_transfer(
                    tmp_gpu_buffer,
                    kv_caches[0],
                    slot_mapping[i*chunk_size:(i+1)*chunk_size],
                    True,
                    True,
                    True,
                )
            #import pdb; pdb.set_trace()
            pinned_buffer.copy_(tmp_gpu_buffer, non_blocking=True)
            torch.cuda.synchronize()
    else:
        for i in range(num_iter):
            tmp_gpu_buffer.copy_(pinned_buffer, non_blocking=True)
            
            if num_layers > 1:
                lmc_ops.multi_layer_kv_transfer(
                    tmp_gpu_buffer,
                    kv_cache_pointers,
                    slot_mapping[i*chunk_size:(i+1)*chunk_size],
                    kv_caches[0].device,
                    page_buffer_size,
                    False,
                    False,
                )
            elif num_layers == 1:
                lmc_ops.single_layer_kv_transfer(
                    tmp_gpu_buffer,
                    kv_caches[0],
                    slot_mapping[i*chunk_size:(i+1)*chunk_size],
                    False,
                    True,
                    True,
                )
            torch.cuda.synchronize()
    end = time.time()
    return end - start

# kvcaches -> gpu_buffer -> memobj
def bench_chunk_mem_buffer_only_cpy(num_iter, chunk_size, direction="d2h"):
    chunk_shape = [2, num_layers, chunk_size, num_heads*head_size]


    tmp_gpu_buffers = [torch.zeros(chunk_shape, dtype=torch.bfloat16, device="cuda") for _ in range(num_iter)]
    pinned_buffers = [torch.zeros(chunk_shape, dtype=torch.bfloat16, pin_memory=True) for _ in range(num_iter)]
    
    torch.cuda.synchronize()
    start = time.time()
    if direction == "d2h":
        for i in range(num_iter):
            pinned_buffers[i].copy_(tmp_gpu_buffers[i], non_blocking=True)
        torch.cuda.synchronize()
    else:
        for i in range(num_iter):
            tmp_gpu_buffers[i].copy_(pinned_buffers[i], non_blocking=True)
        torch.cuda.synchronize()
    end = time.time()
    return end - start

def bench_chunk_mem_direct_cpy(num_iter, chunk_size, direction="d2h"):
    chunk_shape = [2, num_layers, chunk_size, num_heads*head_size]
    
    # pinned_buffer = torch.zeros(chunk_shape, dtype=torch.bfloat16, pin_memory=True)
    
    size = math.prod(chunk_shape) * 2

    pinned_buffers = []
    for _ in range(num_iter):
        ptr = lmc_ops.alloc_pinned_ptr(size, 0)
        array_type = ctypes.c_uint8 * size
        buf = array_type.from_address(ptr)
        pinned_buffer = torch.frombuffer(buf, dtype=torch.uint8)
        pinned_buffer = pinned_buffer.view(dtype=torch.bfloat16)
        pinned_buffer = pinned_buffer.view(chunk_shape)
        pinned_buffers.append(pinned_buffer)
    
    page_buffer_size = num_pages * page_size
    slot_mapping = random.sample(range(page_buffer_size), chunk_size*num_iter)
    slot_mapping = torch.tensor(slot_mapping, dtype=torch.int64, device="cuda")

    torch.cuda.synchronize()
    start = time.time()
    if direction == "d2h":
        for i in range(num_iter):
            torch.cuda.synchronize()
            t = time.time()
            lmc_ops.multi_layer_kv_transfer(
                pinned_buffers[i],
                kv_cache_pointers,
                slot_mapping[i*chunk_size:(i+1)*chunk_size],
                kv_caches[0].device,
                page_buffer_size,
                True,
                False,
            )
        torch.cuda.synchronize()
            # print(f"iter {i} time: {(time.time()-t)*1000}ms")
    else:
        for i in range(num_iter):
            lmc_ops.multi_layer_kv_transfer(
                pinned_buffers[i],
                kv_cache_pointers,
                slot_mapping[i*chunk_size:(i+1)*chunk_size],
                kv_caches[0].device,
                page_buffer_size,
                False,
                False,
            )
        torch.cuda.synchronize()

    end = time.time()
    return end - start

num_iter = 100
total_size = num_iter*chunk_size*2*num_layers*head_size*num_heads*2/1e9

elapsed_d2h = bench_page_mem_cpy(num_iter, chunk_size)
print(f"bench_page_mem_cpy (d2h): {total_size/(elapsed_d2h)} GB/s")
elapsed_h2d = bench_page_mem_cpy(num_iter, chunk_size, direction="h2d")
print(f"bench_page_mem_cpy (h2d): {total_size/(elapsed_h2d)} GB/s")

elapsed_d2h = bench_chunk_mem_buffer_cpy(num_iter, chunk_size)
print(f"bench_chunk_mem_buffer_cpy (d2h): {total_size/(elapsed_d2h)} GB/s")
elapsed_h2d = bench_chunk_mem_buffer_cpy(num_iter, chunk_size, direction="h2d")
print(f"bench_chunk_mem_buffer_cpy (h2d): {total_size/(elapsed_h2d)} GB/s")

elapsed_d2h = bench_chunk_mem_buffer_only_cpy(num_iter, chunk_size)
print(f"bench_chunk_mem_buffer_only_cpy (d2h): {total_size/(elapsed_d2h)} GB/s")
elapsed_h2d = bench_chunk_mem_buffer_only_cpy(num_iter, chunk_size, direction="h2d")
print(f"bench_chunk_mem_buffer_only_cpy (h2d): {total_size/(elapsed_h2d)} GB/s")

elapsed_d2h = bench_chunk_mem_direct_cpy(num_iter, chunk_size)
print(f"bench_chunk_mem_direct_cpy (d2h): {total_size/(elapsed_d2h)} GB/s")
elapsed_h2d = bench_chunk_mem_direct_cpy(num_iter, chunk_size, direction="h2d")
print(f"bench_chunk_mem_direct_cpy (h2d): {total_size/(elapsed_h2d)} GB/s")