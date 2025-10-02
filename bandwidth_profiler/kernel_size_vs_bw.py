import torch
import random
import time
import lmcache.c_ops as lmc_ops
import ctypes
import math
from matplotlib import pyplot as plt

# in bytes
# 128KB, 1MB, 4MB, 16MB, 64MB, 256MB
sizes = [128*1024, 
         1024**2, 4*1024**2, 16*1024**2, 64*1024**2, 256*1024**2]
num_iter = 30
num_pages = 20000
page_size = 16
num_layers = 32
num_heads = 8
head_size = 128
hidden_dim = num_heads * head_size
kv_shape = [num_layers, 2, num_pages, page_size, num_heads, head_size]
kv_caches = torch.zeros(kv_shape, dtype=torch.bfloat16, device="cuda")
kv_cache_pointers = [kv_caches[i].data_ptr() for i in range(num_layers)]
kv_cache_pointers = torch.tensor(kv_cache_pointers, dtype=torch.int64, device="cuda")

def bench_chunk_mem_direct_cpy(num_iter, size_in_bytes, direction="d2h"):
    chunk_size = size_in_bytes // (num_layers * 2 * hidden_dim * 2)
    chunk_shape = [2, num_layers, chunk_size, hidden_dim]
    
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


sizes_in_mb = [s / (1024**2) for s in sizes]
sizes_in_gb = [s / (1024**3) for s in sizes]
bws_d2h = []
bws_h2d = []

for idx, size_in_bytes in enumerate(sizes):
    time_d2h = bench_chunk_mem_direct_cpy(num_iter, size_in_bytes, direction="d2h")
    bw_d2h = sizes_in_gb[idx] * num_iter / time_d2h
    time_h2d = bench_chunk_mem_direct_cpy(num_iter, size_in_bytes, direction="h2d")
    bw_h2d = sizes_in_gb[idx] * num_iter / time_h2d
    print(f"Size: {sizes_in_mb[idx]} MB, D2H: {bw_d2h:.2f} GB/s, H2D: {bw_h2d:.2f} GB/s")
    bws_d2h.append(bw_d2h)
    bws_h2d.append(bw_h2d)

plt.figure(figsize=(10, 6))
plt.plot(sizes_in_mb, bws_d2h, marker='o', label='Device to Host (D2H)')
plt.xticks(sizes_in_mb)
plt.xlabel('Msg Size (MB)')
plt.ylabel('Bandwidth (GB/s)')
plt.savefig("figs/d2h_kernel_size_vs_bw.png")

plt.figure(figsize=(10, 6))
plt.plot(sizes_in_mb, bws_h2d, marker='o', label='Host to Device (H2D)')
plt.xticks(sizes_in_mb)
plt.xlabel('Msg Size (MB)')
plt.ylabel('Bandwidth (GB/s)')
plt.savefig("figs/h2d_kernel_size_vs_bw.png")