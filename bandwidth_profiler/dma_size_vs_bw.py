import torch
import time
from matplotlib import pyplot as plt

# in bytes
# 1 KB, 4KB, 64KB, 256KB, 1MB, 4MB, 16MB, 64MB, 256MB
sizes = [1024, 4*1024, 256*1024, 
         1024**2, 4*1024**2, 16*1024**2, 64*1024**2, 256*1024**2]
num_iter = 50

def bench_chunk_mem_buffer_only_cpy(num_iter, size, direction="d2h"):
    chunk_shape = [size,]


    tmp_gpu_buffers = [torch.zeros(chunk_shape, dtype=torch.uint8, device="cuda") for _ in range(num_iter)]
    pinned_buffers = [torch.zeros(chunk_shape, dtype=torch.uint8, pin_memory=True) for _ in range(num_iter)]
    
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

sizes_in_mb = [s / (1024**2) for s in sizes]
sizes_in_gb = [s / (1024**3) for s in sizes]
bws_d2h = []
bws_h2d = []

for idx, size_in_bytes in enumerate(sizes):
    time_d2h = bench_chunk_mem_buffer_only_cpy(num_iter, size_in_bytes, direction="d2h")
    bw_d2h = sizes_in_gb[idx] * num_iter / time_d2h
    time_h2d = bench_chunk_mem_buffer_only_cpy(num_iter, size_in_bytes, direction="h2d")
    bw_h2d = sizes_in_gb[idx] * num_iter / time_h2d
    print(f"Size: {sizes_in_mb[idx]} MB, D2H: {bw_d2h:.2f} GB/s, H2D: {bw_h2d:.2f} GB/s")
    bws_d2h.append(bw_d2h)
    bws_h2d.append(bw_h2d)

plt.figure(figsize=(10, 6))
plt.plot(sizes_in_mb, bws_d2h, marker='o', label='Device to Host (D2H)')
plt.xticks(sizes_in_mb)
plt.xlabel('Msg Size (MB)')
plt.ylabel('Bandwidth (GB/s)')
plt.savefig("figs/d2h_dma_size_vs_bw.png")

plt.figure(figsize=(10, 6))
plt.plot(sizes_in_mb, bws_h2d, marker='o', label='Host to Device (H2D)')
plt.xticks(sizes_in_mb)
plt.xlabel('Msg Size (MB)')
plt.ylabel('Bandwidth (GB/s)')
plt.savefig("figs/h2d_dma_size_vs_bw.png")