// vram-ballast: hold N GiB of VRAM until killed, to emulate a smaller GPU.
// Build: nvcc -O2 -arch=sm_120 -o vram-ballast vram-ballast.cu
// Use:   ./vram-ballast 8 &   (holds 8 GiB on device 0; CUDA_VISIBLE_DEVICES picks the GPU)
#include <cstdio>
#include <cstdlib>
#include <csignal>
#include <unistd.h>
#include <cuda_runtime.h>

static void on_signal(int) { _exit(0); }  // driver frees the memory when the process exits

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s <GiB>\n", argv[0]); return 2; }
    double gib = atof(argv[1]);
    size_t bytes = (size_t)(gib * 1024.0 * 1024.0 * 1024.0);
    void *p = nullptr;
    cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) { fprintf(stderr, "cudaMalloc(%zu) failed: %s\n", bytes, cudaGetErrorString(e)); return 1; }
    e = cudaMemset(p, 0, bytes);  // touch every page so it is really resident
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { fprintf(stderr, "cudaMemset failed: %s\n", cudaGetErrorString(e)); return 1; }
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    printf("holding %g GiB (%zu bytes); device free %.2f GiB of %.2f GiB\n", gib, bytes,
           free_b / 1073741824.0, total_b / 1073741824.0);
    fflush(stdout);
    signal(SIGTERM, on_signal);
    signal(SIGINT, on_signal);
    for (;;) pause();
}
