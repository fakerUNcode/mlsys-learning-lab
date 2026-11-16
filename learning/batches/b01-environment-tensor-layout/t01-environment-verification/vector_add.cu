// T01 原生 CUDA 向量加法：验证 CUDA Toolkit（nvcc）能为本机架构编译并运行 kernel。
//
// 职责与全局位置：2026-09-27 的 T01 验收曾用一份保存在 /tmp 的同类源码通过
// 本检查，但临时文件未入库，导致"完整重放受限"。本文件是 2026-10-21 按
// [验收报告](../../../../../reports/stage-02/2026-09-27-t01-environment.md) 记录的
// 参数重建的可入库版本：同样的 N=10003、block=256、-O2 -arch=sm_120 与
// 尾部保护逻辑。它验证的是工具链路径（nvcc 编译 → 运行 → 与宿主机结果比对），
// 与 Triton 版（triton_vector_add.py，验证即时编译路径）互不替代。
//
// 编译与运行（PATH 未含 Toolkit 时用绝对路径；sm_120 是本机 Compute Capability 12.0）：
//   /usr/local/cuda-12.8/bin/nvcc -O2 -arch=sm_120 vector_add.cu -o /tmp/vector_add
//   /tmp/vector_add
//
// 输出：设备名、架构、mismatches 数（期望 0）。

#include <cstdio>

// block 内线程数。N=10003 不能被 256 整除：最后一个 block 只有 19 个有效位置，
// 这是历史验收有意选择的输入，用来检查尾部保护（i < N）不是摆设——
// 去掉它会多算 253 个越界位置，读到未分配显存的相邻内存。
#define BLOCK 256

// __global__：标记"由 GPU 执行、从 CPU 侧启动"的函数（CUDA 特有语法）。
// 线程编号 = 所在 block 的起点 + block 内偏移；每个线程处理一个元素。
__global__ void vector_add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    const int n = 10003;
    // 宿主机（CPU）内存先放输入与期望输出；期望值由 CPU 独立计算，
    // 不复用待验证的 GPU 运算——这是 T01 报告强调的"独立参考"原则。
    float *ha = new float[n], *hb = new float[n], *href = new float[n];
    for (int i = 0; i < n; ++i) { ha[i] = float(i); hb[i] = 1.0f; href[i] = ha[i] + hb[i]; }

    // cudaMalloc 分配设备（GPU）内存；返回指针指向显存，CPU 不能直接解引用。
    float *da, *db, *dc;
    cudaMalloc(&da, n * sizeof(float));
    cudaMalloc(&db, n * sizeof(float));
    cudaMalloc(&dc, n * sizeof(float));
    // cudaMemcpy 同步搬运：Host→Device 拷入输入（此后 kernel 才有数据可算）。
    cudaMemcpy(da, ha, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb, n * sizeof(float), cudaMemcpyHostToDevice);

    // 启动配置：grid = ceil(n/BLOCK) 个 block，每 block 256 线程。
    int grid = (n + BLOCK - 1) / BLOCK;
    vector_add<<<grid, BLOCK>>>(da, db, dc, n);
    // kernel 启动是异步的；不带检查地继续可能在"还没算完"时就搬运结果。
    // 返回上一个 CUDA 调用的错误码：启动失败（如架构不匹配）在这里现形。
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { printf("launch error: %s\n", cudaGetErrorString(err)); return 1; }

    // Device→Host 拷回结果；cudaMemcpy 本身同步，拷完即可比对。
    float* hc = new float[n];
    cudaMemcpy(hc, dc, n * sizeof(float), cudaMemcpyDeviceToHost);

    int mismatches = 0;
    for (int i = 0; i < n; ++i)
        if (hc[i] != href[i]) ++mismatches;  // 逐位比较：加法在两侧行为应完全一致

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    printf("n=%d grid=%d mismatches=%d\n", n, grid, mismatches);

    // 释放是显式的：GPU 内存不归 C++ 作用域管理，忘记 cudaMalloc/cudaFree 配对
    // 会一直占着显存直到进程退出（T04 讲的"所有权"在 CUDA 里的对应物）。
    cudaFree(da); cudaFree(db); cudaFree(dc);
    delete[] ha; delete[] hb; delete[] href; delete[] hc;
    return mismatches == 0 ? 0 : 1;
}
