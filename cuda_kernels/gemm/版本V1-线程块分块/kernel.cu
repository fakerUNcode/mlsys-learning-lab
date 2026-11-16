// 阅读位置：gemm/版本V1-线程块分块/kernel.cu
// 职责与领读：原文版本主线：4.1；本文件版本V1-线程块分块。先看线程装载，再看本版计算/交接，最后看启动参数。
// 本次只展开原有语句并加注释，不新增调参、精度路线或性能机制。
// 资源约定：设备输入/输出只借用，分配与释放由common/api.cu管理；共享数据只在本块存活。
// 职责：General Matrix Multiplication（通用矩阵乘法）V1：线程块分块。
// 接收借用设备矩阵，计算Y=alpha*A*B+beta*C；所有输出元素唯一写入者，默认流异步。
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include "common/gemm.cuh"
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include "common/launch.h"
// 匿名命名空间把当前文件的内部助手限制在本编译单元，不向别的版本暴露同名kernel。
namespace {
// 函数领读：block_tile。
// 参数/结果/并发：A/B/C0只读，Y独立；16×16线程共同搬共享片，边界线程补0并继续屏障，不能像朴素版早退。
__global__ void block_tile(const float *A, const float *B, const float *C, float *Y, int M,
                           int N, int K, float alpha, float beta) {
    // 当前块独占A/B两片16×16共享副本，所有线程装齐后可复用，不是原始矩阵的地址视图。
    __shared__ float a[16][16], b[16][16];
    // x/y定位共享片位置，r/c定位全局输出；两套坐标都保留，避免装载与输出下标混淆。
    int x = threadIdx.x, y = threadIdx.y, r = blockIdx.y * 16 + y, c = blockIdx.x * 16 + x;
    // 为本线程唯一输出元素初始化私有小计，沿K或键轴逐项累加，不与其他线程争写。
    float sum = 0;
    // 边界线程也必须参加屏障；缺少的数据补零，不能提前return。
    // 沿K每16项装一片并累加，K不是16倍数时最后一片逐项补0。
    for (int base = 0; base < K; base += 16) {
        // 线程(y,x)负责A当前行/当前K列的一项，越过M或K则补0而非提前退掉共享交接。
        a[y][x] = (r < M && base + x < K) ? A[size_t(r) * K + base + x] : 0.f;
        // B的片内y对应K，x对应输出列；边界检查与A不同，不能机械照抄坐标。
        b[y][x] = (base + y < K && c < N) ? B[size_t(base + y) * N + c] : 0.f;
        // 当前块全线程交接共享状态；不能把屏障移入仅部分线程执行的条件中，下一阶段有跨线程读取。
        __syncthreads();
        // 同一共享片中做16次点积更新，尾片无效位置已补0，不需要改变循环长度。
        for (int k = 0; k < 16; ++k)
            // 同一行多个线程复用a，同一列多个线程复用b；每个sum仍只属本线程。
            sum = fmaf(a[y][k], b[k][x], sum);
        // 当前块全线程交接共享状态；不能把屏障移入仅部分线程执行的条件中，下一阶段有跨线程读取。
        __syncthreads();
    }
    // 只有写最终Y时检查输出边界；无效输出线程之前仍必须参与共享装载和块屏障。
    if (r < M && c < N)
        // 写alpha×点积+beta×原始C0；输出Y独立，重复采样不把上轮Y再当初值。
        Y[size_t(r) * N + c] = alpha * sum + (beta == 0 ? 0.f : beta * C[size_t(r) * N + c]);
}
} // namespace

// 函数领读：gemm_1。
// 参数/结果/并发：A[M,K]/B[K,N]/C0[M,N]只读，Y独立；M/N/K及alpha/beta定义保持不变，当前函数只选本版分支并启动。
void gemm_1(const float *A, const float *B, const float *C, float *Y, int M, int N, int K,
            float alpha, float beta) {
    // 按所声明网格异步启动block_tile，设备指针只借用；这不是普通主机函数同步返回结果。
    block_tile<<<dim3(lab::ceil_div(N, 16), lab::ceil_div(M, 16)), dim3(16, 16)>>>(
        A, B, C, Y, M, N, K, alpha, beta);
}
