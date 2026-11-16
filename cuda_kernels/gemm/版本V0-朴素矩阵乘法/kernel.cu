// 阅读位置：gemm/版本V0-朴素矩阵乘法/kernel.cu
// 职责与领读：原文版本主线：4.1；本文件版本V0-朴素矩阵乘法。先看线程装载，再看本版计算/交接，最后看启动参数。
// 本次只展开原有语句并加注释，不新增调参、精度路线或性能机制。
// 资源约定：设备输入/输出只借用，分配与释放由common/api.cu管理；共享数据只在本块存活。
// 职责：General Matrix Multiplication（通用矩阵乘法）V0：朴素矩阵乘法。
// 接收借用设备矩阵，计算Y=alpha*A*B+beta*C；所有输出元素唯一写入者，默认流异步。
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include "common/gemm.cuh"
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include "common/launch.h"
// 匿名命名空间把当前文件的内部助手限制在本编译单元，不向别的版本暴露同名kernel。
namespace {
// 函数领读：naive。
// 参数/结果/并发：A/B/C0只读，Y独立；16×16线程各独占一输出，沿K串行点积，不含块屏障，可对无效输出早退。
__global__ void naive(const float *A, const float *B, const float *C, float *Y, int M, int N,
                      int K, float alpha, float beta) {
    // 二维16×16线程映射到唯一输出(r,c)，网格y沿M行、x沿N列；不是16+16线程。
    int r = blockIdx.y * 16 + threadIdx.y, c = blockIdx.x * 16 + threadIdx.x;
    // 朴素版超出输出范围可直接返回，因为这一路没有后续块屏障或共享装载责任。
    if (r >= M || c >= N)
        // 无有效输出元素的尾线程直接结束；此独占逐元素路径没有后续块屏障，不会漏装别人的共享数据。
        return;
    // 为本线程唯一输出元素初始化私有小计，沿K或键轴逐项累加，不与其他线程争写。
    float sum = 0;
    // 点积沿公共K维从0到K-1，把A对应行与B对应列的乘积相加。
    for (int k = 0; k < K; ++k)
        // 按行主序用A的K行距、B的N行距配对同一个k；不要误读成B转置布局。
        sum = fmaf(A[size_t(r) * K + k], B[size_t(k) * N + c], sum);
    // 写alpha×点积+beta×原始C0；输出Y独立，重复采样不把上轮Y再当初值。
    Y[size_t(r) * N + c] = alpha * sum + (beta == 0 ? 0.f : beta * C[size_t(r) * N + c]);
}
} // namespace

// 函数领读：gemm_0。
// 参数/结果/并发：A[M,K]/B[K,N]/C0[M,N]只读，Y独立；M/N/K及alpha/beta定义保持不变，当前函数只选本版分支并启动。
void gemm_0(const float *A, const float *B, const float *C, float *Y, int M, int N, int K,
            float alpha, float beta) {
    // 按所声明网格异步启动naive，设备指针只借用；这不是普通主机函数同步返回结果。
    naive<<<dim3(lab::ceil_div(N, 16), lab::ceil_div(M, 16)), dim3(16, 16)>>>(A, B, C, Y, M, N,
                                                                              K, alpha, beta);
}
