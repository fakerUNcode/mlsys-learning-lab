// 阅读位置：gemm/版本V2-线程寄存器分块/kernel.cu
// 职责与领读：原文版本主线：4.1；本文件版本V2-线程寄存器分块。先看线程装载，再看本版计算/交接，最后看启动参数。
// 本次只展开原有语句并加注释，不新增调参、精度路线或性能机制。
// 资源约定：设备输入/输出只借用，分配与释放由common/api.cu管理；共享数据只在本块存活。
// 职责：General Matrix Multiplication（通用矩阵乘法）V2：线程寄存器分块。
// 接收借用设备矩阵，计算Y=alpha*A*B+beta*C；所有输出元素唯一写入者，默认流异步。
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include "common/gemm.cuh"
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include "common/launch.h"

// 函数领读：gemm_2。
// 参数/结果/并发：A[M,K]/B[K,N]/C0[M,N]只读，Y独立；M/N/K及alpha/beta定义保持不变，当前函数只选本版分支并启动。
void gemm_2(const float *A, const float *B, const float *C, float *Y, int M, int N, int K,
            float alpha, float beta) {
    // 显式实例化本版线程映射/向量/补齐/阶段/异步参数后启动；按64×64输出片覆盖M/N，固定256线程。
    lab::tiled_gemm<false, false, 0, 1, false>
        <<<dim3(lab::ceil_div(N, 64), lab::ceil_div(M, 64)), 256>>>(A, B, C, Y, M, N, K, alpha,
                                                                    beta);
}
