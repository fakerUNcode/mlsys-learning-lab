// 阅读位置：common/launch.h
// 职责与领读：只声明主机启动函数，不执行算子。先看注释了解参数，再到各版本kernel.cu寻找定义；宏只减少重复声明。
// 本次只展开原有语句并加注释，不新增调参、精度路线或性能机制。
// 资源约定：设备输入/输出只借用，分配与释放由common/api.cu管理；共享数据只在本块存活。
// 职责：声明各版本主机启动接口。指针均借用设备显存，所有 launch 异步提交默认流。
// 头文件在同一个编译单元只展开一次，防止重复声明；不改变设备运行流程。
#pragma once
// 引入CUDA（Compute Unified Device Architecture，统一计算设备架构）运行时声明，提供内建线程信息、设备分配和同步接口。
#include <cuda_runtime.h>
// 声明宏用##拼接函数名，只生成声明、不执行算法。顺序为x输入、y块和、n本轮长度、blocks块数。指针均借用设备数组，输出独立，返回void表示异步提交。
#define REDUCE_DECL(V) void reduce_##V(const float *, float *, int, int)
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
REDUCE_DECL(0);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
REDUCE_DECL(1);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
REDUCE_DECL(2);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
REDUCE_DECL(3);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
REDUCE_DECL(4);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
REDUCE_DECL(5);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
REDUCE_DECL(6);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
REDUCE_DECL(7);
// 声明宏用##拼接函数名，只生成声明、不执行算法。顺序为A[M,K]、B[K,N]、C0[M,N]、Y[M,N]、M/N/K、alpha/beta。指针均借用设备数组，输出独立，返回void表示异步提交。
#define GEMM_DECL(V)                                                                           \
    void gemm_##V(const float *, const float *, const float *, float *, int, int, int, float,  \
                  float)
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
GEMM_DECL(0);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
GEMM_DECL(1);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
GEMM_DECL(2);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
GEMM_DECL(3);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
GEMM_DECL(4);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
GEMM_DECL(5);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
GEMM_DECL(6);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
GEMM_DECL(7);
// 声明宏用##拼接函数名，只生成声明、不执行算法。顺序为X/Y、rows行数、n列数、scale输入乘数；F选函数族，V选版本。指针均借用设备数组，输出独立，返回void表示异步提交。
#define SOFT_DECL(F, V) void F##_##V(const float *, float *, int, int, float)
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
SOFT_DECL(softmax, 0);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
SOFT_DECL(softmax, 1);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
SOFT_DECL(softmax, 2);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
SOFT_DECL(softmax, 3);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
SOFT_DECL(softmax, 4);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
SOFT_DECL(online, 0);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
SOFT_DECL(online, 1);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
SOFT_DECL(online, 2);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
SOFT_DECL(online, 3);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
SOFT_DECL(online, 4);
// 函数领读：backward_launch。
// 参数/结果/并发：所有参数借用已分配设备数组，形状与本目录注释一致；这里只按默认流提交各计算阶段，不接管资源、不主动等待下载。
void backward_launch(const float *, const float *, const float *, const float *, const float *,
                     const float *, float *, float *, float *, int, int, int, int, bool);
// 函数领读：paged_launch。
// 参数/结果/并发：所有参数借用已分配设备数组，形状与本目录注释一致；这里只按默认流提交各计算阶段，不接管资源、不主动等待下载。
void paged_launch(const float *, const float *, const float *, const int *, float *, int, int,
                  int, int);
// 声明宏用##拼接函数名，只生成声明、不执行算法。顺序为X/W/B/Y/工作区、rows/n、p系数、seed掩码种子；各版可能不使用其中某项。指针均借用设备数组，输出独立，返回void表示异步提交。
#define FUSION_DECL(V)                                                                         \
    void fusion_##V(const float *, const float *, const float *, float *, float *, int, int,   \
                    float, unsigned)
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
FUSION_DECL(0);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
FUSION_DECL(1);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
FUSION_DECL(2);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
FUSION_DECL(3);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
FUSION_DECL(4);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
FUSION_DECL(5);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
FUSION_DECL(6);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
FUSION_DECL(7);
// 函数领读：decode_launch。
// 参数/结果/并发：所有参数借用已分配设备数组，形状与本目录注释一致；这里只按默认流提交各计算阶段，不接管资源、不主动等待下载。
void decode_launch(const float *, const float *, const float *, float *, float *, int, int, int,
                   int);

// 声明宏用##拼接函数名，只生成声明、不执行算法。顺序为Q/K/V/O/LSE/工作区、BH合并头数、S查询数、T键数、D通道数、causal因果开关。指针均借用设备数组，输出独立，返回void表示异步提交。
#define ATT_DECL(V)                                                                            \
    void attention_##V(const float *, const float *, const float *, float *, float *, float *, \
                       int, int, int, int, bool)
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
ATT_DECL(0);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
ATT_DECL(1);
// 展开此版本的函数声明；参数按该宏定义顺序借用设备输入/输出及形状，定义在对应版本kernel.cu。
ATT_DECL(2);
