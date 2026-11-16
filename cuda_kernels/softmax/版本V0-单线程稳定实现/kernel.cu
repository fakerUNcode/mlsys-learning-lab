// 阅读位置：softmax/版本V0-单线程稳定实现/kernel.cu
// 职责与领读：原文版本主线：5.1；本文件版本V0-单线程稳定实现。先看线程装载，再看本版计算/交接，最后看启动参数。
// 本次只展开原有语句并加注释，不新增调参、精度路线或性能机制。
// 资源约定：设备输入/输出只借用，分配与释放由common/api.cu管理；共享数据只在本块存活。
// 职责：softmax V0，单线程稳定实现；输入/输出是借用设备行主序矩阵，形状[rows,n]。
// 每行独立；scale先乘输入；有限float输入；输出不与输入别名；所有规约线程均参加屏障。
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include "common/softmax.cuh"
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include "common/launch.h"
// 函数领读：softmax_0。
// 参数/结果/并发：x/y均为rows×n设备行矩阵，scale先乘输入；固定256线程，V0按线程行，其余按块行；动态共享容量看启动第三参数。
void softmax_0(const float *x, float *y, int rows, int n, float scale) {
    // 启动当前稳定归一化模板实例；版本数字决定分支，网格和动态共享容量由此wrapper给出。
    lab::safe_softmax<0><<<lab::ceil_div(rows, 256), 256, 0>>>(x, y, rows, n, scale);
}
