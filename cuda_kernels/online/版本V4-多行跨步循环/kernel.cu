// 阅读位置：online/版本V4-多行跨步循环/kernel.cu
// 职责与领读：原文版本主线：5.2；本文件版本V4-多行跨步循环。先看线程装载，再看本版计算/交接，最后看启动参数。
// 本次只展开原有语句并加注释，不新增调参、精度路线或性能机制。
// 资源约定：设备输入/输出只借用，分配与释放由common/api.cu管理；共享数据只在本块存活。
// 职责：online V4，多行跨步循环；输入/输出是借用设备行主序矩阵，形状[rows,n]。
// 每行独立；scale先乘输入；有限float输入；输出不与输入别名；所有规约线程均参加屏障。
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include "common/softmax.cuh"
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include "common/launch.h"
// 函数领读：online_4。
// 参数/结果/并发：x/y均为rows×n，scale先乘输入；V3有8192列缓存上限，V4按原文限制网格后跨行；本函数只借用地址。
void online_4(const float *x, float *y, int rows, int n, float scale) {
    // 准备流式多处理器（Streaming Multiprocessor）数量输出，查询设备而非写死本机数量。
    int sms = 0;
    // 读取实际设备处理单元数量，供原文多行跨步的网格上限使用，不是新增自动调参。
    lab::check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    // 启动当前在线归一化模板实例；版本数字决定分支，网格和动态共享容量由此wrapper给出。
    lab::online_softmax<4><<<std::min(rows, sms * 4), 256, 0>>>(x, y, rows, n, scale);
}
