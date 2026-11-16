// 阅读位置：fusion/版本V4-层归一化丢弃分离/kernel.cu
// 职责与领读：原文相关机制的本仓库补充例子，不冒称原文给出的逐字实现；按本目录README的原文对照与阶段顺序领读。
// 本次只展开原有语句并加注释，不新增调参、精度路线或性能机制。
// 资源约定：设备输入/输出只借用，分配与释放由common/api.cu管理；共享数据只在本块存活。
// 职责：融合实验V4：层归一化丢弃分离。全部指针借用设备数组；work由API持有。
// 每次调用使用相同seed（随机种子）产生相同索引掩码，让分离/融合可逐项比较。
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include "common/fusion.cuh"
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include "common/launch.h"
// 函数领读：fusion_4。
// 参数/结果/并发：x/y为rows×n，w/b为列参数，work为借用中间区；p按实验对解释，seed给固定掩码；默认流保持成对步骤顺序。
void fusion_4(const float *x, const float *w, const float *b, float *y, float *work, int rows,
              int n, float p, unsigned seed) {
    // 先把行列数转成逐元素总任务数，再向上取整块数；尾块线程仍需范围判断。
    int size = rows * n, blocks = lab::ceil_div(size, 256);
    // 提交本对分离/融合步骤，接收借用设备数组；默认流保证前后顺序，立即检查启动错误。
    lab::norm<false><<<rows, 256>>>(x, w, b, work, n, p, seed);
    // 立即检查刚提交的设备启动错误，随后同流操作保持顺序；这行不是等待设备完成。
    lab::check(cudaGetLastError());
    // 提交本对分离/融合步骤，接收借用设备数组；默认流保证前后顺序，立即检查启动错误。
    lab::dropout<<<blocks, 256>>>(work, y, size, p, seed);
    // 立即检查刚提交的设备启动错误，随后同流操作保持顺序；这行不是等待设备完成。
    lab::check(cudaGetLastError());
}
