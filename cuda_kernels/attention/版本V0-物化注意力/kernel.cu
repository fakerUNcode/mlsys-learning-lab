// 阅读位置：attention/版本V0-物化注意力/kernel.cu
// 职责与领读：对应原文第6章算法流程的CUDA讲读版；原文主要给伪代码/Triton或机制说明，先读角色与形状再读本实现，不当官方内核复刻。
// 本次只展开原有语句并加注释，不新增调参、精度路线或性能机制。
// 资源约定：设备输入/输出只借用，分配与释放由common/api.cu管理；共享数据只在本块存活。
// 职责：标准注意力，显式分配的[BH*S,T]分数/概率由api.cu持有，四个kernel顺序执行。
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include "common/attention.cuh"
// 函数领读：attention_0。
// 参数/结果/并发：Q[BH,S,D]/K,V[BH,T,D]只读，O与Q同形，LSE每查询一项；work/state借用，D≤128，causal左上对齐。
void attention_0(const float *q, const float *k, const float *v, float *o, float *lse,
                 float *work, int BH, int S, int T, int D, bool causal) {
    // 一张分数/概率表共有BH×S×T项，先用地址宽度计算容量；这不是O输出的BH×S×D项。
    size_t size = size_t(BH) * S * T;
    // work前半保存score，后半从size项后保存probability；只是借用同一工作区另一段，不重复分配。
    float *probability = work + size;
    // 按本注意力版本提交当前阶段；Q/K/V/O/LSE和工作区生命周期由外层API持有。
    lab::scores<<<BH * S, 256>>>(q, k, work, S, T, D, causal);
    // 立即检查刚提交的设备启动错误，随后同流操作保持顺序；这行不是等待设备完成。
    lab::check(cudaGetLastError());
    // 启动当前稳定归一化模板实例；版本数字决定分支，网格和动态共享容量由此wrapper给出。
    lab::safe_softmax<2><<<BH * S, 256>>>(work, probability, BH * S, T, 1.f);
    // 立即检查刚提交的设备启动错误，随后同流操作保持顺序；这行不是等待设备完成。
    lab::check(cudaGetLastError());
    // 按本注意力版本提交当前阶段；Q/K/V/O/LSE和工作区生命周期由外层API持有。
    lab::logsum<<<BH * S, 256>>>(work, lse, T);
    // 立即检查刚提交的设备启动错误，随后同流操作保持顺序；这行不是等待设备完成。
    lab::check(cudaGetLastError());
    // 按本注意力版本提交当前阶段；Q/K/V/O/LSE和工作区生命周期由外层API持有。
    lab::apply_values<<<BH * S, 256>>>(probability, v, o, S, T, D);
    // 立即检查刚提交的设备启动错误，随后同流操作保持顺序；这行不是等待设备完成。
    lab::check(cudaGetLastError());
}
