// 阅读位置：attention/版本V1-键值外循环/kernel.cu
// 职责与领读：对应原文第6章算法流程的CUDA讲读版；原文主要给伪代码/Triton或机制说明，先读角色与形状再读本实现，不当官方内核复刻。
// 本次只展开原有语句并加注释，不新增调参、精度路线或性能机制。
// 资源约定：设备输入/输出只借用，分配与释放由common/api.cu管理；共享数据只在本块存活。
// 职责：FlashAttention（分块融合注意力）V1式K/V外循环；state为[BH*S,2]的m/l。
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include "common/attention.cuh"
// 函数领读：attention_1。
// 参数/结果/并发：Q[BH,S,D]/K,V[BH,T,D]只读，O与Q同形，LSE每查询一项；work/state借用，D≤128，causal左上对齐。
void attention_1(const float *q, const float *k, const float *v, float *o, float *lse,
                 float *state, int BH, int S, int T, int D, bool causal) {
    // 按本注意力版本提交当前阶段；Q/K/V/O/LSE和工作区生命周期由外层API持有。
    lab::flash<false><<<BH, 128>>>(q, k, v, o, lse, state, S, T, D, causal);
}
