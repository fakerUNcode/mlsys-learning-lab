// 阅读位置：attention/反向V0-重计算梯度/kernel.cu
// 职责与领读：原文相关机制的本仓库补充例子，不冒称原文给出的逐字实现；按本目录README的原文对照与阶段顺序领读。
// 本次只展开原有语句并加注释，不新增调参、精度路线或性能机制。
// 资源约定：设备输入/输出只借用，分配与释放由common/api.cu管理；共享数据只在本块存活。
// 职责：用前向O和LSE（Log Sum Exp，对数指数和）重建概率，给出dQ/dK/dV教学基线。
// 独占输出，避免atomicAdd的不确定求和顺序；重新计算多、很慢，不是FA优化反向实现。
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include "common/attention.cuh"
// 匿名命名空间把当前文件的内部助手限制在本编译单元，不向别的版本暴露同名kernel。
namespace {
// 函数领读：probability。
// 参数/结果/并发：借用Q/K及同次前向LSE，按bh/s/t重建一个概率；因果禁用位置返回0，无全局概率表分配。
__device__ float probability(const float *q, const float *k, const float *lse, int bh, int s,
                             int t, int S, int T, int D, bool causal) {
    // 同一因果规则下，未来键概率直接为0；重计算反向不能重新放开前向屏蔽位置。
    if (causal && t > s)
        // 被遮罩位置没有概率贡献，直接返回精确0，不再计算该点积。
        return 0.f;
    // 当前查询/键的私有点积清零，随后仅累加本次匹配的有效通道。
    float dot = 0;
    // 逐特征通道重新计算点积或梯度共同项；这是重计算基线，不是保存完整概率表。
    for (int d = 0; d < D; ++d)
        // 按当前bh/s/t配套乘加Q与K，保持与前向缩放分数相同的数学输入。
        dot = fmaf(q[(size_t(bh) * S + s) * D + d], k[(size_t(bh) * T + t) * D + d], dot);
    // 用score-LSE（Log Sum Exp，对数指数和）重建当前概率，不需保存整张概率矩阵。
    return expf(dot * rsqrtf(float(D)) - lse[bh * S + s]);
}
// 函数领读：ds。
// 参数/结果/并发：借用V/go/O，返回dP-delta而非已经乘p的完整dS；当前线程沿D累计，调用者再乘概率。
__device__ float ds(const float *v, const float *go, const float *o, int bh, int s, int t,
                    int S, int T, int D) {
    // dp累计go与当前V的点积，delta累计go与前向O的点积；两者之后组成共同修正。
    float dp = 0, delta = 0;
    // 沿通道轴形成dP与行内共同项，不把它误当沿键轴累计概率。
    for (int d = 0; d < D; ++d) {
        // 取当前输出通道的上游梯度go；它不是标签、前向值或概率。
        float g = go[(size_t(bh) * S + s) * D + d];
        // 求go与当前键值的点积，得到损失对该概率的上游贡献dP。
        dp = fmaf(g, v[(size_t(bh) * T + t) * D + d], dp);
        // 求go与保存的O的点积，利用O已含概率加权来恢复整行共同修正delta。
        delta = fmaf(g, o[(size_t(bh) * S + s) * D + d], delta);
    }
    // 只返回dP-delta，函数虽名ds却尚未乘概率p；真正乘法在两个梯度核函数调用处。
    return dp - delta;
}
// 函数领读：dq_kernel。
// 参数/结果/并发：每线程独占dQ一元素，借用同次前向Q/K/V/O/LSE和go；沿键重算，不做原子加法或块共享同步。
__global__ void dq_kernel(const float *q, const float *k, const float *v, const float *go,
                          const float *o, const float *lse, float *dq, int S, int T, int D,
                          int size, bool causal) {
    // 一个线性线程独占一个梯度输出元素，避免多个线程原子争加同一结果。
    int i = blockIdx.x * 256 + threadIdx.x;
    // 超过本次梯度数组元素数的尾线程直接退出；本函数没有块共享屏障。
    if (i >= size)
        // 无有效输出元素的尾线程直接结束；此独占逐元素路径没有后续块屏障，不会漏装别人的共享数据。
        return;
    // dQ输出按Q布局拆出通道d、查询s、批次/头bh；不能按K的T长度拆。
    int d = i % D, s = (i / D) % S, bh = i / (S * D);
    // 为本线程唯一输出元素初始化私有小计，沿K或键轴逐项累加，不与其他线程争写。
    float sum = 0;
    // 固定当前dQ元素，依次累加T个键对它的梯度贡献；此处访问连续K/V，不涉及分页寻址。
    for (int t = 0; t < T; ++t) {
        // 恢复当前允许位置的概率，与同一前向输入、LSE和因果开关配套。
        float p = probability(q, k, lse, bh, s, t, S, T, D, causal);
        // p乘助手的修正得到真实dS，再乘当前K通道累加；这里不能漏乘或重复乘p。
        sum += p * ds(v, go, o, bh, s, t, S, T, D) * k[(size_t(bh) * T + t) * D + d];
    }
    // dQ还要乘前向1/sqrt(D)的导数系数，只有本线程写这个输出元素。
    dq[i] = sum * rsqrtf(float(D));
}
// 函数领读：dkv_kernel。
// 参数/结果/并发：每线程独占同一键通道dK/dV，沿查询累计；dK含分数缩放，dV直接概率加权，输出分别持有。
__global__ void dkv_kernel(const float *q, const float *k, const float *v, const float *go,
                           const float *o, const float *lse, float *dk, float *dv, int S, int T,
                           int D, int size, bool causal) {
    // 一个线性线程独占一个梯度输出元素，避免多个线程原子争加同一结果。
    int i = blockIdx.x * 256 + threadIdx.x;
    // 超过本次梯度数组元素数的尾线程直接退出；本函数没有块共享屏障。
    if (i >= size)
        // 无有效输出元素的尾线程直接结束；此独占逐元素路径没有后续块屏障，不会漏装别人的共享数据。
        return;
    // dK/dV按键值布局拆出d/t/bh，与dQ采用的S布局不同。
    int d = i % D, t = (i / D) % T, bh = i / (T * D);
    // 为同一个键/通道分别初始化K梯度和V梯度小计，二者数学路径不同。
    float sk = 0, sv = 0;
    // 固定键和通道，累积所有查询对该K/V元素的贡献。
    for (int s = 0; s < S; ++s) {
        // 恢复当前允许位置的概率，与同一前向输入、LSE和因果开关配套。
        float p = probability(q, k, lse, bh, s, t, S, T, D, causal);
        // K梯度由当前dS乘Q通道得到，点积分数对K的导数取对应Q。
        sk += p * ds(v, go, o, bh, s, t, S, T, D) * q[(size_t(bh) * S + s) * D + d];
        // V梯度直接是概率乘上游梯度，不经过分数缩放系数。
        sv += p * go[(size_t(bh) * S + s) * D + d];
    }
    // K与Q梯度同样包含前向分数1/sqrt(D)缩放，写到独占dk[i]。
    dk[i] = sk * rsqrtf(float(D));
    // V没有参加缩放点积，直接写加权上游和，不再乘1/sqrt(D)。
    dv[i] = sv;
}
} // namespace
// 函数领读：backward_launch。
// 参数/结果/并发：所有参数借用已分配设备数组，形状与本目录注释一致；这里只按默认流提交各计算阶段，不接管资源、不主动等待下载。
void backward_launch(const float *q, const float *k, const float *v, const float *go,
                     const float *o, const float *lse, float *dq, float *dk, float *dv, int BH,
                     int S, int T, int D, bool causal) {
    // 按所声明网格异步启动dq_kernel，设备指针只借用；这不是普通主机函数同步返回结果。
    dq_kernel<<<lab::ceil_div(BH * S * D, 256), 256>>>(q, k, v, go, o, lse, dq, S, T, D,
                                                       BH * S * D, causal);
    // 立即检查刚提交的设备启动错误，随后同流操作保持顺序；这行不是等待设备完成。
    lab::check(cudaGetLastError());
    // 按所声明网格异步启动dkv_kernel，设备指针只借用；这不是普通主机函数同步返回结果。
    dkv_kernel<<<lab::ceil_div(BH * T * D, 256), 256>>>(q, k, v, go, o, lse, dk, dv, S, T, D,
                                                        BH * T * D, causal);
    // 立即检查刚提交的设备启动错误，随后同流操作保持顺序；这行不是等待设备完成。
    lab::check(cudaGetLastError());
}
