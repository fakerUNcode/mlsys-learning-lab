# 重计算梯度

## 遇到什么麻烦

训练需要梯度：知道损失（Loss，一个衡量输出好坏的数）对 Q/K/V 每个元素的变化率，才能更新参数。可 V1/V2 的前向刚刚把概率表省掉了——softmax 的每一步梯度公式里都要用到概率 p，现在这个最直接的中间量没有了。

摆在面前的选择只有两条：要么前向重新把概率表存回来，显存问题原样复活；要么找到一条不存表也能拿到概率的路。本页走第二条。

## 怎么解决

先看默认演示例子能推出什么。D=1，Q=0、K=[1,2]、V=[10,20]，前向输出 O=15，上游梯度 go=1。概率各 0.5、LSE 为 ln(2)——这些不需要存：概率可以用"缩放点积分数减 LSE 再取指数"一行式子现算出来。

**核心思路：概率不存、用的时候现算——任何 (s,t) 位置的概率都能由 Q 行 K 行点积、减去该查询的 LSE、取指数恢复；再配一个共同修正项 delta（go 与已保存 O 的点积），把分数梯度写成 p×(dP−delta)，最后分别沿键轴或查询轴求和得 dQ/dK/dV。** 这个做法叫重计算（Recompute，丢弃中间量、需要时重新算）。

## 打个比方

像一家商店月底核算时不留每笔小票（概率表），只保留两张汇总凭证：每类商品的汇总金额（前向的 O）和一本汇率底账（LSE，Log Sum Exp，对数指数和）。要查某笔小票时，不翻存根，按原规则重算一遍：这单的原始金额（点积）对着汇率底账折现（减 LSE 取指数），这笔的占比（概率）就回来了；汇总金额 O 则用来一次算出所有小票共有的修正项（delta）。

映射到代码：`probability()` 就是"折现恢复占比"这个动作；`ds()` 里 go×O 的点积算的是 delta。比方的边界：省下存小票的柜子（显存），换来的是大量重复核算——每个输出元素都要把同一批点积重算一遍，所以这是 correctness 基线（正确性基线），不是速度方案。

这一页从小输入一直追到实际输出，不要求先记住整个项目。入口是本目录[kernel.cu](kernel.cu)；若还分不清线程、线程块、共享内存和设备指针，可先看[执行与内存](../../common/执行与内存.md)，再回到本页的第一张状态表。

## 先对原文

本版主线对应[AIInfraGuide 6.2](https://github.com/caomaolufei/AIInfraGuide/blob/c09d316f677a3f0111d5a218da6f120bf527c40e/docs/guides/%E6%A8%A1%E5%9D%97%E4%BA%8C-CUDA%E7%BC%96%E7%A8%8B%E4%B8%8E%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96/6.2-FlashAttention%20V2%E8%AF%A6%E8%A7%A3.md)中的**第6章相关机制概述（本仓库补充例子）**。原文并未在这里给出本目录完整独立CUDA程序。重计算反向、分段解码、分页寻址分别作为补充，不冒称原文同名版本；先把前向主线读懂，再按需读本页。

原文的优化梯级是学习主题，不是必须取得的速度排名。先读“输入是什么、这一版只改哪件事”，再跟下面的当前文件；不为追求数字继续添加精度、调参或调度技巧。

## 先补基础

- Attention（注意力）：每条查询和各个键算匹配分数，分数转为权重（概率），权重加权对应的值。本页里你会不停地在"概率"上进进出出——它正是那个被省掉又要被恢复的量。
- Query（查询）Q 提出匹配要求，Key（键）K 参与打分，Value（值）V 提供被组合的内容；三者都是数字数组。
- Q 形状 [BH,S,D]，K/V 形状 [BH,T,D]。BH 是批次（batch）与头（head）合并的下标；S 是查询数、T 是键数、D 是特征宽度，各头等长、D 不超过 128。
- 反向传播（Backpropagation，链式求导）从上游梯度 go 开始，求损失对 Q/K/V 的变化率。go 与前向输出 O 同形，是"输出每个分量被拨动一点、损失变多少"，不是标签也不是概率。
- 前向保存了 O 与 LSE（Log Sum Exp，对数指数和），没有保存完整概率。概率可以由缩放点积分数减 LSE 后取指数重建——这一行就是本页的发动机。
- 本目录是重计算的正确性基线：每个输出元素独占一个写入者，代价是反复计算相同点积；不是官方 FlashAttention 优化反向。

## 从默认输入反推

先只盯 BH=1 的这一行：Q=0、K=[1,2]、V=[10,20]、O=15、go=1。分数都是 0，概率各 0.5，LSE 为 ln(2)。六个梯度量逐个手推：

| 名称 | 本例数值 | 来自哪里 |
| --- | --- | --- |
| dP | [10,20] | go分别与各V相乘 |
| delta | 15 | go与已保存O相乘 |
| dS | [-2.5,2.5] | 每项概率乘(dP-delta) |
| dQ | 2.5 | dS分别乘K后求和，D=1缩放为1 |
| dV | [0.5,0.5] | 每项概率乘go |
| dK | [0,0] | 每项dS乘Q，Q恰好为0 |

表里的数字怎么来的？dP 的两项是 1×10 与 1×20——"这条值对输出贡献被拨动的程度"。delta=15 是整行的共同修正。dS 第一项：0.5×(10−15)=−2.5；第二项：0.5×(20−15)=2.5。dQ 把 dS 乘各自的 K 再相加：−2.5×1+2.5×2=2.5。dK 要乘 Q，而 Q=0，所以全 0。dV 就是概率乘 go：各 0.5。

## 分数梯度怎样来

dS 那一步"概率乘 (dP−delta)"是整个反向的心脏，它的来历一步步推。令 s 为本行分数，a 为逐项指数，d 为指数总和，p 为概率。对第 i 个分数求偏导，j 表示当前概率列；Kronecker Delta（克罗内克符号）delta_ij 在 i/j 相等时为 1，否则为 0。

$$a_j\overset{\text{指数定义}}{=}e^{s_j}$$
$$d\overset{\text{分母定义}}{=}\sum_j a_j$$
$$p_j\overset{\text{概率定义}}{=}a_j/d$$
$$\partial_i a_j\overset{\text{逐项指数求导}}{=}\delta_{ij}a_j$$
$$\partial_i d\overset{\text{总和逐项求导}}{=}a_i$$

商法则的两个分子贡献分别写为h1/h2，先分开代入再约分，避免直接跳到结果：

$$h_1\overset{\text{商法则第一项}}{=}\frac{\delta_{ij}a_jd}{d^2}$$
$$h_2\overset{\text{商法则第二项}}{=}\frac{a_ja_i}{d^2}$$
$$\partial_i p_j\overset{\text{商法则合并}}{=}h_1-h_2$$
$$h_1\overset{\text{约分并代入概率}}{=}\delta_{ij}p_j$$
$$h_2\overset{\text{各除一个分母}}{=}p_jp_i$$

令g_j为损失对概率p_j的上游梯度，delta为概率加权的上游和，则：

$$\delta\overset{\text{行内共同项}}{=}\sum_j g_jp_j$$
$$r_i\overset{\text{先减共同项}}{=}g_i-\delta$$
$$dS_i\overset{\text{链式求导合并}}{=}p_i r_i$$

白话复述最后两步：把所有 g_j 乘上各自的偏导再相加，克罗内克项只留下 g_i×p_i，第二项提出公因子 p_i 后剩下整行的加权和 delta——所以 dS_i = p_i×(g_i−delta)。delta 有个便宜的来源：O 本来就是各 p_j×V_j 之和，所以 go 与 O 的点积直接得到它，不必再单独保存整行 dP。这就是"前向只存 O 和 LSE 就够"的原因。

## 梯度写到哪

三个输出的求和方向不同，一个线程包干一个输出元素：

| 输出 | 一个线程负责什么 | 内层沿什么求和 |
| --- | --- | --- |
| dQ[BH,S,D] | 固定bh/s/d | 所有键t |
| dK[BH,T,D] | 固定bh/t/d | 所有查询s |
| dV[BH,T,D] | 同一bh/t/d | 所有查询s |

为什么 dQ 和 dK 还要乘 1/sqrt(D)？因为前向打分时点积乘了这个缩放，链式求导要原样带回来；dV 在缩放之后才登场，不需要这个因子。每输出一名写入者，好处是免去原子累加的不确定顺序；代价是同一批概率和点积被反复重算很多次。

## 按行领读

本页为补充：先看主机启动顺序，再逐个助手。重计算、分段与分页各解决一个问题，不把它们叠成初学者必须一次掌握的全部系统。

看某一行时先认变量属于“输入、私有小计、共享交接、最终输出”哪一类，再看它更新了什么。源码中每条主要语句前已有对应解释。下表按阅读定位连接调用者与助手：遇到调用先进入该助手，读完回到调用处；循环中的阶段顺序仍看上面的状态表。

| 当前位置 | 当前语句 | 贴着这一行读 |
| --- | --- | --- |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第107行 | `dq_kernel<<<lab::ceil_div(BH * S * D, 256), 256>>>(q, k, v, go, o, lse, dq, S, T, D,` | 按所声明网格异步启动dq_kernel，设备指针只借用；这不是普通主机函数同步返回结果。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第110行 | `lab::check(cudaGetLastError());` | 立即检查刚提交的设备启动错误，随后同流操作保持顺序；这行不是等待设备完成。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第112行 | `dkv_kernel<<<lab::ceil_div(BH * T * D, 256), 256>>>(q, k, v, go, o, lse, dk, dv, S, T, D,` | 按所声明网格异步启动dkv_kernel，设备指针只借用；这不是普通主机函数同步返回结果。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第115行 | `lab::check(cudaGetLastError());` | 立即检查刚提交的设备启动错误，随后同流操作保持顺序；这行不是等待设备完成。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第16行 | `if (causal && t > s)` | 同一因果规则下，未来键概率直接为0；重计算反向不能重新放开前向屏蔽位置。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第18行 | `return 0.f;` | 被遮罩位置没有概率贡献，直接返回精确0，不再计算该点积。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第20行 | `float dot = 0;` | 当前查询/键的私有点积清零，随后仅累加本次匹配的有效通道。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第22行 | `for (int d = 0; d < D; ++d)` | 逐特征通道重新计算点积或梯度共同项；这是重计算基线，不是保存完整概率表。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第24行 | `dot = fmaf(q[(size_t(bh) * S + s) * D + d], k[(size_t(bh) * T + t) * D + d], dot);` | 按当前bh/s/t配套乘加Q与K，保持与前向缩放分数相同的数学输入。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第26行 | `return expf(dot * rsqrtf(float(D)) - lse[bh * S + s]);` | 用score-LSE（Log Sum Exp，对数指数和）重建当前概率，不需保存整张概率矩阵。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第33行 | `float dp = 0, delta = 0;` | dp累计go与当前V的点积，delta累计go与前向O的点积；两者之后组成共同修正。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第35行 | `for (int d = 0; d < D; ++d) {` | 沿通道轴形成dP与行内共同项，不把它误当沿键轴累计概率。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第37行 | `float g = go[(size_t(bh) * S + s) * D + d];` | 取当前输出通道的上游梯度go；它不是标签、前向值或概率。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第39行 | `dp = fmaf(g, v[(size_t(bh) * T + t) * D + d], dp);` | 求go与当前键值的点积，得到损失对该概率的上游贡献dP。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第41行 | `delta = fmaf(g, o[(size_t(bh) * S + s) * D + d], delta);` | 求go与保存的O的点积，利用O已含概率加权来恢复整行共同修正delta。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第44行 | `return dp - delta;` | 只返回dP-delta，函数虽名ds却尚未乘概率p；真正乘法在两个梯度核函数调用处。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第52行 | `int i = blockIdx.x * 256 + threadIdx.x;` | 一个线性线程独占一个梯度输出元素，避免多个线程原子争加同一结果。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第54行 | `if (i >= size)` | 超过本次梯度数组元素数的尾线程直接退出；本函数没有块共享屏障。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第56行 | `return;` | 无有效输出元素的尾线程直接结束；此独占逐元素路径没有后续块屏障，不会漏装别人的共享数据。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第58行 | `int d = i % D, s = (i / D) % S, bh = i / (S * D);` | dQ输出按Q布局拆出通道d、查询s、批次/头bh；不能按K的T长度拆。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第60行 | `float sum = 0;` | 为本线程唯一输出元素初始化私有小计，沿K或键轴逐项累加，不与其他线程争写。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第62行 | `for (int t = 0; t < T; ++t) {` | 固定当前dQ元素，依次累加T个键对它的梯度贡献；此处访问连续K/V，不涉及分页寻址。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第64行 | `float p = probability(q, k, lse, bh, s, t, S, T, D, causal);` | 恢复当前允许位置的概率，与同一前向输入、LSE和因果开关配套。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第66行 | `sum += p * ds(v, go, o, bh, s, t, S, T, D) * k[(size_t(bh) * T + t) * D + d];` | p乘助手的修正得到真实dS，再乘当前K通道累加；这里不能漏乘或重复乘p。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第77行 | `int i = blockIdx.x * 256 + threadIdx.x;` | 一个线性线程独占一个梯度输出元素，避免多个线程原子争加同一结果。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第79行 | `if (i >= size)` | 超过本次梯度数组元素数的尾线程直接退出；本函数没有块共享屏障。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第81行 | `return;` | 无有效输出元素的尾线程直接结束；此独占逐元素路径没有后续块屏障，不会漏装别人的共享数据。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第83行 | `int d = i % D, t = (i / D) % T, bh = i / (T * D);` | dK/dV按键值布局拆出d/t/bh，与dQ采用的S布局不同。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第85行 | `float sk = 0, sv = 0;` | 为同一个键/通道分别初始化K梯度和V梯度小计，二者数学路径不同。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第87行 | `for (int s = 0; s < S; ++s) {` | 固定键和通道，累积所有查询对该K/V元素的贡献。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第89行 | `float p = probability(q, k, lse, bh, s, t, S, T, D, causal);` | 恢复当前允许位置的概率，与同一前向输入、LSE和因果开关配套。 |
| [kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu) 第91行 | `sk += p * ds(v, go, o, bh, s, t, S, T, D) * q[(size_t(bh) * S + s) * D + d];` | K梯度由当前dS乘Q通道得到，点积分数对K的导数取对应Q。 |

第一次不用同时展开所有辅助分支：先按本版选中的参数走完上表，再回到“改错会怎样”看必要条件。行号来自本次源码；它只是定位工具，不能替代上面的数值过程。

## 对着源码读

当前源码[kernel.cu](../../attention/反向V0-重计算梯度/kernel.cu)中的对应片段如下；这里只摘录，不改变执行顺序。

```cpp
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
```

口语版逐个讲：

- `probability()` 是"折现恢复占比"：先处理因果遮罩禁止的位置直接返回 0；否则把 Q 行与 K 行逐通道乘加成点积，乘缩放、减去这条查询的 LSE、取指数——一行恢复一个概率，不碰任何表。
- `ds()` 这个名字有陷阱：它**只返回 dP−delta，还没乘概率**。真正的 p 乘法发生在 dq_kernel/dkv_kernel 的调用处（`p*ds(...)`）——不要被函数名误导成"它算的就是 dS"。
- `dq_kernel` 每个线程包干一个输出元素：从线性编号 i 拆出 d=i%D、s=(i/D)%S、bh=i/(S*D)，沿键轴 t 把"概率×(dP−delta)×K"累加，最后乘 1/sqrt(D) 补回前向缩放。
- `dkv_kernel` 方向拧过来：拆出 t=(i/D)%T，沿查询轴 s 累加；dK 乘缩放因子，dV 不乘。Q 梯度与 K/V 梯度的行距不同（一个按 S、一个按 T），拆法也相应不同。
- 两个启动各覆盖完整输出：dq_kernel 管 dQ 全部，dkv_kernel 管 dK 和 dV 全部。前向输出 O/LSE 必须由同一输入与遮罩产生——把别的请求的 LSE 拼进来，折现汇率就是错的，概率全错。

## 改错会怎样

- 如果漏掉共同项 delta，就把概率归一化带来的列间耦合丢了——每列的变化都会牵动同行其他列的分母，这个牵动就藏在 delta 里。
- 如果把 ds 的返回值误当成"已含 p"，再乘一次或者漏乘一次，梯度数值直接错。
- 如果只验证了前向就觉得反向也对，证据不够：反向有自己的语义。既有记录分别把三个前向版本接入本反向，并另有72项双精度自动求导对照。它没有独立反向性能基准，也不声称达到论文反向吞吐。

## 完整调用

本页的代码不是自行执行的`main`函数。命令入口先创建连续的32位浮点数组，再经[lab.py](../../tests/lab.py)把主机地址传入[api.cu](../../common/api.cu)。其中的实际分发路径是：

`lab_backward` → `backward_launch` → `dq_kernel`与`dkv_kernel`。

| 时刻 | 真正发生的事 | 谁持有数据 |
| --- | --- | --- |
| 调用前 | Python准备输入、分配输出；页表若存在则用32位整数 | 主机数组归Python持有 |
| 准备阶段 | `Buffer`分配独立设备数组，把输入上传；工作区按形状创建 | `api.cu`中的局部对象独占设备内存 |
| 运算阶段 | 选中本版本，按默认设备流顺序提交；设备指针只在函数中借用 | 输入只读，结果写到独立输出 |
| 取结果 | 事件同步后下载；多个启动间的依赖由默认流顺序保持 | 主机输出数组被原地填好 |
| 离开调用 | 局部对象析构，归还设备内存；异常也会清理已构造对象 | 不保留持久设备状态 |

`Buffer`采用Resource Acquisition Is Initialization（资源获取即初始化）：把资源释放绑定到对象生命周期。这里没有把“启动函数返回”当作“设备已经算完”；数值对照发生在同步和下载之后。当前库只约定默认流串行调用，不提供并发调用保障。

## 跑起来看

先按[构建说明](../../README.md#构建运行)生成共享库。以下命令从仓库根目录运行，不安装依赖，不修改既有Python环境：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family backward --version 0
.venv/bin/python cuda_kernels/tests/verify.py --group backward
```

第一条打印本组几项固定输入和实际输出，用来确认入口；第二条遍历本组版本和多种形状，用64位浮点参考检查完整输出。本组没有独立反向性能基准，不能用验证中的单次事件给反向算法排名。

默认只打印，不写文件；若附加`--output /tmp/一个新文件名.json`，验证和基准会新建记录，文件已存在则拒绝覆盖。旧实验数据保留原处，手算表里的数字属于示意。

## 怎么读证据

既有[完整输出记录](../../reports/2026-11-01-delivery-correctness.json)包含本版本54项数值对照，覆盖输入中的最大绝对误差为`6.4758613e-07`。这个最大值受输入量级和长度影响，不能拿来跨算子比较质量；逐案例容差与输入见[验证程序](../../tests/verify.py)。此处保留原交付数值，当前逐行注释版的结构证明与重新验证见[本轮报告](../../reports/2026-11-02-beginner-style.md)；本次不新增性能优化结论。

动态内存访问检查、共享数据竞争检查与屏障检查在原实验中均被WSL的Windows Display Driver Model（Windows显示驱动模型）调试接口初始化失败阻止，不能从数值通过推断这些检查也通过。具体日志、设备与完整实现边界见[实验报告](../../reports/README.md)和[范围对照](../../SCOPE.md)。

## 接着读什么

本版留下的麻烦在另一个场景：解码时每次只有一条新查询，V2 的查询并行铺不开网格。下一篇：[解码V0-分段合并](../解码V0-分段合并/README.md)——改拆历史键。回到[本组路线](../README.md)可对比整个演进；上游章节与固定来源提交见[SOURCE.json](../../SOURCE.json)。
