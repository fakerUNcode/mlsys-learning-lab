# V0物化注意力

## 遇到什么麻烦

想看清楚注意力每一步算了什么，最直观的做法是：把每条查询和每条键的分数全部写出来，摆成一张完整的表，再一步一步加工它。这个做法清楚，但代价具体有多大？

算一笔账。S=T=4096、BH=1 时，score 表有 4096×4096 个 float，约 64MiB；归一化之后还要一张同样大的 probability 表，又是约 64MiB——两张共约 128MiB，这还没算 Q/K/V/O 本身。更糟的是增长方式：查询数 S 和键数 T 各翻一倍，这两张表就变 4 倍。序列一长，显存先被中间表吃光。

所以第一版反而要老老实实把表写出来：**先把每个中间数组摆在明处、算清它们多大，后面每一版才知道自己在省什么。** 这就是 V0 的角色——清楚但有代价的基线。

## 怎么解决

先跑一个 D=1 的最小例子。查询 Q=[0]，键 K=[1,2]，值 V=[10,20]。查询与两条键点积都得 0；归一化后权重各 0.5；输出 0.5×10+0.5×20=15。

**V0 的解法是把整个计算拆成四个接力的启动：点积打分写满 score 表、归一化得到 probability 表、顺带记录每行的 LSE、最后用概率加权 V 得到 O——每张中间表都能指认，每一步只做一件事。**

## 打个比方

像评委团给"每位顾客对每件商品"的匹配度打分。第一步，全体评委把分数卡片铺满整个大厅，一行一位顾客、一列一件商品——这是 score 表，由打分核 `scores` 写出。第二步，按每位顾客把这一行的卡片折算成百分比，抄成第二张表——probability 表，由归一化核 `safe_softmax<2>` 写出。第三步，另派一名记分员给每位顾客抄一张小条：这行的"最大分+指数总和"，即 LSE，由 `logsum` 完成。第四步，按百分比把商品装进购物篮——`apply_values` 用概率加权 V 得到 O。

比方的边界：大厅的面积（显存）随顾客数乘商品数增长——顾客和商品各翻倍，大厅要四倍；这正是下一版要取消这张大厅摆卡片的记法的原因。

这一页从小输入一直追到实际输出，不要求先记住整个项目。入口是本目录[kernel.cu](kernel.cu)；若还分不清线程、线程块、共享内存和设备指针，可先看[执行与内存](../../common/执行与内存.md)，再回到本页的第一张状态表。

## 先对原文

本版主线对应[AIInfraGuide 6.1](https://github.com/caomaolufei/AIInfraGuide/blob/c09d316f677a3f0111d5a218da6f120bf527c40e/docs/guides/%E6%A8%A1%E5%9D%97%E4%BA%8C-CUDA%E7%BC%96%E7%A8%8B%E4%B8%8E%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96/6.1-FlashAttention%20V1%E8%AF%A6%E8%A7%A3.md)中的**标准注意力流程**。原文以算法流程、伪代码或简化Triton为主，本目录是CUDA讲读实现，不是逐字照搬或官方高性能内核。本次保留已有计算，只让Q/K/V角色、状态、循环与保护更容易逐行读。

原文的优化梯级是学习主题，不是必须取得的速度排名。先读“输入是什么、这一版只改哪件事”，再跟下面的当前文件；不为追求数字继续添加精度、调参或调度技巧。

## 先补基础

- Attention（注意力，Attention Mechanism）：白话就是"按匹配程度加权混合"。每条查询先和各个键算匹配分数，分数转为权重，权重加权对应的值。本版里你会在 score 表和 probability 表两处分别遇到"分数"和"权重"。
- Query（查询）Q 负责提出匹配要求，Key（键）K 负责参与打分，Value（值）V 提供最后被组合的内容。三者都是数字数组，不是自然语言的问题和答案。本版的四个启动里，第一步只用 Q/K，最后一步才用 V。
- Q 形状 [BH,S,D]，K/V 形状 [BH,T,D]。BH 是把批次（batch）与头（head）两个维度合并成一个下标；S 是查询数、T 是键数、D 是特征宽度。本实验各头等长，D 不超过 128。
- Causal Mask（因果遮罩）：本前向接口采用左上对齐规则，即位置 t 的键只在 t 不大于 s 时可读。s/t 都是序列里的位置编号，不是词表编号。为什么解码不能拿它凑合？解码要读全部历史，而 s=0 的前向遮罩只放行 t=0 一条键——解码必须走独立接口。
- 输出 O 形状 [BH,S,D]，每条查询一行组合结果。LSE 是 Log Sum Exp（对数指数和），每条查询一个标量；它记下这行的"最大值+相对指数和"，以后反向那一页靠它不存表也能重建概率。

## 从一条查询开始

先只盯 BH=1 的那条查询：Q=[0]、K=[1,2]、V=[10,20]，D=1，不开因果遮罩。两个点积都是 0（0×1=0、0×2=0），除以 sqrt(1) 不变；指数都是 e^0=1，权重各 0.5；输出 15。若开启因果遮罩且查询位置 s=0，只允许 t=0 一条键，输出应为 10。

| 步骤 | 数据形状 | 本例内容 |
| --- | --- | --- |
| 点积并除sqrt(D) | [1,1,2] | [0,0] |
| 沿键轴归一化 | [1,1,2] | [0.5,0.5] |
| 每权重乘对应V | 两项贡献 | [5,10] |
| 对键轴求和 | [1,1,1] | 15 |

表里的数字怎么来的？第二行 [0.5,0.5] 是第一行 [0,0] 沿键轴做 softmax 的结果：两个指数都是 1，分母 2，各得一半。第三行 [5,10] 是每个权重乘自己那条 V：0.5×10 与 0.5×20。第四行把两项贡献加起来得 15。

注意一个容易混的点：V 没有参加前面的打分，K 也不是最终被相加的内容。保持同位置的 K/V 配套，才不会按一条键的权重拿到另一条值。

## 四次启动逐个看

四个启动是一次接力，每个读上一步的产出：

| 顺序 | 函数 | 读取/产出 | 哪个轴在求和 |
| --- | --- | --- | --- |
| 1 | scores | Q/K → score[BH*S,T] | D特征轴 |
| 2 | safe_softmax<2> | score → probability，同形 | T键轴做最大值/分母 |
| 3 | logsum | score → LSE[BH,S] | T键轴 |
| 4 | apply_values | probability/V → O | T键轴 |

为什么是四次而不是三次？第三步 logsum 是本实现为反向验证保存状态而增加的独立扫描——反向那一页要用 LSE 重建概率，这里先把它记下来。它与第二步都读 score，先后依赖由默认流顺序维护。所以不能画成只有三次启动。

## 两张表有多大

score 和 probability 都放在 work 里，各占 BH*S*T 个 float；probability 从 work+BH*S*T 开始，紧跟在 score 之后。S=T=4096、BH=1 时，每张表约 64MiB，两张约 128MiB，尚未计入 Q/K/V/O；S 翻倍且 T 也翻倍，这两张表容量变 4 倍。

再看每张表里面怎么排。行号 row 把 bh 和 s 合在一起：bh=row/S，s=row%S。每个线程块负责一条查询，块内 256 线程沿不同键或输出通道分工。注意 scores 里的每个键点积仍由单线程顺序遍历 D——这是教学实现的朴素写法，不是矩阵硬件乘法。

## 按行领读

先沿当前文件4次启动顺序读，归一化在softmax.cuh中选择V2；别漏掉为反向额外记录LSE的独立扫描。

看某一行时先认变量属于“输入、私有小计、共享交接、最终输出”哪一类，再看它更新了什么。源码中每条主要语句前已有对应解释。下表按阅读定位连接调用者与助手：遇到调用先进入该助手，读完回到调用处；循环中的阶段顺序仍看上面的状态表。

| 当前位置 | 当前语句 | 贴着这一行读 |
| --- | --- | --- |
| [kernel.cu](../../attention/版本V0-物化注意力/kernel.cu) 第13行 | `size_t size = size_t(BH) * S * T;` | 一张分数/概率表共有BH×S×T项，先用地址宽度计算容量；这不是O输出的BH×S×D项。 |
| [kernel.cu](../../attention/版本V0-物化注意力/kernel.cu) 第15行 | `float *probability = work + size;` | work前半保存score，后半从size项后保存probability；只是借用同一工作区另一段，不重复分配。 |
| [kernel.cu](../../attention/版本V0-物化注意力/kernel.cu) 第17行 | `lab::scores<<<BH * S, 256>>>(q, k, work, S, T, D, causal);` | 按本注意力版本提交当前阶段；Q/K/V/O/LSE和工作区生命周期由外层API持有。 |
| [kernel.cu](../../attention/版本V0-物化注意力/kernel.cu) 第19行 | `lab::check(cudaGetLastError());` | 立即检查刚提交的设备启动错误，随后同流操作保持顺序；这行不是等待设备完成。 |
| [attention.cuh](../../common/attention.cuh) 第28行 | `int row = blockIdx.x, i = threadIdx.x;` | 标准前向一块负责一条查询row；线程i随后沿不同键位置跨步，不能把i当查询号。 |
| [attention.cuh](../../common/attention.cuh) 第30行 | `int bh = row / S, s = row % S;` | 将合并行号拆成批次/头bh与查询位置s，Q的S行距与K/V的T行距不同。 |
| [attention.cuh](../../common/attention.cuh) 第32行 | `for (int t = i; t < T; t += 256) {` | 各线程领取不同键t，一个线程顺序遍历D算一项打分；没有使用矩阵硬件指令。 |
| [attention.cuh](../../common/attention.cuh) 第34行 | `float dot = 0;` | 当前查询与当前键的通道点积从0起，不能把上一键的分数带过来。 |
| [attention.cuh](../../common/attention.cuh) 第36行 | `for (int d = 0; d < D; ++d)` | 沿特征轴逐项乘加Q/K，同一t的D个乘积合成一个标量分数。 |
| [attention.cuh](../../common/attention.cuh) 第65行 | `__shared__ State scratch[32];` | 对数指数和记录也需要跨组状态合并，这份共享区只存统计，不是整张概率表。 |
| [attention.cuh](../../common/attention.cuh) 第67行 | `State s{-INFINITY, 0};` | 当前线程从空在线统计开始，掩码排除的位置不会被伪造成零分数。 |
| [attention.cuh](../../common/attention.cuh) 第69行 | `for (int t = threadIdx.x; t < T; t += 256) {` | 把本查询分数行的键列分摊给256线程，为反向保存行级统计。 |
| [attention.cuh](../../common/attention.cuh) 第71行 | `float z = x[size_t(blockIdx.x) * T + t];` | 读取已物化的缩放分数；x在这里是分数表，不是原始Q。 |
| [attention.cuh](../../common/attention.cuh) 第73行 | `if (z != -INFINITY)` | 不把因果屏蔽位置作为真实元素吸收到在线统计中。 |
| [attention.cuh](../../common/attention.cuh) 第48行 | `int row = blockIdx.x, bh = row / S;` | 由当前查询行找到批次/头，后面把该行概率与同一bh的值相配。 |
| [attention.cuh](../../common/attention.cuh) 第50行 | `for (int d = threadIdx.x; d < D; d += 256) {` | 各线程独占输出通道d，沿键轴累加所有概率乘V贡献，不与其他线程争写同一O。 |
| [attention.cuh](../../common/attention.cuh) 第52行 | `float sum = 0;` | 当前输出通道的私有加权和从0起，接下来每个键都贡献一次。 |
| [attention.cuh](../../common/attention.cuh) 第54行 | `for (int t = 0; t < T; ++t)` | 按键顺序收集此查询的全部值贡献；此时输入p已是归一化概率。 |
| [attention.cuh](../../common/attention.cuh) 第56行 | `sum = fmaf(p[size_t(row) * T + t], v[(size_t(bh) * T + t) * D + d], sum);` | 用键t的概率加权同位置V[t,d]；不能拿另一键的值或沿查询轴求和。 |

第一次不用同时展开所有辅助分支：先按本版选中的参数走完上表，再回到“改错会怎样”看必要条件。行号来自本次源码；它只是定位工具，不能替代上面的数值过程。

## 对着源码读

当前源码[kernel.cu](../../attention/版本V0-物化注意力/kernel.cu)中的对应片段如下；这里只摘录，不改变执行顺序。

```cpp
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
```

口语版逐行读：先算 size=BH*S*T，它是 score 表的元素个数；`probability=work+size` 让概率表紧跟分数表之后，两张表共用一块 work。然后按顺序四次启动，每次 `lab::check(cudaGetLastError())` 只查"这次启动提交有没有出错"，不等算完——真正的先后依赖靠默认流顺序维持。

当前源码[attention.cuh](../../common/attention.cuh)中的对应片段如下；这里只摘录，不改变执行顺序。

```cpp
// 函数领读：scores。
// 参数/结果/并发：Q/K借用，score写[BH*S,T]；一块一查询，各线程独占键位置，因果先屏蔽，点积沿D求和。
static __global__ void scores(const float *q, const float *k, float *score, int S, int T, int D,
                              bool causal) {
    // 标准前向一块负责一条查询row；线程i随后沿不同键位置跨步，不能把i当查询号。
    int row = blockIdx.x, i = threadIdx.x;
    // 将合并行号拆成批次/头bh与查询位置s，Q的S行距与K/V的T行距不同。
    int bh = row / S, s = row % S;
    // 各线程领取不同键t，一个线程顺序遍历D算一项打分；没有使用矩阵硬件指令。
    for (int t = i; t < T; t += 256) {
        // 当前查询与当前键的通道点积从0起，不能把上一键的分数带过来。
        float dot = 0;
        // 沿特征轴逐项乘加Q/K，同一t的D个乘积合成一个标量分数。
        for (int d = 0; d < D; ++d)
            // 用同一bh、查询s和键t的对应通道乘加；Value（值）V不参加这个匹配点积。
            dot = fmaf(q[(size_t(bh) * S + s) * D + d], k[(size_t(bh) * T + t) * D + d], dot);
        // 因果模式先屏蔽t>s，再按1/sqrt(D)缩放打分；本接口左上对齐，不能误当单查询解码右对齐。
        score[size_t(row) * T + t] = (causal && t > s) ? -INFINITY : dot * rsqrtf(float(D));
    }
}
// 函数领读：apply_values。
// 参数/结果/并发：概率p与V只读，o独立写[BH,S,D]；每线程独占通道并沿T累计，无原子争写。
static __global__ void apply_values(const float *p, const float *v, float *o, int S, int T,
                                    int D) {
    // 由当前查询行找到批次/头，后面把该行概率与同一bh的值相配。
    int row = blockIdx.x, bh = row / S;
    // 各线程独占输出通道d，沿键轴累加所有概率乘V贡献，不与其他线程争写同一O。
    for (int d = threadIdx.x; d < D; d += 256) {
        // 当前输出通道的私有加权和从0起，接下来每个键都贡献一次。
        float sum = 0;
        // 按键顺序收集此查询的全部值贡献；此时输入p已是归一化概率。
        for (int t = 0; t < T; ++t)
            // 用键t的概率加权同位置V[t,d]；不能拿另一键的值或沿查询轴求和。
            sum = fmaf(p[size_t(row) * T + t], v[(size_t(bh) * T + t) * D + d], sum);
        // 写当前查询当前通道的最终注意力输出，形状恢复为[BH,S,D]。
        o[size_t(row) * D + d] = sum;
    }
}
// 函数领读：logsum。
// 参数/结果/并发：输入分数表x，输出每行LSE；共享State统计需全256线程参与，只有线程0写行标量。
static __global__ void logsum(const float *x, float *lse, int T) {
    // 对数指数和记录也需要跨组状态合并，这份共享区只存统计，不是整张概率表。
    __shared__ State scratch[32];
    // 当前线程从空在线统计开始，掩码排除的位置不会被伪造成零分数。
    State s{-INFINITY, 0};
    // 把本查询分数行的键列分摊给256线程，为反向保存行级统计。
    for (int t = threadIdx.x; t < T; t += 256) {
        // 读取已物化的缩放分数；x在这里是分数表，不是原始Q。
        float z = x[size_t(blockIdx.x) * T + t];
        // 不把因果屏蔽位置作为真实元素吸收到在线统计中。
        if (z != -INFINITY)
            // 当前有效分数形成单项State并吸收，必要时把旧分母换到新的最大值尺度。
            s = merge(s, State{z, 1});
    }
    // 合成并广播全行最大值与相对指数和，所有线程参加助手的块交接。
    s = block_state(s, scratch);
    // 仅块内线程0写本查询的全局LSE标量；这不是把每个线程局部State分别写出。
    if (!threadIdx.x)
        // 由线程0保存LSE（Log Sum Exp，对数指数和），以后可用score-LSE重建概率。
        lse[blockIdx.x] = s.m + logf(s.d);
}
```

三个核各讲了什么：

- `scores`：每块领一条查询（一个 row），先从 row 拆回 bh 和 s，然后块内 256 线程沿键轴跨步分工。每个线程对每条键做一件事：把 Q 行和 K 行逐通道做乘加（`fmaf` 是乘加一条指令），再除以 sqrt(D) 存进 score。遇到因果遮罩禁止的位置（t>s），直接写 -INFINITY——负无穷在下一步取指数后自然是 0，所以遮罩必须在归一化之前生效，而不是事后把概率清零。
- `apply_values`：角色反过来，每个线程负责若干个输出通道 d，沿键轴 t 把"概率×V"一路乘加进 sum。为什么要沿 t 求和？因为输出一行是整条键轴上的加权合计。
- `logsum`：它不重算概率，只对 score 的一行做"最大值+指数和"的在线统计。每个线程先各自跨步收集一个局部 State（m/d 成对状态），再用 `block_state` 在全块内合并（这套交接在[规约原语](../../common/规约原语.md)里拆开讲），最后 lane 记下 m+log(d) 存进 LSE。它不保存整张概率供反向使用——反向要重算，见后面那一页。
- 下标顺序统一是"先定位 bh，再定位 s/t，最后定位 d"。不要把 score 的行距 T 拿去算 Q 的行距 D——两个数组的每行宽度不一样。

## 改错会怎样

- 如果你沿查询轴而不是键轴归一化，每条查询的权重就不再各自和为 1，加权出来的 O 会整体错位——归一化的"行"是查询，"列"是被分的键。
- 如果因果遮罩放在 softmax 之后、只把概率清零却不重新归一化，权重和会小于 1，被遮住的部分凭空蒸发了权重——正确做法是像源码那样在打分阶段就写 -INFINITY。
- 如果你把 work 容量只按一张表分配，probability 的写入会越过 work 的末尾写坏别的显存；本接口真实分配两张表（见 api.cu 里 temp 的计算）。

## 完整调用

本页的代码不是自行执行的`main`函数。命令入口先创建连续的32位浮点数组，再经[lab.py](../../tests/lab.py)把主机地址传入[api.cu](../../common/api.cu)。其中的实际分发路径是：

`lab_attention` → `attentions[0]` → `attention_0` → 本页对应设备函数。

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
.venv/bin/python cuda_kernels/tests/demo.py --family attention --version 0
.venv/bin/python cuda_kernels/tests/verify.py --group attention
.venv/bin/python cuda_kernels/tests/benchmark.py --family attention --version 0 \
  --trials 5 --warmup 10 --iters 10
```

第一条打印本组几项固定输入和实际输出，用来确认入口；第二条遍历本组版本和多种形状，用64位浮点参考检查完整输出。第三条选择当前版本采样，先预热，再记录每次完整设备运算时间。

默认只打印，不写文件；若附加`--output /tmp/一个新文件名.json`，验证和基准会新建记录，文件已存在则拒绝覆盖。旧实验数据保留原处，手算表里的数字属于示意。

## 怎么读证据

既有[完整输出记录](../../reports/2026-11-01-delivery-correctness.json)包含本版本16项数值对照，覆盖输入中的最大绝对误差为`7.1192353e-07`。这个最大值受输入量级和长度影响，不能拿来跨算子比较质量；逐案例容差与输入见[验证程序](../../tests/verify.py)。此处保留原交付数值，当前逐行注释版的结构证明与重新验证见[本轮报告](../../reports/2026-11-02-beginner-style.md)；本次不新增性能优化结论。

既有[基准原始记录](../../reports/2026-11-01-delivery-benchmark.json)在形状`[2, 128, 128, 64]`上保留5轮、每轮10次样本，各轮中位数再取中位数为`0.053520`毫秒。这个区间不含显存分配和主机传输，但包含完整算子内部多个启动的间隙；笔记本功耗/频率与缓存状态未完全隔离，版本号不保证速度单调提高。

动态内存访问检查、共享数据竞争检查与屏障检查在原实验中均被WSL的Windows Display Driver Model（Windows显示驱动模型）调试接口初始化失败阻止，不能从数值通过推断这些检查也通过。具体日志、设备与完整实现边界见[实验报告](../../reports/README.md)和[范围对照](../../SCOPE.md)。

## 接着读什么

本版留下的麻烦很明确：score 和 probability 两张表随 S×T 增长，序列一长显存先被吃光。下一版：[版本V1-键值外循环](../版本V1-键值外循环/README.md)——不存表，改成每次只装 16 条键值进共享内存、每条查询带三个随身的数在线滚动。回到[本组路线](../README.md)可对比整个演进；上游章节与固定来源提交见[SOURCE.json](../../SOURCE.json)。
