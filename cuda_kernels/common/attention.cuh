// 阅读位置：common/attention.cuh
// 职责与领读：注意力公共执行体：标准分数/加权值在前，分块V1/V2在后；沿Q/K/V的真实形状读，不把助手名当解释。
// 本次只展开原有语句并加注释，不新增调参、精度路线或性能机制。
// 资源约定：设备输入/输出只借用，分配与释放由common/api.cu管理；共享数据只在本块存活。
// 职责：Attention（注意力）前向核心。BH合并batch/head，Q[BH,S,D]，K/V[BH,T,D]。
// 仅FP32前向，无Tensor Core（矩阵运算硬件单元）；D<=128；只借用设备地址。
// 头文件在同一个编译单元只展开一次，防止重复声明；不改变设备运行流程。
#pragma once
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include "softmax.cuh"
// 把这些公共名字放进lab命名空间，调用时用lab::区分；它不是设备线程组。
namespace lab {
// 共享键值片一次容纳16键、每键最多128通道；这是当前教学配置，主机限制D不能超过128。
constexpr int max_d = 128, key_tile = 16;
// 函数领读：warp_dot。
// 参数/结果/并发：输入本lane部分点积，返回全32lane相同完整点积；先求组和再广播lane0，不分配内存。
__device__ inline float warp_dot(float x) {
    // 先把32个lane各自的通道点积加成组总和，此时只有lane0拥有完整值。
    x = warp_reduce(x);
    // 再把lane0完整点积广播给全组，使每lane用同一分数更新最大值和权重。
    return __shfl_sync(0xffffffffu, x, 0);
}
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
// V1：每个BH只有一块，外层K/V块、内层Q块；每轮把归一化O、m、l落回全局显存。
// V2：每块持有4条Q，外层Q并行；未归一化分子驻留寄存器，最后只除一次。
// 各warp独占一条Q，无跨warp累加。共享K/V由全块协作装入，所以无效Q也不能退出屏障。
// 尖括号声明编译期类型/选项，选项不会成为每线程重新判断的运行数据；只读本版本选中的分支。
template <bool V2>
// 函数领读：flash。
// 参数/结果/并发：Q/K/V只读，O/LSE独立，state供V1跨片；128线程共同装K/V，4组各管查询，尾组仍参与块交接。
__global__ void flash(const float *q, const float *k, const float *v, float *o, float *lse,
                      float *state, int S, int T, int D, bool causal) {
    // 每块拥有独立K/V临时片，各声明16×128；真实装载只访问D个有效通道。
    __shared__ float keys[key_tile][max_d], values[key_tile][max_d];
    // 128线程分为4个线程束（Warp，32线程）；每束负责一条查询，lane沿D分工。
    // 例如D=33时lane0持有通道0和32，其他lane最多一项，不足项不访问。
    // 128线程分4个线程束（Warp，32线程执行组），每组负责一条查询，lane沿通道分摊。
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    // V1网格x仅铺批次/头；V2网格x铺查询片、y铺批次/头，参数改变真实工作划分。
    int bh = V2 ? blockIdx.y : blockIdx.x;
    // 每lane最多持有4个通道：a是未归一化分子，qreg是查询值，两者都在本线程私有。
    float a[4] = {}, qreg[4] = {};
    // 为当前查询初始化空最大值/分母；V2跨全部键片保留，V1每查询每片会恢复全局状态。
    State stat{-INFINITY, 0};
    // V2当前块最多4条查询，由块x起点加组号定位；它不是通道号。
    int fixed_q = blockIdx.x * 4 + warp;
    // 仅查询并行实例编译保留接下来的固定查询预读、因果上界或最终一次写出。
    if constexpr (V2)
        // h选择本lane的第0..3个通道槽，真实通道为lane+32*h，最多覆盖128维。
        for (int h = 0; h < 4; ++h)
            // 尾查询块与尾通道都检查后再读Q，无效组不能越界读取但仍要参加共享片屏障。
            if (fixed_q < S && lane + 32 * h < D)
                // V2提前保存自己固定查询的有效通道，在后续键片循环中复用，不反复从Q读取。
                qreg[h] = q[(size_t(bh) * S + fixed_q) * D + lane + 32 * h];
    // 默认遍历全部键历史；只有V2因果模式才收紧后续整片访问上界。
    int end = T;
    // 仅查询并行实例编译保留接下来的固定查询预读、因果上界或最终一次写出。
    if constexpr (V2)
        // 这里位于V2分支：因果开关才允许利用查询片上界跳过完全未来的键片。
        if (causal)
            // 限定外层片起点的范围；进入的一片仍可能装16键，片内还要逐键应用t<=s。
            end = min(T, int(blockIdx.x + 1) * 4);
    // 按真实顺序：协作搬K/V -> 读共享片计算点积 -> 更新统计与分子 -> 同步换片。
    // 外层每次装一个16键共享片，start是全局键起点，不是查询编号。
    for (int start = 0; start < end; start += key_tile) {
        // 全部128线程协作覆盖16×D个有效通道；一个线程可以搬多项，与查询是否有效分开。
        for (int i = tid; i < key_tile * D; i += 128) {
            // 共享片线性号拆为片内键号t和通道d，和全局键号start+t区分。
            int t = i / D, d = i % D;
            // 将当前键片真实K通道搬到共享区；尾片超出T的键补0，后续循环也限制真实键范围。
            keys[t][d] = start + t < T ? k[(size_t(bh) * T + start + t) * D + d] : 0.f;
            // V必须与同位置K配套搬运，同一键权重只能加权对应的值。
            values[t][d] = start + t < T ? v[(size_t(bh) * T + start + t) * D + d] : 0.f;
        }
        // 全128线程交接共享K/V片；既保护装载完成后读取，也保护本片读完后才能装下一片，无效查询组仍参加。
        __syncthreads();
        // V1每键片轮流处理全部查询，V2只处理本块独占的最多4条查询。
        int qbegin = V2 ? int(blockIdx.x) * 4 : 0, qend = V2 ? min(S, qbegin + 4) : S;
        // 一次4组服务4条查询；V1可多轮，V2通常只一轮，此处base是查询起点。
        for (int base = qbegin; base < qend; base += 4) {
            // 当前组负责查询位置s；同组32线程共享同一个s，各自持有不同通道。
            int s = base + warp;
            // 标记尾部是否有这条查询；整组得到同一结果，避免只有部分lane进入点积交换。
            bool active = s < S;
            // 仅V1恢复前一键片写回的状态；V2早已在私有变量中保留跨片分子/分母。
            if constexpr (!V2) {
                // 第一片或无效查询选空State，不读尚未初始化或越界的全局旧状态。
                stat = (start == 0 || !active)
                           // 此三目真分支给空状态，先处理空集避免负无穷差造成非数值。
                           ? State{-INFINITY, 0}
                           // 有效且非首片时取上一片最大值/指数和，两字段来自同一查询行。
                           : State{state[(bh * S + s) * 2], state[(bh * S + s) * 2 + 1]};
                // 不完整的最后4行不能读state；同warp所有lane的active一致。
                // 无效查询仍保留空状态与交接参与，不能为了早退破坏共享装载的整块执行。
                if (!active)
                    // 显式保持该无效组为空，不引入任何不存在的查询贡献。
                    stat = {-INFINITY, 0};
                // h选择本lane的第0..3个通道槽，真实通道为lane+32*h，最多覆盖128维。
                for (int h = 0; h < 4; ++h)
                    // 只在真实通道范围内恢复/更新本lane私有片段，其余槽不访问全局输入输出。
                    if (lane + 32 * h < D) {
                        // V1此轮为当前查询取Q，有效才读设备输入，无效组用0占位。
                        qreg[h] = active ? q[(size_t(bh) * S + s) * D + lane + 32 * h] : 0.f;
                        // 非首片有效查询才读取旧O；旧O已经归一化，需要乘旧分母恢复分子。
                        a[h] = (active && start > 0)
                                   // 把上一片O乘旧d还原到旧最大值基准下的分子，不能直接把O当分子继续加。
                                   ? o[(size_t(bh) * S + s) * D + lane + 32 * h] * stat.d
                                   // 无效位置采用乘加中性值0；只在相应条件为假时选中，不访问不存在的输入。
                                   : 0.f;
                    }
            }
            // 片内按真实键逐项打分，双条件防止尾片填充位置成为真实历史。
            for (int t = 0; t < key_tile && start + t < T; ++t) {
                // 整组跳过不存在的查询或未来键；这是片内遮罩，和外层整片上界不是同一层。
                if (!active || (causal && start + t > s))
                    // 当前键不允许读取则不更新统计/分子，继续下一真实键，不把它当成分数0。
                    continue;
                // 当前查询与当前键的通道点积从0起，不能把上一键的分数带过来。
                float dot = 0;
                // h选择本lane的第0..3个通道槽，真实通道为lane+32*h，最多覆盖128维。
                for (int h = 0; h < 4; ++h)
                    // 每lane只处理自己实际存在的通道，D不是32倍数也不会越界。
                    if (lane + 32 * h < D)
                        // 先积累本lane负责通道的部分点积，后面的warp_dot才把32lane合成完整匹配分数。
                        dot = fmaf(qreg[h], keys[t][lane + 32 * h], dot);
                // 每个lane先求自己通道的部分点积，束内求和后广播完整分数。
                // 组内总点积广播后按1/sqrt(D)缩放，所有lane用同一score更新在线统计。
                float score = warp_dot(dot) * rsqrtf(float(D));
                // 新最大值改变指数尺度；旧分子与旧分母必须一起乘correction。
                // 只修分母会改变输出；初始d=0时直接令旧贡献为0，避免无穷差。
                // 找旧最大值与新分数的共同基准m，后续旧分子/分母都要换到这一基准。
                float m = fmaxf(stat.m, score),
                      // 空旧状态直接取0贡献；否则exp(旧m-新m)是旧账换尺度系数。
                      correction = stat.d == 0 ? 0.f : expf(stat.m - m),
                      // 新键相对新最大值的指数权重，还没除以全局最终分母。
                      weight = expf(score - m);
                // 旧相对分母先乘修正，再加新项指数；不是不同最大值尺度下直接相加。
                stat.d = stat.d * correction + weight;
                // 保存新基准，下一键必须拿它与新分数比较。
                stat.m = m;
                // h选择本lane的第0..3个通道槽，真实通道为lane+32*h，最多覆盖128维。
                for (int h = 0; h < 4; ++h)
                    // 每lane只处理自己实际存在的通道，D不是32倍数也不会越界。
                    if (lane + 32 * h < D)
                        // 旧分子也乘同一修正，再加当前键对应V贡献；只修分母会算错。
                        a[h] = a[h] * correction + weight * values[t][lane + 32 * h];
            }
            // V1在每个键片后写全局状态；V2不执行这段中间写回。
            if constexpr (!V2)
                // 仅真实查询可写O/state/LSE，尾部无效组仍走到后面的块交接。
                if (active) {
                    // h选择本lane的第0..3个通道槽，真实通道为lane+32*h，最多覆盖128维。
                    for (int h = 0; h < 4; ++h)
                        // 每lane只处理自己实际存在的通道，D不是32倍数也不会越界。
                        if (lane + 32 * h < D)
                            // V1每片把分子除以当前分母写O，下一片再以O×d恢复；这产生中间全局读写。
                            o[(size_t(bh) * S + s) * D + lane + 32 * h] = a[h] / stat.d;
                    // 同一查询标量m/d/LSE只由组内lane0发布，其他lane仅负责自己的输出通道。
                    if (!lane) {
                        // V1全局状态第0字段保存最大值基准，供下一键片恢复。
                        state[(bh * S + s) * 2] = stat.m;
                        // 同一行第1字段保存相对指数和，与最大值必须成对使用。
                        state[(bh * S + s) * 2 + 1] = stat.d;
                        // 同时保存该查询LSE（Log Sum Exp，对数指数和）供反向重计算，不保存完整概率表。
                        lse[bh * S + s] = stat.m + logf(stat.d);
                    }
                }
        }
        // 全128线程交接共享K/V片；既保护装载完成后读取，也保护本片读完后才能装下一片，无效查询组仍参加。
        __syncthreads();
    }
    // V2没有在各片之间归一化/写回O，直到所有有效键都处理完才除以分母。
    // 仅查询并行实例编译保留接下来的固定查询预读、因果上界或最终一次写出。
    if constexpr (V2)
        // V2所有键片算完后只允许真实查询写最终结果，无效尾组不触碰输出。
        if (fixed_q < S) {
            // h选择本lane的第0..3个通道槽，真实通道为lane+32*h，最多覆盖128维。
            for (int h = 0; h < 4; ++h)
                // 每lane只处理自己实际存在的通道，D不是32倍数也不会越界。
                if (lane + 32 * h < D)
                    // V2跨片保留未归一化分子，直到这里才除一次最终分母并写O。
                    o[(size_t(bh) * S + fixed_q) * D + lane + 32 * h] = a[h] / stat.d;
            // 选组内lane0作为唯一标量写入者；其余lane只处理自己的通道，不重复争写同一标量。
            if (!lane)
                // 组内lane0写该固定查询的最终对数指数和，其余lane不争写。
                lse[bh * S + fixed_q] = stat.m + logf(stat.d);
        }
}
} // namespace lab
