// 阅读位置：attention/解码V0-分段合并/kernel.cu
// 职责与领读：原文相关机制的本仓库补充例子，不冒称原文给出的逐字实现；按本目录README的原文对照与阶段顺序领读。
// 本次只展开原有语句并加注释，不新增调参、精度路线或性能机制。
// 资源约定：设备输入/输出只借用，分配与释放由common/api.cu管理；共享数据只在本块存活。
// 职责：Flash-Decoding（分段解码注意力）的最小实现；一条query把长K/V拆成splits段。
// partial[BH,splits,D+2]存m、l、未归一化分子；合并时必须按最大值重新缩放，不能平均输出。
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include "common/attention.cuh"
// 匿名命名空间把当前文件的内部助手限制在本编译单元，不向别的版本暴露同名kernel。
namespace {
// 函数领读：split。
// 参数/结果/并发：一块负责当前bh/seg，Q一查询、K/V一段历史；写partial的m/d/分子，32lane协作点积，不先归一化段输出。
__global__ void split(const float *q, const float *k, const float *v, float *partial, int T,
                      int D, int splits) {
    // 分段解码一块负责一头的一段历史，块内32线程沿通道分工，seg不是查询号。
    int bh = blockIdx.x, seg = blockIdx.y, lane = threadIdx.x;
    // 本lane的最多4个通道分子从0起，直到处理完整段才交出，不提前除局部分母。
    float a[4] = {};
    // 当前段/合并器从空在线状态开始，空段会保持d=0，后续显式跳过。
    lab::State s{-INFINITY, 0};
    // 历史分段向上取整，最后一段可能短或空；end截到真实T，不把填充当历史。
    int width = lab::ceil_div(T, splits), begin = seg * width, end = min(T, begin + width);
    // 只遍历本段真实键；同一键不会由其他段重复统计。
    for (int t = begin; t < end; ++t) {
        // 当前查询/键的私有点积清零，随后仅累加本次匹配的有效通道。
        float dot = 0;
        // 每lane通道为lane+32*h；4槽覆盖至多128通道，真实D边界仍需单独检查。
        for (int h = 0; h < 4; ++h)
            // D不是32倍数时，只访问实际存在的通道；空通道不退出其他参与者的交换。
            if (lane + 32 * h < D)
                // 先计算本lane负责通道的部分匹配；Q在解码接口每头只有一条查询，布局不含S轴。
                dot = fmaf(q[bh * D + lane + 32 * h],
                           // 配对同一头/历史t的K通道，后面组内汇总所有lane的部分点积。
                           k[(size_t(bh) * T + t) * D + lane + 32 * h], dot);
        // 组内完整分数广播后求新最大值，所有lane使用相同缩放分数与m。
        float z = lab::warp_dot(dot) * rsqrtf(float(D)), m = fmaxf(s.m, z),
              // c修旧贡献，w是新键相对指数；旧段为空时贡献为0，避免无穷差。
              c = s.d == 0 ? 0.f : expf(s.m - m), w = expf(z - m);
        // 每lane通道为lane+32*h；4槽覆盖至多128通道，真实D边界仍需单独检查。
        for (int h = 0; h < 4; ++h)
            // D不是32倍数时，只访问实际存在的通道；空通道不退出其他参与者的交换。
            if (lane + 32 * h < D)
                // 旧通道分子随最大值换尺度，再加本键对应V贡献；K/V必须按同t配对。
                a[h] = a[h] * c + w * v[(size_t(bh) * T + t) * D + lane + 32 * h];
        // 同时更新最大值与相对分母，和分子使用同一个c/w尺度。
        s = {m, s.d * c + w};
    }
    // 定位本头本段的partial行；每行前两项存m/d，其后D项存未归一化分子。
    size_t off = (size_t(bh) * splits + seg) * (D + 2);
    // 每段m/d只有lane0写一次；其他lane负责自己通道的分子，不重复争写标量。
    if (!lane) {
        // partial第0字段保存段最大值，合并时用于统一不同段的指数尺度。
        partial[off] = s.m;
        // 第1字段保存段相对指数和；空段写0，不能拿局部输出均值代替。
        partial[off + 1] = s.d;
    }
    // 每lane通道为lane+32*h；4槽覆盖至多128通道，真实D边界仍需单独检查。
    for (int h = 0; h < 4; ++h)
        // D不是32倍数时，只访问实际存在的通道；空通道不退出其他参与者的交换。
        if (lane + 32 * h < D)
            // 第2项起写该lane持有的未归一化分子通道，供第二个启动合并。
            partial[off + 2 + lane + 32 * h] = a[h];
}
// 函数领读：combine。
// 参数/结果/并发：partial只读，O独立；一块一头合并所有分段，空段跳过，所有贡献换尺度后才除最终分母。
__global__ void combine(const float *partial, float *o, int D, int splits) {
    // 合并/分页每头一块32线程；lane仍只负责通道，不当成键编号。
    int bh = blockIdx.x, lane = threadIdx.x;
    // 当前段/合并器从空在线状态开始，空段会保持d=0，后续显式跳过。
    lab::State s{-INFINITY, 0};
    // 本lane的最多4个通道分子从0起，直到处理完整段才交出，不提前除局部分母。
    float a[4] = {};
    // 第二次启动遍历所有分段统计，段长不等也可正确按分母加权合并。
    for (int seg = 0; seg < splits; ++seg) {
        // 定位本头本段的partial行；每行前两项存m/d，其后D项存未归一化分子。
        size_t off = (size_t(bh) * splits + seg) * (D + 2);
        // 读取这一段配套的m/d，先判断空段再做指数差，不能把空段当单项零分数。
        lab::State b{partial[off], partial[off + 1]};
        // 空段直接跳过；分段数大于历史长度时这是常见合法状态。
        if (b.d == 0)
            // 当前空段没有贡献，不计算负无穷尺度差，也不增分母。
            continue;
        // 合并器与新段先选共同m，旧总账乘c，新段乘w，不能平均两个局部输出。
        float m = fmaxf(s.m, b.m), c = s.d == 0 ? 0.f : expf(s.m - m), w = expf(b.m - m);
        // 每lane通道为lane+32*h；4槽覆盖至多128通道，真实D边界仍需单独检查。
        for (int h = 0; h < 4; ++h)
            // D不是32倍数时，只访问实际存在的通道；空通道不退出其他参与者的交换。
            if (lane + 32 * h < D)
                // 把两段分子统一到新尺度后相加，保持通道对应，不先除各自分母。
                a[h] = a[h] * c + w * partial[off + 2 + lane + 32 * h];
        // 合并分母也使用相同c/w；段长差异通过各段d自然参与权重。
        s = {m, s.d * c + b.d * w};
    }
    // 每lane通道为lane+32*h；4槽覆盖至多128通道，真实D边界仍需单独检查。
    for (int h = 0; h < 4; ++h)
        // D不是32倍数时，只访问实际存在的通道；空通道不退出其他参与者的交换。
        if (lane + 32 * h < D)
            // 全部有效历史合并后才除最终分母，输出当前单查询各通道。
            o[bh * D + lane + 32 * h] = a[h] / s.d;
}
} // namespace
// 函数领读：decode_launch。
// 参数/结果/并发：所有参数借用已分配设备数组，形状与本目录注释一致；这里只按默认流提交各计算阶段，不接管资源、不主动等待下载。
void decode_launch(const float *q, const float *k, const float *v, float *o, float *partial,
                   int BH, int T, int D, int splits) {
    // 按所声明网格异步启动split，设备指针只借用；这不是普通主机函数同步返回结果。
    split<<<dim3(BH, splits), 32>>>(q, k, v, partial, T, D, splits);
    // 立即检查刚提交的设备启动错误，随后同流操作保持顺序；这行不是等待设备完成。
    lab::check(cudaGetLastError());
    // 按所声明网格异步启动combine，设备指针只借用；这不是普通主机函数同步返回结果。
    combine<<<BH, 32>>>(partial, o, D, splits);
    // 立即检查刚提交的设备启动错误，随后同流操作保持顺序；这行不是等待设备完成。
    lab::check(cudaGetLastError());
}
