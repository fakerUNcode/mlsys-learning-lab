// 阅读位置：attention/分页V0-逻辑物理映射/kernel.cu
// 职责与领读：原文相关机制的本仓库补充例子，不冒称原文给出的逐字实现；按本目录README的原文对照与阶段顺序领读。
// 本次只展开原有语句并加注释，不新增调参、精度路线或性能机制。
// 资源约定：设备输入/输出只借用，分配与释放由common/api.cu管理；共享数据只在本块存活。
// 职责：PagedAttention（分页注意力）单query教学版；block_table[BH,pages]为物理页编号。
// K/V布局[physical_pages,page_size,D]；逻辑尾页只读T个有效位置，不把填充算作token。
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include "common/attention.cuh"
// 匿名命名空间把当前文件的内部助手限制在本编译单元，不向别的版本暴露同名kernel。
namespace {
// 函数领读：paged。
// 参数/结果/并发：Q只读，K/V为物理页数组，table为整数页表；每头一块32线程，逻辑t查物理页后读取，只处理T项真实历史。
__global__ void paged(const float *q, const float *k, const float *v, const int *table,
                      float *o, int T, int D, int page_size, int pages) {
    // 合并/分页每头一块32线程；lane仍只负责通道，不当成键编号。
    int bh = blockIdx.x, lane = threadIdx.x;
    // 本lane的最多4个通道分子从0起，直到处理完整段才交出，不提前除局部分母。
    float a[4] = {};
    // 当前段/合并器从空在线状态开始，空段会保持d=0，后续显式跳过。
    lab::State s{-INFINITY, 0};
    // 分页仅遍历T条真实历史，不把尾页剩余空间算成更多键。
    for (int t = 0; t < T; ++t) {
        // 逻辑页号t/page_size先查当前头的页表，结果才是物理页编号。
        int physical = table[bh * pages + t / page_size];
        // 物理页起点加页内偏移定位K/V行首，再在下面加真实通道。
        size_t off = (size_t(physical) * page_size + t % page_size) * D;
        // 当前查询/键的私有点积清零，随后仅累加本次匹配的有效通道。
        float dot = 0;
        // 每lane通道为lane+32*h；4槽覆盖至多128通道，真实D边界仍需单独检查。
        for (int h = 0; h < 4; ++h)
            // D不是32倍数时，只访问实际存在的通道；空通道不退出其他参与者的交换。
            if (lane + 32 * h < D)
                // 读取映射后的K通道进行点积，不能把逻辑t直接当连续物理地址。
                dot = fmaf(q[bh * D + lane + 32 * h], k[off + lane + 32 * h], dot);
        // 组内完整分数广播后求新最大值，所有lane使用相同缩放分数与m。
        float z = lab::warp_dot(dot) * rsqrtf(float(D)), m = fmaxf(s.m, z),
              // c修旧贡献，w是新键相对指数；旧段为空时贡献为0，避免无穷差。
              c = s.d == 0 ? 0.f : expf(s.m - m), w = expf(z - m);
        // 每lane通道为lane+32*h；4槽覆盖至多128通道，真实D边界仍需单独检查。
        for (int h = 0; h < 4; ++h)
            // D不是32倍数时，只访问实际存在的通道；空通道不退出其他参与者的交换。
            if (lane + 32 * h < D)
                // 同一物理off取V，与该键的权重严格配套；映射只改寻址，不改在线合并规则。
                a[h] = a[h] * c + w * v[off + lane + 32 * h];
        // 同时更新最大值与相对分母，和分子使用同一个c/w尺度。
        s = {m, s.d * c + w};
    }
    // 每lane通道为lane+32*h；4槽覆盖至多128通道，真实D边界仍需单独检查。
    for (int h = 0; h < 4; ++h)
        // D不是32倍数时，只访问实际存在的通道；空通道不退出其他参与者的交换。
        if (lane + 32 * h < D)
            // 全部有效历史合并后才除最终分母，输出当前单查询各通道。
            o[bh * D + lane + 32 * h] = a[h] / s.d;
}
} // namespace
// 函数领读：paged_launch。
// 参数/结果/并发：所有参数借用已分配设备数组，形状与本目录注释一致；这里只按默认流提交各计算阶段，不接管资源、不主动等待下载。
void paged_launch(const float *q, const float *k, const float *v, const int *table, float *o,
                  int BH, int T, int D, int page_size) {
    // 按所声明网格异步启动paged，设备指针只借用；这不是普通主机函数同步返回结果。
    paged<<<BH, 32>>>(q, k, v, table, o, T, D, page_size, lab::ceil_div(T, page_size));
}
