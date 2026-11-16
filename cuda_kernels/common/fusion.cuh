// 阅读位置：common/fusion.cuh
// 职责与领读：融合成对实验的公共数学定义：先偏置/激活，再固定索引哈希，最后层归一化/丢弃与缩放。
// 本次只展开原有语句并加注释，不新增调参、精度路线或性能机制。
// 资源约定：设备输入/输出只借用，分配与释放由common/api.cu管理；共享数据只在本块存活。
// 职责：融合前后使用相同数学定义；临时数组归主机API持有，kernel只借用。
// 头文件在同一个编译单元只展开一次，防止重复声明；不改变设备运行流程。
#pragma once
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include "softmax.cuh"
// 把这些公共名字放进lab命名空间，调用时用lab::区分；它不是设备线程组。
namespace lab {
// 函数领读：activate。
// 参数/结果/并发：v是本线程偏置后的值，kind选修正线性/高斯误差激活；返回一个float，无共享状态，不修改原输入。
__device__ inline float activate(float v, int kind) {
    // kind=0选择Rectified Linear Unit（修正线性单元），这一分支对偏置后数值截去负半轴。
    if (kind == 0)
        // 负数变0、正数保持；此处v已经包含偏置，不能调换成激活后再加偏置。
        return fmaxf(v, 0.f); // Rectified Linear Unit（修正线性单元）。
    // Gaussian Error Linear Unit（高斯误差线性单元），erf精确定义，非tanh近似。
    // 另一分支使用Gaussian Error Linear Unit（高斯误差线性单元）的erf定义，不混用tanh近似配方。
    return .5f * v * (1.f + erff(v * .7071067811865475f));
}
// 函数领读：bias。
// 参数/结果/并发：借用X与列偏置b，写y当前逐元素结果；size是总元素数，n是列数，输出与输入独立，无块通信。
static __global__ void bias(const float *x, const float *b, float *y, int size, int n) {
    // 线性线程号i唯一对应输入/输出元素；偏置类函数再用i%n找列参数，激活/丢弃/缩放只用该元素位置。
    int i = blockIdx.x * 256 + threadIdx.x;
    // 保护最后不足256项的尾块；本组逐元素函数没有块屏障，无效线程不访问数组。
    if (i < size)
        // 只加当前列偏置并写中间/最终数组，先保留完整加法结果给下一启动消费。
        y[i] = x[i] + b[i % n];
}
// 函数领读：activation。
// 参数/结果/并发：借用输入x与独立输出y，kind固定激活定义；每线程唯一元素，不包含偏置或行统计。
static __global__ void activation(const float *x, float *y, int size, int kind) {
    // 线性线程号i唯一对应输入/输出元素；偏置类函数再用i%n找列参数，激活/丢弃/缩放只用该元素位置。
    int i = blockIdx.x * 256 + threadIdx.x;
    // 保护最后不足256项的尾块；本组逐元素函数没有块屏障，无效线程不访问数组。
    if (i < size)
        // 读取偏置后的中间值执行指定激活，不能误读最初X而跳过偏置。
        y[i] = activate(x[i], kind);
}
// 函数领读：bias_activation。
// 参数/结果/并发：同一线程先加列偏置再激活，写唯一Y元素；不访问work中间矩阵，无块屏障。
static __global__ void bias_activation(const float *x, const float *b, float *y, int size,
                                       int n, int kind) {
    // 线性线程号i唯一对应输入/输出元素；偏置类函数再用i%n找列参数，激活/丢弃/缩放只用该元素位置。
    int i = blockIdx.x * 256 + threadIdx.x;
    // 保护最后不足256项的尾块；本组逐元素函数没有块屏障，无效线程不访问数组。
    if (i < size)
        // 同一线程内先加偏置再激活，直接写Y，省中间设备读写但不删数学步骤。
        y[i] = activate(x[i] + b[i % n], kind);
}
// 索引哈希使分离/融合版获得完全相同的掩码；这是教学计数器发生器，不是Philox兼容实现。
// 函数领读：uniform。
// 参数/结果/并发：index/seed按值输入，返回本地固定哈希浮点u；无全局随机状态，不与其他库随机序列声明兼容。
__device__ inline float uniform(unsigned index, unsigned seed) {
    // 用元素全局索引与固定种子按位异或初始化哈希；相同索引/种子保证成对实验同一掩码。
    unsigned h = index ^ seed;
    // 右移再异或混合编号的高低位；这是本地固定哈希步骤，不推进外部随机状态。
    h ^= h >> 16;
    // 无符号定宽乘法继续混合位模式，按字宽保留结果；固定常量是发生器规则的一部分。
    h *= 0x7feb352du;
    // 再次混合不同位位置，不能仅凭相同seed要求它与其他库随机序列相同。
    h ^= h >> 15;
    // 第二个固定乘法步骤保持每项可由索引独立重算，不需要保存每元素随机状态。
    h *= 0x846ca68bu;
    // 右移再异或混合编号的高低位；这是本地固定哈希步骤，不推进外部随机状态。
    h ^= h >> 16;
    // 取高24位除以2的24次方形成[0,1)浮点u；随后与丢弃概率比较。
    return (h >> 8) * (1.f / 16777216.f);
}
// 函数领读：dropout。
// 参数/结果/并发：借用归一化结果x，按全局索引/种子决定保留并写y；p须在[0,1)，每元素唯一写入，不改行统计。
static __global__ void dropout(const float *x, float *y, int size, float probability,
                               unsigned seed) {
    // 线性线程号i唯一对应输入/输出元素；偏置类函数再用i%n找列参数，激活/丢弃/缩放只用该元素位置。
    int i = blockIdx.x * 256 + threadIdx.x;
    // 保护最后不足256项的尾块；本组逐元素函数没有块屏障，无效线程不访问数组。
    if (i < size)
        // u不小于p才保留，并除以1-p维持平均幅度；p=1已由主机拒绝以免除0。
        y[i] = uniform(i, seed) >= probability ? x[i] / (1 - probability) : 0.f;
}
// Layer Normalization（层归一化）用总体方差、epsilon=1e-5；w为gamma、b为beta。
// variance计算中心化平方而非E[x²]-E[x]²，避免大偏置下的相消；同一行全块协作。
// 尖括号声明编译期类型/选项，选项不会成为每线程重新判断的运行数据；只读本版本选中的分支。
template <bool Drop>
// 函数领读：norm。
// 参数/结果/并发：x为当前行输入，w/b为列gamma/beta，y独立输出；两次统计全256线程协作，Drop仅选择最终是否应用固定掩码。
__global__ void norm(const float *x, const float *w, const float *b, float *y, int n,
                     float probability, unsigned seed) {
    // 两次行统计复用同一份组小计空间；不是存全部输入行。
    __shared__ float scratch[32];
    // 层归一化一块对应一行，所有块内线程共同统计这同一行。
    int row = blockIdx.x;
    // 定位本行输入/输出起点，后面j仍是行内列；全局掩码索引用off+j。
    size_t off = size_t(row) * n;
    // 每线程局部行和从0起，扫描自己负责的列后才做全块合并。
    float sum = 0;
    // 每线程跨步处理真实列；无列线程仍以0参加块规约。
    for (int j = threadIdx.x; j < n; j += 256)
        // 把当前列纳入局部和，尚未除以元素数，也不是对每线程自己的列单独归一化。
        sum += x[off + j];
    // 合并全行后除n得到均值，所有256线程获得同一mean。
    float mean = block_reduce(sum, scratch) / n;
    // 另起一个局部平方偏差和，避免拿前阶段的行和继续累加。
    float variance = 0;
    // 每线程跨步处理真实列；无列线程仍以0参加块规约。
    for (int j = threadIdx.x; j < n; j += 256) {
        // 用同一全行均值中心化当前输入，后面平方的是偏差而非原始大数。
        float d = x[off + j] - mean;
        // 累计中心化平方偏差，避免两个很大的近数相减求方差。
        variance += d * d;
    }
    // 总体方差除n，先加固定epsilon再取倒数平方根；常数行也不会除0。
    float inv = rsqrtf(block_reduce(variance, scratch) / n + 1e-5f);
    // 每线程跨步处理真实列；无列线程仍以0参加块规约。
    for (int j = threadIdx.x; j < n; j += 256) {
        // 先标准化再按列gamma缩放、beta平移；w/b不是按行参数。
        float v = (x[off + j] - mean) * inv * w[j] + b[j];
        // 仅融合丢弃实例在本输出循环应用掩码；分离对照在后续独立启动里做同一件事。
        if constexpr (Drop)
            // 使用真实全局元素号生成同规则掩码；不能只用j让每行重复一个模式。
            v = uniform(static_cast<unsigned>(off + j), seed) >= probability
                    // 保留项按1-p缩放；不改变前面统计时的输入集合，不能先删输入再求均值。
                    ? v / (1 - probability)
                    // 掩码判定丢弃时把当前输出值置0；这不会把该元素从前面的均值和方差统计中移除。
                    : 0.f;
        // 把当前最终值写到唯一对应输出；融合版不访问中间work，但API仍可能分配它。
        y[off + j] = v;
    }
}
// 函数领读：scale_input。
// 参数/结果/并发：借用x/y，逐元素写x乘scale的单精度结果；这是分离对照的第一个启动，不负责概率归一化。
static __global__ void scale_input(const float *x, float *y, int size, float scale) {
    // 线性线程号i唯一对应输入/输出元素；偏置类函数再用i%n找列参数，激活/丢弃/缩放只用该元素位置。
    int i = blockIdx.x * 256 + threadIdx.x;
    // 保护最后不足256项的尾块；本组逐元素函数没有块屏障，无效线程不访问数组。
    if (i < size)
        // 分离缩放对照先把乘法结果按float存入工作区，下一启动才做归一化。
        y[i] = x[i] * scale;
}
} // namespace lab
