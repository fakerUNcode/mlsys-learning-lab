// 阅读位置：common/core.cuh
// 职责与领读：公共基础：错误处理与显存/事件生命周期，以及标量/在线两级规约。先读Buffer，再读measure，再读规约助手。
// 本次只展开原有语句并加注释，不新增调参、精度路线或性能机制。
// 资源约定：设备输入/输出只借用，分配与释放由common/api.cu管理；共享数据只在本块存活。
// 职责：供各版本复用 CUDA 错误检查、内存所有权和规约原语；不选择算子版本。
// 头文件在同一个编译单元只展开一次，防止重复声明；不改变设备运行流程。
#pragma once
// 引入CUDA（Compute Unified Device Architecture，统一计算设备架构）运行时声明，提供内建线程信息、设备分配和同步接口。
#include <cuda_runtime.h>
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include <algorithm>
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include <cmath>
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include <cstring>
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include <stdexcept>
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include <string>
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include <vector>
// 把这些公共名字放进lab命名空间，调用时用lab::区分；它不是设备线程组。
namespace lab {
// 固定本实验常用块长为256；这是教学配置，不是设备要求所有程序都用256线程。
constexpr int threads = 256;
// 函数领读：ceil_div。
// 参数/结果/并发：参数x为任务数、y为每组容量；返回向上取整组数。纯整数助手，不访问设备数组，不含线程同步。
__host__ __device__ inline int ceil_div(int x, int y) {
    // 整数除法先取完整组数；有余数再补一组。比如257项每256项一组，需要2组。
    return x / y + (x % y != 0);
}
// 函数领读：check。
// 参数/结果/并发：参数是CUDA运行时返回码；成功不动作，失败抛主机异常。它既不计算张量，也不自动等待设备完成。
inline void check(cudaError_t e) {
    // 检查运行时返回码；非成功时进入下一行抛异常，让失败不能伪装成数值通过。
    if (e != cudaSuccess)
        // 把设备错误码转成人可读文本并抛出；外层C接口会捕获，不把C++异常丢给Python。
        throw std::runtime_error(cudaGetErrorString(e));
}
// RAII（Resource Acquisition Is Initialization，资源获取即初始化）：对象独占显存。
// T* 是设备地址，主机不能直接解引用；析构在异常路径也释放；禁止复制以免重复释放。
// 尖括号声明编译期类型/选项，选项不会成为每线程重新判断的运行数据；只读本版本选中的分支。
template <class T> struct Buffer {
    // p拥有设备数组的首地址；nullptr表示尚未分配。主机不能直接解引用这个设备地址。
    T *p = nullptr;
    // 构造函数接收元素数n；explicit阻止整数被无意当成Buffer，资源在构造时取得。
    explicit Buffer(size_t n) {
        // 只有元素数非零才分配/复制；零长度路径不访问空地址，下一行是条件成立时的动作。
        if (n)
            // cudaMalloc把新设备地址写入p，所以传&p；按元素数乘类型大小换算字节，失败立即抛错。
            check(cudaMalloc(&p, n * sizeof(T)));
    }
    // 离开作用域时自动析构；正常返回或异常展开都归还本对象已经取得的设备数组。
    ~Buffer() {
        // 仅在确有设备地址时释放；禁止把未分配状态误当有效数组。
        if (p)
            // 归还这一个对象独占的设备分配；析构不向外抛异常，不能据此声称释放错误也已独立检查。
            cudaFree(p);
    }
    // 禁用拷贝构造，避免两个对象复制同一地址后各释放一次。&是只读引用，不创建输入副本。
    Buffer(const Buffer &) = delete;
    // 禁用拷贝赋值，和上一行一起维持一份设备分配只有一个拥有者。
    Buffer &operator=(const Buffer &) = delete;
    // src借用主机输入，n仍是元素数；函数只复制，不接管src，也不改主机输入。
    void upload(const T *src, size_t n) {
        // 只有元素数非零才分配/复制；零长度路径不访问空地址，下一行是条件成立时的动作。
        if (n)
            // 把主机src复制到设备p；方向HostToDevice不能颠倒，复制失败由check报告。
            check(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    // dst借用调用者准备的主机输出；同步复制返回后主机才能读取本次结果。
    void download(T *dst, size_t n) {
        // 只有元素数非零才分配/复制；零长度路径不访问空地址，下一行是条件成立时的动作。
        if (n)
            // 把设备p复制回主机dst；此处元素数变字节，输出数组必须容纳n项。
            check(cudaMemcpy(dst, p, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
};
// 把相关字段/资源管理动作组织在同一类型中，字段语义见紧接的逐行说明；这里不分配某一算子的输入。
struct Event {
    // 事件句柄由运行时管理，表示设备流中的时间/完成位置，不是用来保存计算结果的数组。
    cudaEvent_t e;
    // 构造一个设备事件；对象负责句柄生命周期，采样外创建，不把创建成本放进事件区间。
    Event() {
        // 申请事件句柄并写入e；&e是输出地址，失败不能继续记录不存在的事件。
        check(cudaEventCreate(&e));
    }
    // 事件对象离开作用域时归还句柄，避免多次调用把事件资源一直留着。
    ~Event() {
        // 释放事件本身；不会替代对算子输出的数值检查。
        cudaEventDestroy(e);
    }
};
// f 只提交已分配设备数据上的完整算子。默认流串行；每次 sample 含一次完整算子，
// 不含分配、主机传输；多 kernel 的启动间隙也在事件区间内。调用方不得并发改同一输出。
// 函数领读：measure。
// 参数/结果/并发：参数f是完整算子动作，warmup/iters是次数，samples接收主机毫秒；借用所有输入，默认流串行，不允许并发改同一输出。
template <class F> void measure(F f, int warmup, int iters, float *samples) {
    // 预热不能为负、至少采一次且输出指针要存在；先校验，避免未写时间或写空地址。
    if (warmup < 0 || iters < 1 || !samples)
        // 参数不满足采样约定时直接报错，不伪造0毫秒或悄悄改采样次数。
        throw std::invalid_argument("invalid timing arguments");
    // 先提交warmup次相同完整算子；此阶段不计入最终样本，减少首次装载/初始化影响。
    for (int i = 0; i < warmup; ++i) {
        // 立即调用借来的完整算子动作；它可提交一个或多个设备启动，不能只测其中一个助手。
        f();
        // 检查刚刚提交的启动是否出错；这不是等待完成，执行期错误还会在后续同步处暴露。
        check(cudaGetLastError());
    }
    // 先等预热任务结束，再开始正式采样；否则预热尾部可能混入测量区间。
    check(cudaDeviceSynchronize());
    // 准备起止两事件，反复重用它们记录各次完整算子的设备区间。
    Event start, stop;
    // 每次循环记录一个原始时间，不只保留最快值；统计中位数留给Python处理。
    for (int i = 0; i < iters; ++i) {
        // 在默认设备流排入开始标记；后续算子按同一流顺序执行。
        check(cudaEventRecord(start.e));
        // 立即调用借来的完整算子动作；它可提交一个或多个设备启动，不能只测其中一个助手。
        f();
        // 检查刚刚提交的启动是否出错；这不是等待完成，执行期错误还会在后续同步处暴露。
        check(cudaGetLastError());
        // 算子提交后排入停止标记；多个启动及提交间隙都处在这两个标记之间。
        check(cudaEventRecord(stop.e));
        // 主机等到停止事件真正完成；未等完就读时间或输出，会把异步提交误当已算完。
        check(cudaEventSynchronize(stop.e));
        // 把本次设备毫秒写samples[i]；samples+i是主机数组第i项地址，不是设备矩阵偏移。
        check(cudaEventElapsedTime(samples + i, start.e, stop.e));
    }
}
// __device__ 只能在设备端调用；模板布尔值让编译器分别生成求和/最大值版本。
// __shfl_down_sync 在完整线程束（Warp，32线程）中交换寄存器，所有32线程必须参与。
// 函数领读：warp_reduce。
// 参数/结果/并发：每线程输入一个v，返回本线程合并状态；只保证lane0为完整组统计。当前调用点要求全32lane参加，不传设备数组所有权。
template <bool Max = false> __device__ float warp_reduce(float v) {
    // 实际线程束（Warp，32线程执行组）按16、8、4、2、1五个距离合并；不是8线程教学模型。
    for (int s = 16; s; s /= 2) {
        // 32个参与线程从右侧相距s的lane取旧v到本线程w；完整掩码要求本组都按约定参加。
        float w = __shfl_down_sync(0xffffffffu, v, s);
        // 编译期参数Max选择最大值或求和；每线程只改自己的v，最终只有lane0保证包含完整组结果。
        v = Max ? fmaxf(v, w) : v + w;
    }
    // 把本线程当前私有v交回调用者；不能把所有lane返回的值都当完整组和再相加。
    return v;
}
// 输入：每线程一个局部统计量；输出：整个线程块相同的统计量。
// scratch 至少32个 float，所有线程必须调用；末尾屏障防止下一次规约覆盖未读结果。
// 函数领读：block_reduce。
// 参数/结果/并发：每线程输入局部v，scratch借用至少32个共享槽；返回所有线程相同的块统计，256线程必须一致调用并经过块屏障。
template <bool Max = false> __device__ float block_reduce(float v, float *scratch) {
    // 取余得到组内座位lane=0..31，整除得到组号wid=0..7；它们与输入下标是不同编号。
    int lane = threadIdx.x % 32, wid = threadIdx.x / 32;
    // 每组先在寄存器间合并局部统计，减少交给共享区的数据；不是此刻已经完成全块合并。
    v = warp_reduce<Max>(v);
    // 每组只让lane0交出完整组统计；其余线程继续参加后面的块屏障。
    if (lane == 0)
        // 把本组唯一的小计写共享槽wid；256线程形成8个组，因此有效组槽是0..7。
        scratch[wid] = v;
    // 全块等8组统计写齐，下一段才可读取别组的小计。
    __syncthreads();
    // 第0组低8个lane读8份组统计，其余lane读操作中性值；最大值用负无穷，求和用0。
    float total = (threadIdx.x < blockDim.x / 32) ? scratch[lane] : (Max ? -INFINITY : 0.f);
    // 只有第0线程束（Warp，32线程执行组）合并8组统计；其他组仍参加广播所需屏障。
    if (wid == 0)
        // 把8份统计及24个中性值合成全块结果，完整结果仍只保证在第0组lane0。
        total = warp_reduce<Max>(total);
    // 只让整块线程0发布最终结果，避免不同线程重复写同一位置。
    if (threadIdx.x == 0)
        // 把全块统计放入约定广播槽31；它不是第31组，当前配置只有8组。
        scratch[31] = total;
    // 全块等线程0发布广播结果，下一段每线程再读取。
    __syncthreads();
    // 在前一道屏障后，各线程把广播值读到自己的局部变量，供后续逐列计算。
    total = scratch[31];
    // 等每线程把广播值取到私有变量后，才允许调用者复用这份共享区。
    __syncthreads();
    // 返回每个线程均已取得的同一全块统计；返回前的读完屏障保护scratch可安全复用。
    return total;
}
// Online Softmax（在线归一化指数函数）的空状态是单位元，先判断 d，
// 避免空线程合并时出现 exp(-inf - -inf) 的 NaN（Not a Number，非数值）。
// 把相关字段/资源管理动作组织在同一类型中，字段语义见紧接的逐行说明；这里不分配某一算子的输入。
struct State {
    // m保存最大值，d保存减去该m后的指数和；这两个数必须作为同一尺度的状态一起更新。
    float m, d;
};
// 函数领读：merge。
// 参数/结果/并发：输入两份按值State，返回共同最大值尺度的新State；只改当前线程副本，无共享写入、无块同步。
__device__ inline State merge(State a, State b) {
    // d为0代表A段为空，不能计算负无穷减负无穷；先处理这个单位元。
    if (a.d == 0)
        // A为空时直接采用B的完整状态，避免给不存在的元素增加指数贡献。
        return b;
    // 对称检查B段是否为空；小于256列时大量线程确实会产生这种合法空状态。
    if (b.d == 0)
        // 交回本线程已有State；在merge的空段路径不新增贡献，在交换结束路径只交当前局部结果。
        return a;
    // 两个非空段统一到较大最大值m；旧分母不能不换尺度直接相加。
    float m = fmaxf(a.m, b.m);
    // 花括号构造新State：保留共同m，两段d各乘基准修正再相加；不会修改借来的其他线程状态。
    return {m, a.d * expf(a.m - m) + b.d * expf(b.m - m)};
}
// 函数领读：warp_state。
// 参数/结果/并发：每lane输入在线State，返回组内合并后的本lane状态；lane0才完整，全32lane共同参加交换。
__device__ inline State warp_state(State a) {
    // 实际线程束（Warp，32线程执行组）按16、8、4、2、1五个距离合并；不是8线程教学模型。
    for (int s = 16; s; s /= 2) {
        // 同一距离分别交换右邻状态的m/d，先取齐旧字段再合并，避免新m与旧d错配。
        State b{__shfl_down_sync(0xffffffffu, a.m, s), __shfl_down_sync(0xffffffffu, a.d, s)};
        // 只合并组内确有右邻的位置；越过lane31的交换返回值不能当成真实相邻段。
        if (int(threadIdx.x % 32) + s < 32)
            // 把本线程现有区间与右邻区间换到共同最大值尺度，更新本线程的State副本。
            a = merge(a, b);
    }
    // 交回本线程已有State；在merge的空段路径不新增贡献，在交换结束路径只交当前局部结果。
    return a;
}
// 函数领读：block_state。
// 参数/结果/并发：借用共享State数组，输入各线程局部State，返回全线程一致行状态；调用者全块必须一致到达，不接管scratch。
__device__ inline State block_state(State a, State *scratch) {
    // 取余得到组内座位lane=0..31，整除得到组号wid=0..7；它们与输入下标是不同编号。
    int lane = threadIdx.x % 32, wid = threadIdx.x / 32;
    // 每组先得到自己的在线状态；lane0才持有完整组统计。
    a = warp_state(a);
    // 选组内lane0作为唯一标量写入者；其余lane只处理自己的通道，不重复争写同一标量。
    if (!lane)
        // 把本组在线State写共享槽；m/d一起写，不能只交一个分母。
        scratch[wid] = a;
    // 全块等8组统计写齐，下一段才可读取别组的小计。
    __syncthreads();
    // 低8lane读取真实组State，其余lane为空State；不是人为加入分数为0的新元素。
    a = threadIdx.x < blockDim.x / 32 ? scratch[lane] : State{-INFINITY, 0};
    // !wid选第0线程束（Warp，32线程执行组），由它合并跨组State。
    if (!wid)
        // 每组先得到自己的在线状态；lane0才持有完整组统计。
        a = warp_state(a);
    // 仅块内线程0发布共享最终值；其他线程仍需参加后面的广播屏障。
    if (!threadIdx.x)
        // 用共享槽31广播完整在线状态，保留最大值与分母配对。
        scratch[31] = a;
    // 全块等线程0发布广播结果，下一段每线程再读取。
    __syncthreads();
    // 各线程读取同一全行State到私有a；后续算概率时无需反复读共享槽。
    a = scratch[31];
    // 等每线程把广播值取到私有变量后，才允许调用者复用这份共享区。
    __syncthreads();
    // 交回本线程已有State；在merge的空段路径不新增贡献，在交换结束路径只交当前局部结果。
    return a;
}
} // namespace lab
