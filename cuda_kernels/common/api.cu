// 阅读位置：common/api.cu
// 职责与领读：Python到设备的主机桥：参数检查 -> 独占显存分配 -> 上传 -> 真实版本分发 -> 事件采样 -> 下载 -> 析构清理。
// 本次只展开原有语句并加注释，不新增调参、精度路线或性能机制。
// 资源约定：设备输入/输出只借用，分配与释放由common/api.cu管理；共享数据只在本块存活。
// 职责：Python ctypes与设备版本之间的C ABI（Application Binary Interface，应用二进制接口）。
// 每次调用独占分配/释放显存，上传输入 -> 预热 -> 事件采样 -> 下载 -> 释放。
// ABI返回0成功/1失败，异常不会越过C边界；所有输出仅在成功时有效；默认流，不支持并发调用。
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include "core.cuh"
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include "launch.h"
// 引入cuBLAS（CUDA Basic Linear Algebra Subprograms，CUDA基础线性代数子程序）接口，仅供库对照与句柄管理。
#include <cublas_v2.h>
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include <climits>
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include <sstream>
// 引入lab命名空间的独占设备数组类型，后续写Buffer不用重复前缀；不创建任何数组。
using lab::Buffer;
// 匿名命名空间把当前文件的内部助手限制在本编译单元，不向别的版本暴露同名kernel。
namespace {
// 函数领读：protect。
// 参数/结果/并发：error/cap是借用主机错误缓冲，f在本次调用立即执行；返回0成功/1失败，C++异常不越过C边界。
template <class F> int protect(char *error, int cap, F f) {
    // 先执行正常动作；后面catch统一转换异常，已构造局部资源在异常展开时自动清理。
    try {
        // 只有错误文本缓冲存在且容量非零才写，避免报告错误时又访问空地址。
        if (error && cap > 0)
            // 成功路径先把错误字符串置为空，防止上一次调用文本残留。
            error[0] = 0;
        // 立即执行传入的主机操作动作；若分配/启动/同步抛错，下面catch统一转成C返回码。
        f();
        // C接口用0表示本次动作成功，结果数组才可作为有效输出读取。
        return 0;
    // 用只读引用接住C++异常，不复制异常对象；先展开局部资源，再写错误文本。
    } catch (const std::exception &e) {
        // 只有错误文本缓冲存在且容量非零才写，避免报告错误时又访问空地址。
        if (error && cap > 0) {
            // 最多写容量减1个字符，给结尾0留空间；不会让错误信息溢出调用者数组。
            std::strncpy(error, e.what(), cap - 1);
            // 即使错误文本被截断，也显式补字符串终止符，Python才能安全解码。
            error[cap - 1] = 0;
        }
        // C接口以1报告失败，异常不跨语言边界；这时不使用可能未完成的输出。
        return 1;
    }
}
// 函数领读：require。
// 参数/结果/并发：ok为当前约束结果、why为只读错误文字；失败抛主机异常，不静默替换参数。
void require(bool ok, const char *why) {
    // 不满足约定则进入报错，不悄悄修改实验参数或替换另一个版本。
    if (!ok)
        // 携带当前检查的具体失败原因抛错，由最外层protect捕获。
        throw std::invalid_argument(why);
}
// 本实验的索引采用int，显式限制总元素数避免先溢出再分配。
// 函数领读：count。
// 参数/结果/并发：输入多维正边长列表，返回合法总元素数；逐项检查int索引上限，不分配矩阵。
size_t count(std::initializer_list<int> dims) {
    // 逐维相乘前将元素数初值设为1；size_t用于容量，不能先用int溢出再分配。
    size_t n = 1;
    // C++范围循环逐个取维度，d是本轮边长，不是设备通道号或数组数据。
    for (int d : dims) {
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(d > 0, "dimensions must be positive");
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(n <= size_t(INT_MAX) / d, "shape exceeds int index limit");
        // 确认维度和乘积范围合法后，再把当前维度计入总元素数。
        n *= d;
    }
    // 返回合法形状的总元素数，后续Buffer用它乘元素大小申请显存。
    return n;
}
// 函数指针数组：void(*)表示“指向返回void的函数”。数组下标就是验证过的版本号。
// 注册的是实际启动函数，避免只有文档/文件却未接入主路径。
// using给函数指针类型取短名；void(*)表示指向返回void的启动函数，不执行计算也不创建数组。
using Reduce = void (*)(const float *, float *, int, int);
// 将版本编号映射到真实启动函数；表元素只存函数地址，保持接口与版本实验一致。
Reduce reducers[] = {reduce_0, reduce_1, reduce_2, reduce_3,
                     reduce_4, reduce_5, reduce_6, reduce_7};
// using给函数指针类型取短名；void(*)表示指向返回void的启动函数，不执行计算也不创建数组。
using Gemm = void (*)(const float *, const float *, const float *, float *, int, int, int,
                      float, float);
// 将版本编号映射到真实启动函数；表元素只存函数地址，保持接口与版本实验一致。
Gemm gemms[] = {gemm_0, gemm_1, gemm_2, gemm_3, gemm_4, gemm_5, gemm_6, gemm_7};
// using给函数指针类型取短名；void(*)表示指向返回void的启动函数，不执行计算也不创建数组。
using Soft = void (*)(const float *, float *, int, int, float);
// 将版本编号映射到真实启动函数；表元素只存函数地址，保持接口与版本实验一致。
Soft softs[] = {softmax_0, softmax_1, softmax_2, softmax_3, softmax_4};
// 将版本编号映射到真实启动函数；表元素只存函数地址，保持接口与版本实验一致。
Soft onlines[] = {online_0, online_1, online_2, online_3, online_4};
// using给函数指针类型取短名；void(*)表示指向返回void的启动函数，不执行计算也不创建数组。
using Fusion = void (*)(const float *, const float *, const float *, float *, float *, int, int,
                        float, unsigned);
// 将版本编号映射到真实启动函数；表元素只存函数地址，保持接口与版本实验一致。
Fusion fusions[] = {fusion_0, fusion_1, fusion_2, fusion_3,
                    fusion_4, fusion_5, fusion_6, fusion_7};
// using给函数指针类型取短名；void(*)表示指向返回void的启动函数，不执行计算也不创建数组。
using Attention = void (*)(const float *, const float *, const float *, float *, float *,
                           float *, int, int, int, int, bool);
// 将版本编号映射到真实启动函数；表元素只存函数地址，保持接口与版本实验一致。
Attention attentions[] = {attention_0, attention_1, attention_2};
// 把相关字段/资源管理动作组织在同一类型中，字段语义见紧接的逐行说明；这里不分配某一算子的输入。
struct Blas {
    // 库句柄初始为空，只有选择库对照时才创建；这不是矩阵指针。
    cublasHandle_t h = nullptr;
    // 按是否需要cuBLAS对照控制句柄创建，不让所有自写版本都支付库初始化动作。
    explicit Blas(bool create) {
        // 只有版本8的库对照走创建/数学模式设置，其他版本保持空句柄。
        if (create) {
            // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
            require(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS, "cublasCreate failed");
            // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
            require(cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH) == CUBLAS_STATUS_SUCCESS,
                    "cublas math mode failed");
        }
    }
    // 离开本次调用时销毁已创建的库上下文，生命周期不跨测试案例。
    ~Blas() {
        // 仅实际创建过库句柄才销毁，普通手写版本不调用销毁空句柄。
        if (h)
            // 释放库上下文；句柄创建/销毁都在事件采样区间外。
            cublasDestroy(h);
    }
};
} // namespace
// 函数领读：gemm_blas。
// 参数/结果/并发：借用现成库句柄及设备A/B/C0/Y；行主序换解释后调用库，beta贡献另加，当前函数不创建句柄或分配矩阵。
void gemm_blas(cublasHandle_t, const float *, const float *, const float *, float *, int, int,
               int, float, float);
// 导出稳定的C函数符号名供ctypes查找；数学计算仍由下方C++代码和设备启动完成。
extern "C" {
// 函数领读：lab_info。
// 参数/结果/并发：查询设备0属性到主机文本；out容量由capacity给出，失败同样返回可读文本。
int lab_info(char *out, int capacity) {
    // 设备资料查询也走同一异常边界，失败时把原因写到这份主机文本缓冲。
    return protect(out, capacity, [&] {
        // 创建并值初始化设备属性结构，后面由运行时写入实际设备资料。
        cudaDeviceProp p{};
        // 查询设备0属性到主机结构p；这里记录设备信息，不更改设备配置。
        lab::check(cudaGetDeviceProperties(&p, 0));
        // 分别准备运行时与驱动API版本输出，两者不是同一组件。
        int runtime = 0, driver = 0;
        // 记录实际运行时API版本，供结果复现；不等于重新安装工具包。
        lab::check(cudaRuntimeGetVersion(&runtime));
        // 记录当前驱动支持的API版本，不把它当编译器版本。
        lab::check(cudaDriverGetVersion(&driver));
        // 创建主机文本流拼接设备记录，方便Python按JSON（JavaScript Object Notation，结构化文本）读取。
        std::ostringstream s;
        // 按字段拼接查询到的实际设备属性；这里记录环境事实，不推断算法性能。
        s << "{\"device\":\"" << p.name << "\",\"cc\":\"" << p.major << p.minor
          // 接续上一条文本流表达式补充环境字段，不是新的设备运算。
          << "\",\"sms\":" << p.multiProcessorCount
          // 接续上一条文本流表达式补充环境字段，不是新的设备运算。
          << ",\"shared_per_block\":" << p.sharedMemPerBlock << ",\"runtime\":" << runtime
          // 接续上一条文本流表达式补充环境字段，不是新的设备运算。
          << ",\"driver_api\":" << driver << "}";
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(capacity > int(s.str().size()), "info buffer too small");
        // 前面确认容量够后复制完整属性文本；out是主机输出，不是设备显存。
        std::strcpy(out, s.str().c_str());
    });
}
// 函数领读：lab_reduce。
// 参数/结果/并发：主机x有n项、result容纳1项；负责空集/多轮块和、分配/上传/采样/下载，返回0或1。
int lab_reduce(int version, const float *x, int n, float *result, int warmup, int iters,
               float *ms, char *error, int cap) {
    // 进入统一错误边界；[&]立即借用本调用参数，在内部完成设备操作后返回0/1状态。
    return protect(error, cap, [&] {
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(version >= 0 && version < 8, "invalid reduce version");
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(n >= 0 && n <= INT_MAX - 1024, "invalid reduce size");
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(result && (n == 0 || x), "null reduce pointer");
        // 空集和定义为0，不启动零大小网格；以一次memset的设备事件时间记录此路径。
        // 在采样区间之外创建这些独占设备数组，括号是元素数；局部对象析构时释放，设备函数只借用地址。
        Buffer<float> input(std::max(n, 1)), a(std::max(n / 256 + 1, 1)),
            b(std::max(n / 256 + 1, 1));
        // 把n项主机输入复制到独立设备input，不改调用者x；n=0时不读空输入。
        input.upload(x, n);
        // 用当前剩余长度重新计算块数：早期每块256、双项每块512、向量版最多64块；每轮都会重算。
        auto blocks = [&](int size) {
            // 向量版每块256线程×4项作为容量起点，并把网格上限固定64；循环负责继续覆盖大输入。
            return version == 7 ? std::min(lab::ceil_div(size, 1024), 64)
                                // 其他版分别按单项/双项容量向上分块，不能只改设备装载而忘记主机网格。
                                : lab::ceil_div(size, version < 3 ? 256 : 512);
        };
        // 记住最后结果实际位于哪一份设备部分和，后面a/b会交替，不能总下载a[0]。
        float *final = a.p;
        // 输入与工作区已分配好，现在测完整动作；下面匿名函数每次都会从原输入重新开始。
        lab::measure(
            // 匿名动作借用当前Buffer和参数，并在当前调用期间立即执行；不会把引用保存到对象销毁之后。
            [&] {
                // 空规约定义为0，用单独清零路径处理，不提交0块网格。
                if (n == 0) {
                    // 在默认流把结果一项清零，事件记录这个空集处理动作的设备区间。
                    lab::check(cudaMemsetAsync(a.p, 0, sizeof(float)));
                    // 空输入结果位置确定为a首项，后面下载同一个已清零地址。
                    final = a.p;
                    // 结束当前空输入测量动作，不进入需要真实数据的多轮规约。
                    return;
                }
                // 每次预热/采样都从原设备输入读起，避免上次部分和被当新请求输入。
                const float *src = input.p;
                // 本轮先写a，后续在a/b独立数组间交替，防止覆盖仍在读的源数据。
                float *dst = a.p;
                // 记录当前待规约项数；它在每轮变成块数，最终应缩到1。
                int remaining = n;
                // 即使n=1也执行一轮把输入复制成规范输出，结束条件在本轮合并后检查。
                do {
                    // 按这一轮长度选网格；第一轮输入长度与后续部分和长度不同。
                    int grid = blocks(remaining);
                    // 函数指针表选择本版真实启动函数，不是只根据目录名假定已经接入。
                    reducers[version](src, dst, remaining, grid);
                    // 立即检查刚提交的设备启动错误，随后同流操作保持顺序；这行不是等待设备完成。
                    lab::check(cudaGetLastError());
                    // 每个块产一项，因此本轮grid就是下一轮待处理长度。
                    remaining = grid;
                    // 本轮输出地址成为当前最终候选；若只有一项就下载这里。
                    final = dst;
                    // 下一轮从刚写出的部分和读取，而不是重新读原输入。
                    src = dst;
                    // 切换到另一独立部分和数组，不在尚未读完的源区原地写结果。
                    dst = dst == a.p ? b.p : a.p;
                // 只要还有多个块和就继续合并，防止把第一个块的小计错当全局总和。
                } while (remaining > 1);
            },
            // 把预热次数、采样次数与主机时间数组传给measure；输出ms不包含此前分配/上传。
            warmup, iters, ms);
        // 仅下载最后一个有效结果，复制方向是设备到主机；此处返回后主机才读到完成值。
        lab::check(cudaMemcpy(result, final, sizeof(float), cudaMemcpyDeviceToHost));
    });
}
// 函数领读：lab_gemm。
// 参数/结果/并发：主机A/B/C0按M/K/N给出，out容纳M×N；保持alpha/beta定义，8个自写版和1个库版统一输入。
int lab_gemm(int version, const float *a, const float *b, const float *c, float *out, int M,
             int N, int K, float alpha, float beta, int warmup, int iters, float *ms,
             char *error, int cap) {
    // 进入统一错误边界；[&]立即借用本调用参数，在内部完成设备操作后返回0/1状态。
    return protect(error, cap, [&] {
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(version >= 0 && version <= 8, "invalid gemm version");
        // 按各输入/输出真实形状计算元素数量并检查索引范围；Q与K/V的序列长度可能不同。
        size_t na = count({M, K}), nb = count({K, N}), nc = count({M, N});
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(a && b && c && out, "null gemm pointer");
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(std::isfinite(alpha) && std::isfinite(beta), "nonfinite gemm scale");
        // 在采样区间之外创建这些独占设备数组，括号是元素数；局部对象析构时释放，设备函数只借用地址。
        Buffer<float> A(na), B(nb), C(nc), Y(nc);
        // 把主机a的na项复制到独立设备A，不接管或修改原主机数组。
        A.upload(a, na);
        // 把主机b的nb项复制到独立设备B，不接管或修改原主机数组。
        B.upload(b, nb);
        // 把主机c的nc项复制到独立设备C，不接管或修改原主机数组。
        C.upload(c, nc);
        // 只有成熟库对照创建库句柄，生命周期覆盖全部预热和采样，创建成本不混进设备事件。
        Blas handle(version == 8);
        // 输入与工作区已分配好，现在测完整动作；下面匿名函数每次都会从原输入重新开始。
        lab::measure(
            // 匿名动作借用当前Buffer和参数，并在当前调用期间立即执行；不会把引用保存到对象销毁之后。
            [&] {
                // 版本8走独立成熟库实现，其他索引才进入8个自写矩阵版本的函数表。
                if (version == 8)
                    // 借用设备A/B/C0/Y与本地句柄，保持alpha/beta语义；不在动作里重新分配。
                    gemm_blas(handle.h, A.p, B.p, C.p, Y.p, M, N, K, alpha, beta);
                else
                    // 按版本选择真实矩阵启动，所有自写版接收相同设备输入和形状。
                    gemms[version](A.p, B.p, C.p, Y.p, M, N, K, alpha, beta);
            },
            // 把预热次数、采样次数与主机时间数组传给measure；输出ms不包含此前分配/上传。
            warmup, iters, ms);
        // 同步把设备Y的nc项写回调用者out，完整输出才能与参考逐项比较。
        Y.download(out, nc);
    });
}
// 函数领读：lab_softmax。
// 参数/结果/并发：online与version选路线，x/out均rows×n，scale先乘输入；缓存容量启动前检查，返回码说明结果是否有效。
int lab_softmax(int online, int version, const float *x, float *out, int rows, int n,
                float scale, int warmup, int iters, float *ms, char *error, int cap) {
    // 进入统一错误边界；[&]立即借用本调用参数，在内部完成设备操作后返回0/1状态。
    return protect(error, cap, [&] {
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require((online == 0 || online == 1) && version >= 0 && version < 5,
                "invalid softmax family/version");
        // 先计算正维度矩阵总元素数，非法空矩阵或int范围溢出在设备访问前拒绝。
        size_t size = count({rows, n});
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(x && out, "null softmax pointer");
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(std::isfinite(scale), "scale must be finite");
        // 仅在线寄存器缓存V3有固定32槽×256线程的8192列上限。
        if (online && version == 3)
            // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
            require(n <= 8192, "online V3 requires n<=8192");
        // 稳定共享缓存V4也限制整行缓存容量，超限明确拒绝，不偷偷切别的算法。
        if (!online && version == 4)
            // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
            require(n <= 8192, "softmax V4 requires n<=8192 (shared-memory budget)");
        // 在采样区间之外创建这些独占设备数组，括号是元素数；局部对象析构时释放，设备函数只借用地址。
        Buffer<float> X(size), Y(size);
        // 把主机x的size项复制到独立设备X，不接管或修改原主机数组。
        X.upload(x, size);
        // 输入与工作区已分配好，现在测完整动作；下面匿名函数每次都会从原输入重新开始。
        lab::measure(
            // 这个立即调用的主机动作只负责分发本次完整设备计算；借用现有Buffer，内部不重新安装或加载数据。
            [&] { (online ? onlines[version] : softs[version])(X.p, Y.p, rows, n, scale); },
            // 把预热次数、采样次数与主机时间数组传给measure；输出ms不包含此前分配/上传。
            warmup, iters, ms);
        // 同步把设备Y的size项写回调用者out，完整输出才能与参考逐项比较。
        Y.download(out, size);
    });
}
// 函数领读：lab_fusion。
// 参数/结果/并发：x/out是rows×n，w/b每列参数；p随实验对表示丢弃率或缩放，seed固定本地掩码，work由这里持有。
int lab_fusion(int version, const float *x, const float *w, const float *b, float *out,
               int rows, int n, float p, unsigned seed, int warmup, int iters, float *ms,
               char *error, int cap) {
    // 进入统一错误边界；[&]立即借用本调用参数，在内部完成设备操作后返回0/1状态。
    return protect(error, cap, [&] {
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(version >= 0 && version < 8, "invalid fusion version");
        // 先计算正维度矩阵总元素数，非法空矩阵或int范围溢出在设备访问前拒绝。
        size_t size = count({rows, n});
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(x && w && b && out, "null fusion pointer");
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(std::isfinite(p), "invalid fusion parameter");
        // 只有层归一化加丢弃这一对把p解释为丢弃概率；缩放对的p允许负数或0。
        if (version == 4 || version == 5)
            // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
            require(p >= 0 && p < 1, "dropout probability outside [0,1)");
        // 在采样区间之外创建这些独占设备数组，括号是元素数；局部对象析构时释放，设备函数只借用地址。
        Buffer<float> X(size), W(n), B(n), Y(size), work(size);
        // 把主机x的size项复制到独立设备X，不接管或修改原主机数组。
        X.upload(x, size);
        // 把主机w的n项复制到独立设备W，不接管或修改原主机数组。
        W.upload(w, n);
        // 把主机b的n项复制到独立设备B，不接管或修改原主机数组。
        B.upload(b, n);
        // 把已有设备数据上的完整算子动作送入事件采样，分配/上传在此前完成；匿名函数只借用当前调用对象。
        lab::measure([&] { fusions[version](X.p, W.p, B.p, Y.p, work.p, rows, n, p, seed); },
                     // 把预热次数、采样次数与主机时间数组传给measure；输出ms不包含此前分配/上传。
                     warmup, iters, ms);
        // 同步把设备Y的size项写回调用者out，完整输出才能与参考逐项比较。
        Y.download(out, size);
    });
}
// 函数领读：lab_attention。
// 参数/结果/并发：主机Q[BH,S,D]、K/V[BH,T,D]，out与Q同形，lse每查询一项；D≤128且因果规则左上对齐。
int lab_attention(int version, const float *q, const float *k, const float *v, float *out,
                  float *lse, int BH, int S, int T, int D, int causal, int warmup, int iters,
                  float *ms, char *error, int cap) {
    // 进入统一错误边界；[&]立即借用本调用参数，在内部完成设备操作后返回0/1状态。
    return protect(error, cap, [&] {
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(version >= 0 && version < 3, "invalid attention version");
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(D <= 128, "attention requires D<=128");
        // 按各输入/输出真实形状计算元素数量并检查索引范围；Q与K/V的序列长度可能不同。
        size_t nq = count({BH, S, D}), nk = count({BH, T, D}), rows = count({BH, S});
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(causal == 0 || causal == 1, "invalid causal flag");
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(q && k && v && out && lse, "null attention pointer");
        // 依据本路径工作区语义选容量：物化表用两张关系矩阵，其他路径保留对应状态/分段统计空间。
        size_t temp = version == 0 ? count({BH, S, T}) * 2 : rows * 2;
        // 在采样区间之外创建这些独占设备数组，括号是元素数；局部对象析构时释放，设备函数只借用地址。
        Buffer<float> Q(nq), K(nk), V(nk), O(nq), L(rows), work(temp);
        // 把主机q的nq项复制到独立设备Q，不接管或修改原主机数组。
        Q.upload(q, nq);
        // 把主机k的nk项复制到独立设备K，不接管或修改原主机数组。
        K.upload(k, nk);
        // 把主机v的nk项复制到独立设备V，不接管或修改原主机数组。
        V.upload(v, nk);
        // 输入与工作区已分配好，现在测完整动作；下面匿名函数每次都会从原输入重新开始。
        lab::measure(
            // 这个立即调用的主机动作只负责分发本次完整设备计算；借用现有Buffer，内部不重新安装或加载数据。
            [&] { attentions[version](Q.p, K.p, V.p, O.p, L.p, work.p, BH, S, T, D, causal); },
            // 把预热次数、采样次数与主机时间数组传给measure；输出ms不包含此前分配/上传。
            warmup, iters, ms);
        // 同步把设备O的nq项写回调用者out，完整输出才能与参考逐项比较。
        O.download(out, nq);
        // 同步把设备L的rows项写回调用者lse，完整输出才能与参考逐项比较。
        L.download(lse, rows);
    });
}
// 函数领读：lab_backward。
// 参数/结果/并发：输入同次前向Q/K/V/O/LSE及go，输出dQ/dK/dV；所有指针为借用主机连续数组，资源不跨调用保留。
int lab_backward(const float *q, const float *k, const float *v, const float *go,
                 const float *o, const float *lse, float *dq, float *dk, float *dv, int BH,
                 int S, int T, int D, int causal, int warmup, int iters, float *ms, char *error,
                 int cap) {
    // 进入统一错误边界；[&]立即借用本调用参数，在内部完成设备操作后返回0/1状态。
    return protect(error, cap, [&] {
        // 按各输入/输出真实形状计算元素数量并检查索引范围；Q与K/V的序列长度可能不同。
        size_t nq = count({BH, S, D}), nk = count({BH, T, D}), rows = count({BH, S});
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(D <= 128, "backward requires D<=128");
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(q && k && v && go && o && lse && dq && dk && dv, "null backward pointer");
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(causal == 0 || causal == 1, "invalid causal flag");
        // 在采样区间之外创建这些独占设备数组，括号是元素数；局部对象析构时释放，设备函数只借用地址。
        Buffer<float> Q(nq), K(nk), V(nk), G(nq), O(nq), L(rows), DQ(nq), DK(nk), DV(nk);
        // 把主机q的nq项复制到独立设备Q，不接管或修改原主机数组。
        Q.upload(q, nq);
        // 把主机k的nk项复制到独立设备K，不接管或修改原主机数组。
        K.upload(k, nk);
        // 把主机v的nk项复制到独立设备V，不接管或修改原主机数组。
        V.upload(v, nk);
        // 把主机go的nq项复制到独立设备G，不接管或修改原主机数组。
        G.upload(go, nq);
        // 把主机o的nq项复制到独立设备O，不接管或修改原主机数组。
        O.upload(o, nq);
        // 把主机lse的rows项复制到独立设备L，不接管或修改原主机数组。
        L.upload(lse, rows);
        // 输入与工作区已分配好，现在测完整动作；下面匿名函数每次都会从原输入重新开始。
        lab::measure(
            // 匿名动作借用当前Buffer和参数，并在当前调用期间立即执行；不会把引用保存到对象销毁之后。
            [&] {
                // 提交同次前向输入与O/LSE对应的反向阶段，dQ/dK/dV独立输出，不能混用其他请求状态。
                backward_launch(Q.p, K.p, V.p, G.p, O.p, L.p, DQ.p, DK.p, DV.p, BH, S, T, D,
                                causal);
            },
            // 把预热次数、采样次数与主机时间数组传给measure；输出ms不包含此前分配/上传。
            warmup, iters, ms);
        // 同步把设备DQ的nq项写回调用者dq，完整输出才能与参考逐项比较。
        DQ.download(dq, nq);
        // 同步把设备DK的nk项写回调用者dk，完整输出才能与参考逐项比较。
        DK.download(dk, nk);
        // 同步把设备DV的nk项写回调用者dv，完整输出才能与参考逐项比较。
        DV.download(dv, nk);
    });
}
// 函数领读：lab_decode。
// 参数/结果/并发：Q[BH,D]单查询，K/V[BH,T,D]历史，splits决定分段；partial在设备暂存，最后下载完整O。
int lab_decode(const float *q, const float *k, const float *v, float *out, int BH, int T, int D,
               int splits, int warmup, int iters, float *ms, char *error, int cap) {
    // 进入统一错误边界；[&]立即借用本调用参数，在内部完成设备操作后返回0/1状态。
    return protect(error, cap, [&] {
        // 按各输入/输出真实形状计算元素数量并检查索引范围；Q与K/V的序列长度可能不同。
        size_t nq = count({BH, D}), nk = count({BH, T, D});
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(D <= 128 && splits > 0 && splits <= 1024, "invalid decode D/splits");
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(q && k && v && out, "null decode pointer");
        // 依据本路径工作区语义选容量：物化表用两张关系矩阵，其他路径保留对应状态/分段统计空间。
        size_t temp = count({BH, splits, D + 2});
        // 在采样区间之外创建这些独占设备数组，括号是元素数；局部对象析构时释放，设备函数只借用地址。
        Buffer<float> Q(nq), K(nk), V(nk), O(nq), work(temp);
        // 把主机q的nq项复制到独立设备Q，不接管或修改原主机数组。
        Q.upload(q, nq);
        // 把主机k的nk项复制到独立设备K，不接管或修改原主机数组。
        K.upload(k, nk);
        // 把主机v的nk项复制到独立设备V，不接管或修改原主机数组。
        V.upload(v, nk);
        // 把已有设备数据上的完整算子动作送入事件采样，分配/上传在此前完成；匿名函数只借用当前调用对象。
        lab::measure([&] { decode_launch(Q.p, K.p, V.p, O.p, work.p, BH, T, D, splits); },
                     // 把预热次数、采样次数与主机时间数组传给measure；输出ms不包含此前分配/上传。
                     warmup, iters, ms);
        // 同步把设备O的nq项写回调用者out，完整输出才能与参考逐项比较。
        O.download(out, nq);
    });
}
// 函数领读：lab_paged。
// 参数/结果/并发：输入物理K/V页及整数table，先检查页号再上传；只实现寻址计算，不负责页分配/回收。
int lab_paged(const float *q, const float *k, const float *v, const int *table, float *out,
              int BH, int T, int D, int page_size, int physical_pages, int warmup, int iters,
              float *ms, char *error, int cap) {
    // 进入统一错误边界；[&]立即借用本调用参数，在内部完成设备操作后返回0/1状态。
    return protect(error, cap, [&] {
        // 按各输入/输出真实形状计算元素数量并检查索引范围；Q与K/V的序列长度可能不同。
        size_t nq = count({BH, D}), nk = count({physical_pages, page_size, D});
        // 额外检查逻辑历史形状为正且在int索引范围；即使K/V按物理页存，也不能接受空历史。
        count({BH, T, D});
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(D <= 128, "paged requires D<=128");
        // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
        require(q && k && v && table && out, "null paged pointer");
        // 页表形状为每头ceil(T/page_size)页；按这个真实条目数校验和上传。
        size_t nt = count({BH, lab::ceil_div(T, page_size)});
        // 逐项检查主机页表后才上传；检查合法页号不等于实现页分配/回收。
        for (size_t i = 0; i < nt; ++i)
            // 检查当前步骤的约束或库返回状态；配套英文消息说明失败项，失败由protect转换为调用错误。
            require(table[i] >= 0 && table[i] < physical_pages,
                    "page table entry out of range");
        // 在采样区间之外创建这些独占设备数组，括号是元素数；局部对象析构时释放，设备函数只借用地址。
        Buffer<float> Q(nq), K(nk), V(nk), O(nq);
        // 为32位整数页表单独分配设备数组，不能把它按float数据上传或计算字节数。
        Buffer<int> Table(nt);
        // 把主机q的nq项复制到独立设备Q，不接管或修改原主机数组。
        Q.upload(q, nq);
        // 把主机k的nk项复制到独立设备K，不接管或修改原主机数组。
        K.upload(k, nk);
        // 把主机v的nk项复制到独立设备V，不接管或修改原主机数组。
        V.upload(v, nk);
        // 把校验过的nt项32位整数页表复制到设备，不能使用浮点数组的元素解释。
        Table.upload(table, nt);
        // 把已有设备数据上的完整算子动作送入事件采样，分配/上传在此前完成；匿名函数只借用当前调用对象。
        lab::measure([&] { paged_launch(Q.p, K.p, V.p, Table.p, O.p, BH, T, D, page_size); },
                     // 把预热次数、采样次数与主机时间数组传给measure；输出ms不包含此前分配/上传。
                     warmup, iters, ms);
        // 同步把设备O的nq项写回调用者out，完整输出才能与参考逐项比较。
        O.download(out, nq);
    });
}
}
