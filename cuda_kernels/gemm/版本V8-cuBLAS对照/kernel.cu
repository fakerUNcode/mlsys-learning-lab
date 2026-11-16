// 阅读位置：gemm/版本V8-cuBLAS对照/kernel.cu
// 职责与领读：原文版本主线：4.1；本文件版本V8-cuBLAS对照。先看线程装载，再看本版计算/交接，最后看启动参数。
// 本次只展开原有语句并加注释，不新增调参、精度路线或性能机制。
// 资源约定：设备输入/输出只借用，分配与释放由common/api.cu管理；共享数据只在本块存活。
// 职责：cuBLAS（CUDA Basic Linear Algebra Subprograms，CUDA基础线性代数子程序）对照。
// 行主序A*B转成列主序B^T*A^T调用；句柄由api.cu持有，创建不计时。
// 引入项目/标准库声明以供编译；这一步不启动设备计算，也不分配本次输入数组。
#include "common/core.cuh"
// 引入cuBLAS（CUDA Basic Linear Algebra Subprograms，CUDA基础线性代数子程序）接口，仅供库对照与句柄管理。
#include <cublas_v2.h>
// 匿名命名空间把当前文件的内部助手限制在本编译单元，不向别的版本暴露同名kernel。
namespace {
// 函数领读：add_c。
// 参数/结果/并发：借用原始C0并加到本轮库结果Y，每线程唯一元素；count为真实总长度，beta非零才启动。
__global__ void add_c(const float *c, float *y, int count, float beta) {
    // 一维网格将每个线程映射到一个真实元素，后面边界条件保护尾块。
    int i = blockIdx.x * 256 + threadIdx.x;
    // 仅有原始C0/Y中真实元素的线程执行beta修正，不访问尾块无效索引。
    if (i < count)
        // 库已写alpha*A*B，此处加只读C0贡献；每轮都从同一C0开始，不累加上轮Y。
        y[i] += beta * c[i];
}
} // namespace
// 函数领读：gemm_blas。
// 参数/结果/并发：借用现成库句柄及设备A/B/C0/Y；行主序换解释后调用库，beta贡献另加，当前函数不创建句柄或分配矩阵。
void gemm_blas(cublasHandle_t handle, const float *a, const float *b, const float *c, float *y,
               int M, int N, int K, float alpha, float beta) {
    // 给库调用准备beta=0的主机标量，使Y先只含alpha*A*B，不读未初始化旧Y。
    float zero = 0;
    // 保存成熟库调用的状态而不忽略失败；实际矩阵操作位于下一行。
    auto status =
        // 用列主序解释B转置×A转置，交换N/M及A/B顺序得到行主序Y；标量参数传主机地址，矩阵参数仍是设备地址。
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, b, N, a, K, &zero, y, N);
    // 成熟库也要检查状态；失败不能当作一组可比较的正确输出。
    if (status != CUBLAS_STATUS_SUCCESS)
        // 把库失败状态转成异常，最终由C接口转换为Python能读的错误文本。
        throw std::runtime_error("cublasSgemm failed: " + std::to_string(status));
    // 独立C0输入可反复测量，不让beta在多次迭代里不断累加；有beta时此kernel也计时。
    // 只有需要原始C0贡献时才加第二个启动；这个启动也属于完整算子计时区间。
    if (beta != 0)
        // 按所声明网格异步启动add_c，设备指针只借用；这不是普通主机函数同步返回结果。
        add_c<<<lab::ceil_div(M * N, 256), 256>>>(c, y, M * N, beta);
}
