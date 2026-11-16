# 阅读位置：cuda_kernels/tests/lab.py
# 职责与领读：跨语言桥：把连续主机数组借给C ABI（Application Binary Interface，应用二进制接口）；不实现算子，不保留设备内存。
# 先从调用入口追完整输入输出，再读各助手；仅展开原语句并加注释，不改变数据、容差、随机种子或算法。
"""职责：把NumPy主机数组送到C ABI。调用本身含传输，ms仅记录设备算子区间。

不拥有持久设备状态；共享库每次调用分配/释放。数组必须连续float32（页表int32）。
"""

# 用Path可靠拼接当前仓库位置，不要求读者从任意目录猜相对路径。
from pathlib import Path
# 调用编译后的C符号并精确声明整数、浮点和指针参数；传地址不等于把Python对象移到设备。
import ctypes as C
# 提供NumPy（Python数值数组库）主机数组、64位参考与误差检查，设备算子仍由共享库执行。
import numpy as np

# 定义指向C float的主机指针类型，供连续32位浮点数组传地址；不在这里创建数组。
F = C.POINTER(C.c_float)
# 把C int类型取短名，用于版本、尺寸、开关；它不是本次输入长度值。
I = C.c_int
# C float标量类型，对齐接口中的scale/alpha/beta/p，而不是指针。
P = C.c_float
# C unsigned标量类型，对应固定掩码seed，避免有符号解释改变哈希规则。
U = C.c_uint
# 页表使用C int指针，不能用浮点指针解释同一整数数据。
IP = C.POINTER(C.c_int)
# 错误/属性文本使用C char指针，容量由额外参数说明，避免读取非终止文本。
S = C.POINTER(C.c_char)
# 逐入口登记C参数类型及顺序；末尾的预热/次数/毫秒/错误缓冲/容量由下面统一补上。
SIGNATURES = {
    # 规约：版本、输入float指针、长度、单项输出指针。
    "reduce": [I, F, I, F],
    # 矩阵：版本、A/B/C0/Y四指针、M/N/K、alpha/beta。
    "gemm": [I, F, F, F, F, I, I, I, P, P],
    # 归一化：在线开关、版本、X/Y、行数、列数、输入scale。
    "softmax": [I, I, F, F, I, I, P],
    # 融合：版本、X/W/B/Y、行列、系数p、无符号seed。
    "fusion": [I, F, F, F, F, I, I, P, U],
    # 前向：版本、Q/K/V/O/LSE、BH/S/T/D、因果开关。
    "attention": [I, F, F, F, F, F, I, I, I, I, I],
    # 反向：Q/K/V/go/O/LSE及dQ/dK/dV九指针，再跟形状和因果开关。
    "backward": [F, F, F, F, F, F, F, F, F, I, I, I, I, I],
    # 分段解码：Q/K/V/O、BH/T/D、分段数。
    "decode": [F, F, F, F, I, I, I, I],
    # 分页：Q/K/V、整数页表、O，再给BH/T/D/页大小/物理页数。
    "paged": [F, F, F, IP, F, I, I, I, I, I],
}


# Lab把共享库句柄和C调用类型保存在对象内，输入输出数组仍由每次调用者拥有。
class Lab:
    # 函数领读：__init__。library可指定构建产物，默认从本脚本定位libcuda_lab.so；声明C参数类型，不分配模型或GPU输入，不支持同一输出并发调用。
    def __init__(self, library=None):
        # 定位实际共享库的绝对路径；可传另一个构建，不把当前工作目录误当库位置。
        self.path = Path(
            library or Path(__file__).resolve().parents[1] / "build/libcuda_lab.so"
        ).resolve()
        # 加载已构建动态库，并在Lab对象存活期间保留句柄；此时尚未执行任何算子。
        self.lib = C.CDLL(str(self.path))
        # 逐C入口设置精确参数/返回类型，避免ctypes默认32位整数误读设备/主机地址。
        for name, args in SIGNATURES.items():
            # 找到当前入口的真实C符号；后面声明参数/返回类型，避免ctypes默认类型误解地址。
            fn = getattr(self.lib, "lab_" + name)
            # 声明完整C参数列表，数组指针和标量逐一对齐，尾部加入采样与错误通道。
            fn.argtypes = args + [I, I, F, S, I]
            # C入口返回整数0/1状态，不能把返回值当作算子浮点答案，答案在输出数组里。
            fn.restype = I
        # 资料入口接收字符缓冲与容量，和数值算子的签名不同。
        self.lib.lab_info.argtypes = [S, I]
        # 资料接口同样返回整数状态，成功才解码属性。
        self.lib.lab_info.restype = I

    # 函数领读：info。读取设备0资料并转主机字典，错误文本转换成Python异常；不推断性能。
    def info(self):
        # 读写JSON（JavaScript Object Notation，结构化文本）证据，保留参数与逐项结果而不只打印通过。
        import json

        # 准备足够容量的主机字符缓冲供设备资料文本写入，不把它当设备数组。
        buf = C.create_string_buffer(4096)
        # 调用资料接口并检查整数返回码：非零才进入错误分支，成功返回0才在后面解码字典。
        if self.lib.lab_info(buf, len(buf)):
            # 把实际失败以非零路径明确暴露，保存的结果不会把这个案例悄悄算作通过。
            raise RuntimeError(buf.value.decode())
        # 只在成功后把设备属性文本解码成字典，供报告写入实际硬件条件。
        return json.loads(buf.value)

    # 函数领读：call。name选C入口，args借用连续数组/标量；输出数组由调用者持有并原地填写，返回设备毫秒列表；本方法不保留传入指针。
    def call(self, name, *args, warmup=0, iters=1):
        """输入均借用；out数组由调用方分配并原地写入；不允许同一Lab并发调用。"""
        # 按原参数顺序构造C调用实参；原数组仍由调用者持有，不在返回后长期保存裸地址。
        converted = []
        # 逐参数保持原顺序构造C实参，数组转指针而标量按声明类型转换。
        for arg in args:
            # 数组需要借用真实数据地址，普通标量则由ctypes按已声明类型传入。
            if isinstance(arg, np.ndarray):
                # 拒绝非连续或非float32/int32数组，避免裸指针容量/步长与C约定不一致。
                if not arg.flags.c_contiguous or arg.dtype not in (
                    np.float32,
                    np.int32,
                ):
                    # 把实际失败以非零路径明确暴露，保存的结果不会把这个案例悄悄算作通过。
                    raise TypeError(
                        "ABI requires contiguous float32 arrays or int32 page tables"
                    )
                # 保留参数位置地追加C实参；浮点/整数数组分别转对应指针，普通标量保持其原值。
                converted.append(arg.ctypes.data_as(IP if arg.dtype == np.int32 else F))
            else:
                # 保留参数位置地追加C实参；浮点/整数数组分别转对应指针，普通标量保持其原值。
                converted.append(arg)
        # 为每次采样保留一个32位主机毫秒槽；设备事件函数通过地址填写，不能只存最终平均数。
        ms = np.empty(iters, dtype=np.float32)
        # 准备4096字节主机错误文本缓冲，C失败时写入原因，不能把失败后的out/ms当有效结果。
        error = C.create_string_buffer(4096)
        # 调用真实C入口后保存返回状态；设备结果在调用者out数组，不在这个整数里。
        status = getattr(self.lib, "lab_" + name)(
            *converted, warmup, iters, ms.ctypes.data_as(F), error, len(error)
        )
        # C返回非零说明失败，先读错误文本抛异常，不把尚未完成的out/ms当有效结果。
        if status:
            # 把实际失败以非零路径明确暴露，保存的结果不会把这个案例悄悄算作通过。
            raise RuntimeError(error.value.decode())
        # 把C填好的每次设备毫秒转普通列表，设备输出数组则已在调用者传入对象中。
        return ms.tolist()
