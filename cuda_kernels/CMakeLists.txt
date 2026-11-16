# 阅读位置：cuda_kernels/CMakeLists.txt
# 领读：寻找已有工具链 -> 收集版本 -> 编译共享库 -> 连接运行时/库对照 -> 登记同一正确性入口。
# 独立构建：不依赖/修改仓库Python环境。Toolkit版本与GPU架构由配置命令显式选定。
# 最低构建工具版本3.24；低版本直接报错，避免不认识后续CUDA构建选项却继续。
cmake_minimum_required(VERSION 3.24)
# 只有调用者没指定架构时才取本机默认；复现实验仍推荐命令显式给架构120。
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  # native表示按当前可见设备选择目标；不是为任意GPU编译所有架构。
  set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures")
endif()
# 声明C++与CUDA两种编译语言，.cu由nvcc处理；不使用Python虚拟环境来编译设备代码。
project(cuda_operator_lab LANGUAGES CXX CUDA)
# 寻找已有CUDA Toolkit（Compute Unified Device Architecture Toolkit，统一计算设备架构工具包），不在这里安装/改版本。
find_package(CUDAToolkit 12.0 REQUIRED)
# 设备C++按17标准解释已有模板与if constexpr；这里只选语言标准，不增加算子优化。
set(CMAKE_CUDA_STANDARD 17)
# 必须实际支持所选标准，不能静默降级导致同一源码被另一语法规则解释。
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
# 把各版本kernel.cu纳入同一实验共享库；CONFIGURE_DEPENDS使增减版本时能重新检测。
file(GLOB_RECURSE LAB_KERNELS CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/reduce/*/kernel.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/gemm/*/kernel.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/softmax/*/kernel.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/online/*/kernel.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/fusion/*/kernel.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/attention/*/kernel.cu")
# 将主机桥api.cu与全部设备版本编译为libcuda_lab.so，供Python按C符号调用。
add_library(cuda_lab SHARED common/api.cu ${LAB_KERNELS})
# 让版本文件能按common/...路径找到公共声明，读者看到的include对应真实共享实现。
target_include_directories(cuda_lab PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
# 保留已有行号、设备lambda与资源日志选项；本次不增fast-math、寄存器调参或额外性能编译旗标。
target_compile_options(cuda_lab PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;--expt-extended-lambda;--ptxas-options=-v>)
# 连接CUDA运行时与cuBLAS库，分别支持设备分配/启动与独立矩阵库对照。
target_link_libraries(cuda_lab PRIVATE CUDA::cudart CUDA::cublas)
# 生成可被共享库加载的地址无关代码；不改变矩阵布局或算法数学。
set_target_properties(cuda_lab PROPERTIES POSITION_INDEPENDENT_CODE ON)
# 启用构建系统测试入口，测试内容仍是同一个真实API正确性程序。
include(CTest)
# 只有启用测试时寻找Python并登记测试；构建库本身不要求改现有Python环境。
if(BUILD_TESTING)
  # 使用指定的已有Python解释器；复现命令显式指向仓库.venv，不创建或替换它。
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  # CTest调用现有verify.py并指定刚构建的库，避免误测旧目录共享库。
  add_test(NAME operator_correctness COMMAND ${Python3_EXECUTABLE}
    # 保留当前源目录路径用于寻找真实测试脚本，不依赖读者手动切进build目录。
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/verify.py --library $<TARGET_FILE:cuda_lab>)
endif()
