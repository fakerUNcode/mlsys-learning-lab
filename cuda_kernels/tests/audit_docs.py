#!/usr/bin/env python3
# 阅读位置：cuda_kernels/tests/audit_docs.py
# 职责与领读：文档结构入口：核对本地链接、版本登记、围栏和短标题；只检查结构，不自动判定教学是否易懂。
# 先从调用入口追完整输入输出，再读各助手；仅展开原语句并加注释，不改变数据、容差、随机种子或算法。
"""职责：查版本笔记的本地链接、围栏、短标题与登记文件；不评判教学内容是否讲清楚。

从本脚本位置定位模块，不访问网络，不更改文档；问题以非零退出并给出文件行号。
"""
# 用Path可靠拼接当前仓库位置，不要求读者从任意目录猜相对路径。
from pathlib import Path
# 读写JSON（JavaScript Object Notation，结构化文本）证据，保留参数与逐项结果而不只打印通过。
import json
# 查文档结构或链接的文本模式，不能据匹配成功证明语义正确。
import re
# 解码链接中的中文/空格并区分网络地址与本地路径，不执行网络写入。
from urllib.parse import unquote, urlsplit


# 函数领读：main。解析命令、准备当前任务、执行并打印/保存结果；只有这里承担脚本入口调度，助手不能冒充完整运行。
def main():
    # 从脚本文件向上两层找到cuda_kernels，因此从其他工作目录启动也能定位材料。
    root = Path(__file__).resolve().parents[1]
    # 收集文档实际结构问题；非空时用非零退出，不能默默跳过失效链接。
    problems = []
    # 统计检查到的本地链接数量，仅是结构证据，不代表读者理解了算法。
    links = 0
    # 把文档计数从0开始，每检查一个非构建目录Markdown才加1。
    documents = 0
    # 读取模块登记的版本列表，使笔记和真实kernel目录对得上。
    versions = json.loads((root / "VERSIONS.json").read_text())
    # 把版本登记目录转成集合，供与真正包含kernel.cu的目录比较。
    registered = {v["directory"] for v in versions}
    # 从真实文件枚举可构建版本，不只相信登记表或README数量。
    found = {
        p.parent.relative_to(root).as_posix()
        for group in ["reduce", "gemm", "softmax", "online", "fusion", "attention"]
        for p in (root / group).glob("*/kernel.cu")
    }
    # 实际kernel目录和登记集合不同就报错，不能漏登记已有版本或登记不存在的版本。
    if registered != found:
        # 记录带路径/行号的实际结构错误，末尾统一以非零退出暴露。
        problems.append(f"Version registry mismatch: {registered ^ found}")
    # 逐条检查登记的版本目录是否有README；这里v是登记字典，不是设备值数组。
    for v in versions:
        # 检查该版本README真实存在，登记一条版本不等于笔记已经写好。
        if not (root / v["directory"] / "README.md").is_file():
            # 记录带路径/行号的实际结构错误，末尾统一以非零退出暴露。
            problems.append(f"Missing note: {v}")
    # 枚举模块内Markdown并排序；p是当前文档路径，不是丢弃概率。
    for p in sorted(root.rglob("*.md")):
        # 跳过构建生成目录，避免把CMake生成材料当作者编写的章节。
        if "build" in p.parts:
            # 结束当前文档/正文行/链接这一轮；下一轮继续检查，其含义由上一行条件决定。
            continue
        # 把本阶段数量累加到documents，它只是记录/主机状态，不代表新增设备工作。
        documents += 1
        # 每份文档开始时位于代码围栏之外，后面逐行维护这个状态。
        fence = False
        # 逐行读取当前文档，并从1计行号，错误消息才能直接定位编辑位置。
        for number, line in enumerate(p.read_text().splitlines(), 1):
            # 遇到三个反引号切换围栏状态；代码示例里的标题与链接不当正文检查。
            if line.lstrip().startswith("```"):
                # 进入或退出代码围栏；本行只更新扫描状态，不更改文档文本。
                fence = not fence
                # 结束当前文档/正文行/链接这一轮；下一轮继续检查，其含义由上一行条件决定。
                continue
            # 循环内跳过代码示例；循环后同一条件表示围栏没有闭合，需要报错。
            if fence:
                # 结束当前文档/正文行/链接这一轮；下一轮继续检查，其含义由上一行条件决定。
                continue
            # 只把行首井号加空格识别成标题，保存标题文字供长度检查。
            title = re.match(r"^#{1,6}\s+(.+?)\s*$", line)
            # 找到标题且超过10字才记录问题；普通正文不受标题长度限制。
            if title and len(title[1]) > 10:
                # 记录带路径/行号的实际结构错误，末尾统一以非零退出暴露。
                problems.append(f"{p}:{number}: title over 10 characters")
            # 当前材料的链接目标不含嵌套括号；解码中文/空格，忽略网络URL与页内锚点。
            # 先去掉行内代码，再逐个提取Markdown链接目标，减少把代码中的括号误当链接。
            for match in re.finditer(
                r"\[[^\]]*\]\(([^)]+)\)", re.sub(r"`[^`]*`", "", line)
            ):
                # 取出括号内的路径，并移除可选尖括号包装；中文和空格稍后解码。
                target = match[1].strip("<>")
                # 拆分协议、路径和页内锚点，使网络链接与本地文件检查各有边界。
                parts = urlsplit(target)
                # 带协议的网络链接或纯锚点在本地检查中跳过；这里没有验证远端可访问性。
                if parts.scheme or not parts.path:
                    # 结束当前文档/正文行/链接这一轮；下一轮继续检查，其含义由上一行条件决定。
                    continue
                # 把本阶段数量累加到links，它只是记录/主机状态，不代表新增设备工作。
                links += 1
                # 相对当前文档目录拼出解码后路径，路径不存在则保留具体文档和行号。
                if not (p.parent / unquote(parts.path)).exists():
                    # 记录带路径/行号的实际结构错误，末尾统一以非零退出暴露。
                    problems.append(f"{p}:{number}: missing {target}")
        # 循环内跳过代码示例；循环后同一条件表示围栏没有闭合，需要报错。
        if fence:
            # 记录带路径/行号的实际结构错误，末尾统一以非零退出暴露。
            problems.append(f"{p}: unclosed code fence")
    # 汇总文档、链接、版本数量及问题列表；这些是结构检查，不是教学质量评分。
    result = dict(
        documents=documents,
        local_links=links,
        versions=len(versions),
        problems=problems,
    )
    # 把本轮原始结构化结果写入指定新文件，不覆盖旧实验记录。
    print(json.dumps(result, ensure_ascii=False, indent=2))
    # 只要留下一个结构问题就用非零退出，方便调用者据退出码判断失败。
    if problems:
        # 返回失败退出码1；不能打印了问题后仍让自动流程以为通过。
        raise SystemExit(1)


# 只有作为脚本直接运行才调用main；被其他脚本导入时不自动执行整套设备实验。
if __name__ == "__main__":
    # 完成本阶段明确的主机调用/记录动作；实际对象与实参见本行，不据助手存在推断设备已执行。
    main()
