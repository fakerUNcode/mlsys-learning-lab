# 历史问题修复

## 问题与后果

学习仓库的程序必须与教材讲的路径一致。T18 独立采样函数通过检查，真实生成却绕过它，导致清单中的温度与候选截断无效；日志还把“选出但没送回”的最后一个编号记成已进入缓存。单看旧通过数量会误解实际行为。本次修改实现、调用检查和对应教材，保留历史原始结果。

## 修复范围

| 位置 | 原问题 | 当前行为与理由 |
| --- | --- | --- |
| T18 generate | 原始分数直接抽样 | 先 temperature→top-k→top-p，再归一化选择；原始分数另留作模型对照 |
| T18 trace | 选出后虚报缓存加一 | 记录 before/after/fed_back/logical_position，实际 decode 返回才增长 |
| T18 分数存储 | 末行视图引用整段 prompt 分数 | clone 独立末行后删除整段引用；不声称消除了预填充瞬时峰值 |
| T18 输入/配置 | 空形状晚报错、小数 top-k 被截断、缺失架构字段被跳过 | 前向前检查形状、类型、设备、编号；位置与缓存连续；拒绝非法数值与缺失字段 |
| T17 元数据 | 索引差异/网络错误被宽泛 except 吞掉，头部容差按张量数放大 | 固定 SHA 后取目录，按分片集合与数量检查；已声明文件失败直接上抛，必要文件缺失失败 |
| T17/T18/T19 输出 | 默认覆盖历史结果或冻结清单 | 当天新目录，已存在则失败；显式选择输出和覆盖。重新选型不自动替换下游清单 |
| T19 协议 | seed 仅记录未传入；容量混用 GB/GiB 与固定分数常数；总速率混输入/输出 | 种子传入配置；按实际架构/上下文/预算统一算 byte；分别写速率分子和前向次数 |
| T19 时钟 | 当前本机 perf_counter 与事件约差 6% | 同步边界不变，优先 CLOCK_MONOTONIC_RAW；P7 原阈值不变，失败样本保留 |

T17 的历史双模型选型策略没有重跑，不更换 Qwen3-4B 的冻结版本。必要小文件规则针对当前实验支持的分词格式，不是所有模型通用加载器。

## 验证证据

- [离线回归](../learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/test_regressions.py)：真实 generate 加前向替身，覆盖实际概率、缓存、结束、视图存储、输入、缺失字段；临时文件/远端替身验证吞错与输出保护，另查容量、种子和时间源。15 项全部通过；[运行记录](2026-10-21-program-fixes/regressions-final.log)。
- [T18 新测量](2026-10-21-program-fixes/t18_measurements.json)：RTX 5080 Laptop，Qwen3-4B 固定 revision `1cfa9a7208912126459214e8b04321603b3df60c`，torch 2.11.0+cu128、Transformers 5.20.1，GPU BF16/SDPA 与 CPU FP32。12 项全过，B6 比较 31 个实际生成步骤的概率与独立 Transformers 处理器，最大误差 0；物理缓存一致。原有 200 组独立变换、缓存/贪心/停止/篡改检查也重跑通过。[日志](2026-10-21-program-fixes/t18-run.log)。
- [时钟诊断](2026-10-21-program-fixes/clock-diagnostic.json)：三个同步事件夹 CPU 等待样本，perf_counter 约 250～252 ms，RAW 时钟约 265～266 ms，事件约 265 ms。这里只定位时间源差异，不把具体系统校准原因猜成已证实。时间源语义见 [Python 文档](https://docs.python.org/3/library/time.html#time.CLOCK_MONOTONIC_RAW)与 [Linux 手册](https://www.man7.org/linux/man-pages/man2/clock_gettime.2.html)。
- [T19 首轮失败样本](2026-10-21-program-fixes/t19_benchmark.json)：完整三档均通过 P1～P6，但 P7 因时间源差异失败，退出码 1；未删除或美化。
- [T19 修复复测](2026-10-21-program-fixes/t19_benchmark_rawclock.json)：同样 64/1024/4096、128 输出预算、预热 2+1、各 5 次重复，使用 RAW 时钟交叉检查，21 项全过；每档事件/墙钟最大差均小于 0.16 ms。[日志](2026-10-21-program-fixes/t19-rawclock-run.log)。以 JSON 的 all_passed 和逐条检查为准，不把计时变化归因于采样修复或声称生产加速。
- [历史指纹](2026-10-21-program-fixes/historical-sha256.json)：修复前保存冻结清单和旧测量/审阅 JSON 的 SHA-256；最终逐一复核，历史输入与原始结果保留。

复现（仓库根目录；默认禁止覆盖已存在输出，重跑请选新的文件名）：

```bash
.venv/bin/python learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/test_regressions.py
.venv/bin/python learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/run_t18.py --output /tmp/t18-recheck.json
.venv/bin/python learning/batches/b06-target-only-baseline/t19-initial-benchmark/run_t19.py --seed 20261021 --output /tmp/t19-recheck.json
.venv/bin/python reports/2026-10-20-beginner-notes-review/audit_notes.py --output /tmp/notes-recheck.json
```

## 网站同步

复用已有 Site `appgprj_6ad858f9e3d48191b4133b54ae6cdae5`，按用户明确要求从 owner-private 改为 public，供任何持链接的人访问：[交互复习室](https://mlsys-learning-room.sweetpuppy129.chatgpt.site)。T18 改为历史反例与修复路径对照，原文/源码快照同步；后续仍可按稳定章节 ID 扩展。浏览器个人记录不上传。

发布使用 Sites 技能的 source helper：独立 checkout 打开原站源码，复制已验证内容，提交推送相同状态，按该提交打包，再保存版本并公开部署。凭据只经会话内存与标准输入，不写文件。公开权限、部署状态、匿名 GET 与浏览器行为分别验证；后台部署成功不能代替匿名访问成功。

## 公开结果

- 原生工具确认 access_mode=`public`、策略 revision=2、Site active；版本 2 部署 `succeeded`。源码提交 `42c12fa86f2c7e31063e8114052f26d5399f384c`，版本 `appgprj_6ad858f9e3d48191b4133b54ae6cdae5~appgver_c90af8b25f6c8191bc358bf99ef2e1dc`，部署 `appgdep_6ad874da6b2c819180b5d27d56e2c682`。[原生返回记录](2026-10-21-program-fixes/publication.json)不含凭据。
- [匿名 HTTP 检查](2026-10-21-program-fixes/public-http.json)：无 Cookie/Authorization，首页、课程 JSON、应用脚本均 HTTP 200；没有登录要求与 Cloudflare 拦截页，课程为更新后的 19 章。
- [匿名浏览器检查](2026-10-21-program-fixes/public-browser.json)：全新未登录会话，19 章导航呈现，T18 修复说明与温度改变概率行为通过，无页面脚本异常。[公开页截图](2026-10-21-program-fixes/public-t18.png)。这是本次网络链路的验证，不承诺任意地区/网络永远可达；本机入口继续保留。
- 网站构建 19 章、107 份真实材料、863 处公式、0 渲染警告；12 项规则与 6 项浏览器回归通过，见[构建](2026-10-21-program-fixes/website-build.json)、[浏览器](2026-10-21-program-fixes/website-browser.json)、[总验证](2026-10-21-program-fixes/verification.json)。逐段核对了动机、真实调用、缓存小例子与证据边界，结构检查本身不代替材料审阅。

上面发布后的返回值与网络证据记录在仓库，不倒填为打包前已知事实；网站正文/源码为该提交时的静态快照。后续笔记变更仍须重新构建发布。

## 同步与边界

同步 T17/T18/T19 程序与笔记、历史审阅脚本、B06/学习索引、任务与完成记录、报告与日记、网站内容/测试。T18 集成补验完成；T20 尚未做阶段汇总，S01～S20 没有提前标完成。

本次没有重跑 T17 网络选型、重新下载权重、验证多批次/填充输入、随机采样跨框架逐位同序列或生产框架性能。计时样本为单序列离线模型，不能证明 vLLM/SGLang 在线服务速度。RAW 时间源在本机有效不等于所有平台都无需诊断。
