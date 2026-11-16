# 交互网站交付

> 后续更新：用户已要求公开访问，当前网站与程序修复见[新报告](2026-10-21-program-fixes.md)。下文保留首次私有发布与访问故障的历史记录。

## 目标与范围

将 T01～T19 做成方便自由复习、可继续添加章节的交互网站。以“具体困境→为什么→小例子→真实执行→证据范围”为阅读路线，不设答题、复写或解锁门槛。

源码入口：[website/README.md](../website/README.md)。托管身份已经保存在 `website/.openai/hosting.json`；新站点保持 owner-private，不公开改变受众。生产发布结果在完成后记录于下方。

## 实现内容

- 六个批次、十九个稳定章节 ID，每章有动机、生活类比、四步执行链、两项关系与证据边界。
- 十九类浏览器交互：环境分层、广播、步长、所有权、梯度、累积、学习率、注意力、因果、稳定 softmax、均方根归一化、位置旋转/分组、解码器形状、标签右移、缓存、容量、实验清单、采样接线和计时。
- 完整原文/源码浏览、直接来源链接、文件下载、章节搜索与手机侧栏。
- 本地复习标记、个人提醒、JSON 导出/导入；记录不上传，无跨设备自动同步。
- 从真实文件生成的 101 份材料快照和 863 处数学渲染，无渲染报错；本地插图、数学字体和中文字体随站点分发，不依赖页面访问第三方 CDN。

## 扩展结构

`src/chapters.mjs` 管内容与来源，`src/models.js` 管纯计算/状态规则，`src/widgets.js` 管控件，`src/app.js` 管导航和本地记录。`scripts/build.mjs` 从章节真实目录生成快照；原 Markdown 与源码不被网页反向改写。

增加新章节时登记唯一 ID、批次、来源和交互类型，再构建/验证/发布。已有复习记录按 ID 保持稳定。具体步骤见网站 README，后续无需再复制一个完整网站。

## 验证记录

- 12 项 Node 规则回归通过：广播边界、稳定概率、候选截断、真实容量数字、归一化、旋转、梯度、缓存时序、K 与 K−1 次工作量等。
- 6 组真实 Chromium 浏览器回归通过，其中一组逐章载入十九个交互和原文并操作全部控件；其他组覆盖搜索、关键关系、持久化/导出导入、公式/源码/下载和移动布局。
- 1440×1000 桌面和 390×844 手机截图检查。首轮发现测试环境中文字库缺失，加入 Noto Sans SC 的 OFL 开源字库后重新构建和检查。
- `npm audit` 报告安装依赖无已知漏洞（以本次检查为准）。构建、静态文件服务与截图不构成模型运行或性能验证。

## 已知边界

- 网页计算使用 JavaScript 双精度/状态机，为教学简化；没有在网页内运行原 Python/C++、PyTorch、CUDA 或真实模型。
- T18 采样接线缺口仍待修复/补验，网站对比其实际路径和预期规则；不改变原任务结论。
- 原笔记中 Mermaid 图保留为图形源码，关键概念由章节交互与步骤图补充。本地 SVG 插图已保留。
- T14 一处公式说明里的文本内 Unicode 不等号在渲染时换成等义中文，数学关系与原始 Markdown 保留。
- 原文是构建时的快照；以后原教材变化需要重新构建并发布，没有自动更新机制。
- 存储受浏览器权限/清理影响，需自行导出备份；私有访问范围由 Sites 托管控制。

## 发布结果

2026-10-21 原生 Sites 部署状态返回 **succeeded**，站点保持 owner-private。

- [打开交互复习室](https://mlsys-learning-room.sweetpuppy129.chatgpt.site)
- Site：`appgprj_6ad858f9e3d48191b4133b54ae6cdae5`
- 版本：`appgprj_6ad858f9e3d48191b4133b54ae6cdae5~appgver_c5b599e068948191a4140c759c7cec66`
- 部署：`appgdep_6ad85f861b108191b3134e7502f34c8e`
- 已推送源码提交：`5f9bb8384ccf623844ff222d0423ce145f45aa01`

上线由原生部署返回确认；浏览器 QA 针对同内容的本地静态服务，未将生产私有认证页另当作可匿名访问页面测试。

截图：[桌面首页](2026-10-21-interactive-review-site/home-desktop.png)、[缓存章节](2026-10-21-interactive-review-site/chapter-desktop.png)、[手机首页](2026-10-21-interactive-review-site/home-mobile.png)。检查记录：[构建](2026-10-21-interactive-review-site/build-report.json)、[浏览器](2026-10-21-interactive-review-site/browser-results.json)、[范围摘要](2026-10-21-interactive-review-site/verification.json)。


## 访问故障处理

用户实际打开托管域名看到 `Sorry, you have been blocked / You are unable to access chatgpt.site`。复查：Site 仍 active、部署仍 succeeded、当前账号是 owner，访问策略 custom 仅 owner；应用错误日志为空。直接 HEAD 请求曾返回 Cloudflare 403，随后普通 GET 返回登录要求 401，说明客户端/访问链路表现不同，不能用部署成功或一次登录页声称用户浏览器已能访问。具体拦截原因尚未确认，未擅改受众为 public。

已新增本机静态服务管理工具，使用同一份 dist：

- [本机复习室](http://localhost:4173)，仅监听 127.0.0.1。
- [启动管理脚本](../website/scripts/local_server.py)：start/status/stop，健康标识与 PID 核对，日志/状态在忽略目录 .sites-runtime。
- 重启后在仓库终端运行 `python3 website/scripts/local_server.py start` 即可；Windows 从 WSL UNC 路径启动批处理的验证未完成，因此不交付未验证的一键脚本。
- Linux 与 Windows curl（显式不走代理）均得到 HTTP 200；Windows 默认代理的 PowerShell 请求曾超时，因此没有把该超时解释成服务本身失败。
- 已检查重复启动不产生第二份服务，停止后可重新启动；当前为用户保留服务运行。网页规则与内容未改，原 Python/C++ 实验逻辑未改。

托管网址是否恢复对该用户可达仍待确认；本机入口已实测，不依赖该域名。浏览器记录按来源分开，可导出/导入迁移。
