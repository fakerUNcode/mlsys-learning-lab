# MLSys 交互复习室

覆盖 T01～T19，每章包含问题与动机、生活类比、真实执行流程、浏览器交互、证据边界、原笔记与源码。手动复习标记和个人提醒只存本浏览器，可导出/导入 JSON；它们不是学习能力判定，也不改仓库任务验收。

## 立即打开

按用户要求改为公开网站：[网络复习室](https://mlsys-learning-room.sweetpuppy129.chatgpt.site)。公开范围为任何持链接的人；个人提醒和复习进度仍只保存在各自浏览器。当前访问与发布证据见[修复报告](../reports/2026-10-21-program-fixes.md)。

如果托管域名提示 `Sorry, you have been blocked`，先使用[本机复习室](http://localhost:4173)。这是同一份已构建内容，不经过 `chatgpt.site`。当前会话已启动；服务只监听回环地址，不向局域网公开。

重启后，在仓库根目录的 Linux / WSL 终端运行下面的启动命令，再打开本机网址：

```bash
python3 website/scripts/local_server.py start
python3 website/scripts/local_server.py status
# 需要关闭时；只结束健康标识与记录匹配的本服务。
python3 website/scripts/local_server.py stop
```

托管域名和本机地址是不同来源，各自保存浏览器记录；迁移记录请使用导出/导入。

## 本地运行

建议 Node.js 22.12 或以上、Python 3。所有运行时依赖随构建复制，无需网页访问第三方 CDN。`npm ci` 只安装此目录依赖，不改原 Python 环境。

```bash
cd website
npm ci
npm run build
npm run serve
```

浏览器访问终端显示的本地地址，默认 [http://localhost:4173](http://localhost:4173)。使用 HTTP 服务打开，直接双击 `index.html` 的 `file://` 路径不能可靠读取 JSON 模块。

## 内容放哪里

| 文件 | 职责与原因 |
| --- | --- |
| `src/chapters.mjs` | 章节注册、动机、类比、执行步骤、结论范围；稳定 ID 让后续添加章节不破坏旧复习记录 |
| `src/app.js` | 章节导航、原文阅读、搜索与本机复习记录；不运行模型 |
| `src/models.js` | 可独立验证的纯数学/状态规则；不操作 DOM，避免界面与计算混在一起 |
| `src/widgets.js` | 控件→规则→结果与解释；每次挂载独立状态，切章不会污染下一章 |
| `scripts/build.mjs` | 从真实仓库材料生成原文/源码快照、相对链接与数学公式；不手工复制摘要冒充完整笔记 |
| `dist/` | 可直接托管的静态输出，父仓库忽略该构建目录，源码仍保留在 `src/` |
| `.openai/hosting.json` | 已登记的 Sites 身份；后续发布复用它，禁止再次创建站点 |

交互分十九类，分别对应环境分层、广播、步长、内存所有权、链式梯度、梯度累加、学习率、注意力、因果掩码、稳定归一化、均方根归一化、位置旋转与分组、小模型形状、标签右移、缓存、容量、清单、采样接线和计时。

## 新增章节

1. 先完成真实学习章节，再在 `src/chapters.mjs` 增加唯一 `id`、`unit`、`source`、`lab` 和动机/流程/边界；原 `T01`～`T19` ID 不重排。
2. `source` 相对 `learning/batches/`，构建器读取该目录中的笔记、代码和配置，并导出原文直接引用的本地资料。新增批次时补 `units`。
3. 对新实验在 `models.js` 写清纯计算或状态规则，在 `widgets.js` 加对应视图；给输入、返回、生命周期和简化边界写注释。优先复用已有控件，不能只换标题填空。
4. 构建、检查数学和来源、运行必要规则测试与浏览器回归，然后按既有 Site 身份发布。

网站只读仓库，不反向修改原教材或任务。修改原笔记后重新 build 才进入网站快照；部署也需更新，当前没有自动发布。

## 验证方法

```bash
npm test
npx playwright install chromium
npm run test:browser
```

浏览器回归需先运行 `npm run serve`，覆盖全部十九章、控件、公式、来源链接、下载、笔记持久化、记录导入导出与移动布局。检查报告位于 `build-report.json` 和 `test-results/`。这些是网站测试，不是对 Python/C++ 原实验的重新验收。

## 发布方式

本站由 Sites 插件提供公开托管，身份见 `.openai/hosting.json`。发布时将此目录的源码与已验证静态输出复制到独立临时发布 checkout，使用 Sites source helper 提交并打包，再依次保存版本、公开部署。临时 checkout 的 Git 不放进父学习仓库，避免形成意外嵌套仓库。后续更新沿用公开受众，无需重复改权限。

凭据只经工具会话与标准输入使用，不写入源码、配置或报告。托管源码包含本次选定笔记的静态快照，不包含模型权重、虚拟环境或整个学习仓库。

## 证据边界

- 交互数值为 JavaScript 教学模型，不是 PyTorch/GPU/真实推理服务的运行结果。
- T18 真实采样接线已修复并完成 GPU/CPU 验证；网站保留“历史漏接反例”与“修复后路径”对照，原文提供实际证据。
- 原笔记以快照保留，历史验收或复写表述不构成当前学习门槛。
- 数学公式预渲染；一处 T14 公式说明中的文本内 Unicode 不等号转换成等义中文以兼容排版，原 Markdown 保留。Mermaid 图保留为源码；关键流程另由可操作视图与步骤呈现。
- 个人记录依赖浏览器存储，没有账号间/设备间自动同步；请导出备份。

## 字体来源

随站点分发 Noto Sans SC（思源黑体简体中文）开源字体，经静态字重转换与 WOFF2 压缩；原始来源为 Google Fonts 官方仓库，许可见 `assets/fonts/OFL.txt`。完整字库保留，后续新增中文章节无需依赖系统字体。
