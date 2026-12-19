# Orca：并行开发的工作区与终端会话

[Orca](https://github.com/stablyai/orca/blob/c4e1840408629e34bf120cae82ced689a6397350/README.md) 把 Git 工作目录、编程 Agent、终端、编辑器和差异审查放在同一个桌面工作台中。开发者可以让一个 Agent 在独立分支重构接口，同时在另一个目录审阅修复，不必反复切换当前检出的分支。代码由所选的编程 Agent 修改，Orca 负责把执行位置、交互入口和任务进度组织起来。

## 一个任务下面有哪些对象

![Orca 的项目、工作区、终端与结构化聊天，以及本地和远程执行位置](assets/orca.svg)

以 Git 项目为例，一个仓库可以有多个 worktree。每个 worktree 有自己的工作目录和索引，可以打开多个标签页和终端分屏。**两个分屏如果指向同一个 worktree，仍然读写同一批文件。** 想并行尝试互相冲突的补丁，先分开工作目录，再决定用几个窗口观察它们。

Orca 提供两条交互路径：

- [终端会话](https://github.com/stablyai/orca/blob/c4e1840408629e34bf120cae82ced689a6397350/docs/site/content/docs/model/agents-sessions.mdx)在伪终端（PTY）中运行 Agent CLI。Orca 可读取终端标题控制序列和 Agent 钩子的信号，显示忙碌、等待输入或空闲等状态。状态灯能帮助定位要处理的终端，测试是否成功仍要看结果。
- [结构化聊天](https://github.com/stablyai/orca/blob/c4e1840408629e34bf120cae82ced689a6397350/docs/site/content/docs/agents/native-chat.mdx)对支持的 Agent 直接通信，在工作台中管理对话、输入队列和工具交互。也有历史会话只是给终端套上对话视图。更改新会话的启动偏好不会转换已有会话的底层实现。

## 从选定基线到启动 Agent

按[安装说明](https://github.com/stablyai/orca/blob/c4e1840408629e34bf120cae82ced689a6397350/docs/site/content/docs/install.mdx)在开发机安装桌面应用，接入仓库并配置要使用的 Agent。创建 worktree 时核对执行主机、基线和新分支。提交创建表单后，拉取引用、创建工作目录等工作可以在后台进行。若基线刷新失败，即使目录创建成功，也应核对实际起点。

[本地 Git 创建实现](https://github.com/stablyai/orca/blob/c4e1840408629e34bf120cae82ced689a6397350/src/main/runtime/workspaces/creation/runtime-local-git-worktree-create.ts)区分普通创建、稀疏检出等路径，随后根据路径和分支重新定位新 worktree。把“路径已经出现”直接当成“可以启动测试”会漏掉分支核对和项目初始化。等工作区就绪后，从该目录启动 Agent，审查时也要回到该目录看实际差异。

### 创建成功，但客户端没收到响应

创建工作目录有副作用。网络超时后，客户端如果换一个新名字重试，可能得到两个分支和两个目录。Orca 的[创建请求去重实现](https://github.com/stablyai/orca/blob/c4e1840408629e34bf120cae82ced689a6397350/src/main/runtime/workspaces/creation/worktree-create-idempotency.ts)用 `clientMutationId` 关联请求。下图只描述带该标识的调用。

```mermaid
flowchart TD
    A[按作用域和请求标识查找记录] --> B{命中记录吗}
    B -->|是| C{参数指纹是否一致}
    C -->|是| D[复用进行中的调用或已有结果]
    C -->|否| E[拒绝同一标识对应不同请求]
    B -->|否| F{仅允许重放吗}
    F -->|是| G[返回没有可用回执]
    F -->|否| H[检查容量后登记并执行创建]
```

这张表保存在内存中，有保留期限和容量限制。原请求刚完成时，重试可以得到先前结果；主机重启后，记录可能消失，磁盘上的 worktree 却还在。仅重放模式返回 `receipt_absent`，只能说明本次没有重放到结果。应按原分支和路径核查已有目录，再决定是否重新创建。

## 退出应用后，Agent 还在运行吗？

[终端恢复说明](https://github.com/stablyai/orca/blob/c4e1840408629e34bf120cae82ced689a6397350/docs/site/content/docs/model/session-restore.mdx)把桌面窗口和持有 PTY 的后台守护进程分开。下面比较的是本地终端会话。

| 发生的事 | 能恢复什么 | 如何继续 |
|---|---|---|
| 普通退出应用，守护进程仍在 | 终端进程可以继续工作，重新打开时接回原会话 | 检查离开期间的输出，避免重复下达任务 |
| 整机重启或持有会话的守护进程崩溃 | 已保存的布局、目录和终端历史输出可能恢复，原进程已结束 | 核对文件和 Agent 自身的历史，再决定是否恢复对话 |
| 选择彻底退出并成功停止会话 | 项目和工作目录还在，已关闭的终端标签不会恢复 | 按需重新启动进程 |

若使用 [SSH 工作区](https://github.com/stablyai/orca/blob/c4e1840408629e34bf120cae82ced689a6397350/docs/site/content/docs/recipes/remote-worktrees.mdx)，Git 和 Agent 实际运行在远端。笔记本断网与远端主机重启的结果不同，判断前应先确认哪台机器持有进程。

## 并行隔离的边界

[工作区配置](https://github.com/stablyai/orca/blob/c4e1840408629e34bf120cae82ced689a6397350/docs/site/content/docs/model/worktrees.mdx)支持复制被 Git 忽略的文件，也支持在新工作区中共享路径。复制产生各自的副本，符号链接则可能指向同一份可写内容。端口、数据库和主机账户的访问权限也不会因分支不同而自动分开。

终端启动参数与结构化聊天的权限选择要分别核对。此版本文档说明，终端启动器可默认使用高自主权限；在 Codex 的结构化聊天中，`Ask` 模式则可以先只读，编辑前再请求批准。将 worktree 作为文件组织方式很合适，但不能把它当作限制进程读写范围的沙箱。

**面试追问：并行任务单独跑都通过，一起跑却失败，先查什么？** 先记录主机、实际目录和分支，确认没有写到同一处；再看共享路径、服务端口和测试数据库。两组测试若争用同一个服务实例，即使工作目录完全独立，结果仍会互相影响。

[多 Agent 运行时](../../domains/orchestration/multi-agent-runtime/README.md) · [沙箱与权限](../../domains/tools/sandbox-permissions/README.md) · [对比 T3 Code](README.md)

[对应练习：并行编码的隔离方案](../../domains/applications/coding-agent/questions.md#harness-code-005-设计题让多个-coding-agent-并行改同一个仓库)

> 资料核对：2026-12-19。仓库版本：`c4e184040862`，文中链接指向该提交。
