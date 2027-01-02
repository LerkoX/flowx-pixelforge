# 贡献指南

感谢你有兴趣为 FlowX 做贡献！在开始之前，请先花两分钟读完本文档。

---

## 1. 贡献流程

1. **先开 Issue 讨论**。较大的改动（新增节点、接口变更、重构）请先开 issue
   说明动机与方案，避免你写完 PR 后才发现方向不一致。
2. **Fork 并创建特性分支**。分支名建议使用 `feat/xxx`、`fix/xxx`、`doc/xxx`。
3. **一个 PR 只做一件事**。不要把无关的重构、格式化、功能变更混在同一个 PR 里。
4. **确保构建与测试通过**。
   ```bash
   pytest -q                 # 单元测试
   # e2e 用例位于 tests/ 下的 YAML，按需在 FlowX Studio 中运行
   ```
5. **提交 PR**，清晰描述：改了什么、为什么改、如何验证。

## 2. 提交信息规范

本项目使用 [Conventional Commits](https://www.conventionalcommits.org/)：

```
<type>(<可选作用域>): <简述>

<可选的正文：说明动机与实现要点>

<可选的脚注>
```

常用 `type`：`feat` / `fix` / `docs` / `refactor` / `test` / `chore` / `perf`。

示例：

```
fix(docker): peek attach 流首帧识别 'already running' 哨兵

daemon 对并发 attach 的拒绝不写 HTTP 错误码，而是塞进劫持流内容，
peek 1.5s 窗口检出哨兵则关闭重试。
```

## 3. 代码规范

- **Python 代码遵循 PEP 8**，使用 4 空格缩进
- 节点需提供 `flowx.json` 元数据，声明输入/输出与依赖
- 新增功能请补充对应测试；测试应可重复运行、不依赖外部网络
- **单个文件建议不超过 1000 行**，超长文件请考虑拆分
- 不要在代码、注释、测试数据中硬编码密钥、Token、内网地址，也不要硬编码模型绝对路径

## 4. 文档

- 面向用户的行为变更，请同步更新 `README.md`
- 节点清单与元数据变更请同步更新节点仓 `flowx-pixelforge-nodes` 的 `BUNDLE_VERSION`
- 面向用户或开发者的变更请同步更新相关 `README.md` / `docs/`

## 5. 报告 Bug

请在 Issue 中提供：

1. FlowX 版本（`git rev-parse HEAD` 或 tag）
2. 运行环境（操作系统、Go 版本、执行后端类型）
3. 复现步骤，**附上最小可复现的流水线 YAML**
4. 实际行为 vs 期望行为
5. 相关日志（注意脱敏）

## 6. 行为准则

请保持专业与尊重。技术分歧请围绕事实与权衡展开，不要针对个人。
维护者保留关闭低质量、偏离项目方向或违反本指南的 PR/Issue 的权利。

## 7. 许可证

本项目以 **GPL-3.0-or-later** 发布（见 [`LICENSE`](./LICENSE)）。
提交贡献即表示你同意你的贡献按 `LICENSE` 的条款授权。

---

## English Summary

FlowX is open-sourced under **GPL-3.0-or-later** (see [`LICENSE`](./LICENSE)).
By submitting a contribution you agree that it is licensed under the same terms.

Use [Conventional Commits](https://www.conventionalcommits.org/), run
`gofmt` and `go test ./...` before submitting, and keep PRs focused on a single
change.
