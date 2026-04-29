



# Huarong Dao Tree of Thoughts (ToT) Solver
## 哪些情况适合使用ToT:
答案空间巨大，需要频繁评估中间状态，需要大量搜索的任务。


基于大语言模型（LLM）与思维树（Tree of Thoughts, ToT）方法构建的华容道求解器。本项目将华容道棋盘抽象为可以被大模型理解的语言节点，并利用 LLM 的提议与评估能力结合广度优先搜索 (BFS) 启发式探索方案来攻克经典谜题。

## 目录结构

```text
.
├── run.py                 # 项目统一 CLI 运行入口
├── README.md              # 项目与 ToT 方法详细说明
└── huarongdao_tot/        # 核心逻辑
    ├── __init__.py         
    ├── game.py            # 华容道实体类 (状态定义、穷举规则及走法实体)
    ├── models.py          # LLM API 客户端 (包含 API 请求与 token 计费封装)
    ├── prompts.py         # 交互提示词集 (propose 提议、value 评估提示词构造)
    ├── task.py            # ToT 任务包裹器 (负责解析状态并连接游戏逻辑与模型调用)
    └── methods/           
        └── bfs.py         # 利用 LLM 引导的广度优先搜索/Beam Search 实现
```

## 环境配置

项目仅依赖标准 Python 库与 `requests`：

```bash
pip install requests
```

### 配置 API Key

本项目默认使用兼容 `Anthropic` API 的调用接口。请在环境变量中设置你的模型后端 URL 与 API Key：

```bash
export ANTHROPIC_API_KEY="your-api-key"
export ANTHROPIC_BASE_URL="https://api.your-provider.com" # 选填：用于自定义中转或兼容端点
```

## 运行项目

使用入口器 `run.py` 启动搜索过程。主要支持以下参数控制：

- `--method_generate`: 生成策略 (`propose` 为大模型提议；`deterministic` 为算法穷举)。
- `--method_evaluate`: 评估策略 (`value` 为大模型评分；`heuristic` 为脱机启发策略)。
- `--n_select_sample`: 宽度控制 (即 Beam Size，每个深度层保留的最高分节点数量)。
- `--max_steps`: 最大搜索步数。

### 示例 1: 使用 LLM 的典型 ToT 搜索 (提议+评估)
```bash
python3 run.py --method_generate propose --method_evaluate value --n_select_sample 3 --max_steps 50
```

### 示例 2: 穷举可能走法并由 LLM 进行打分评估
```bash
python3 run.py --method_generate deterministic --method_evaluate value --n_select_sample 5
```

### 示例 3: 仅使用代码本地启发规则 (测试跑通性不消耗 Token)
```bash
python3 run.py --offline --n_select_sample 5
```

---

## 🌳 ToT (Tree of Thoughts) 实现原理细节

在本项目中，Tree of Thoughts (思维树) 被用来取代死板的传统启发式搜索或暴力的暴力枚举。相较于只依靠单一思维链（Chain of Thought）直达目标，ToT 允许大模型在每一步主动生成不同的走向分支（提议），之后对这些分支产生的效果进行量化评估（打分），最后决定推进重点。

代码上主要将整个推导过程分解为三个核心模块，均位于 `huarongdao_tot`：

### 1. 思维的生成与拆解 (`Task` / `Propose`)
在传统的华容道算法中，获取下一步是计算简单的“格子能否滑动”。但在 ToT 模式下，我们要让模型“看懂”棋盘并提出走棋：
- **逻辑落地 (`prompts.py` + `task.py`)**: 将当前棋盘转换成 `[兵1, 横, 左]` 等语义占位的字符串给到模型。大模型在 `propose` prompt 驱动下，从当前状态主动输出 3-5 种潜在走法（不仅限合法，可以包含战略意图）。
- 这种设计的优越点在于：在大规模空白布局下，LLM 可能会根据“曹操要冲出包围圈”的目标，直接排除掉算法毫无目的的盲目试探。

### 2. 自我评估与打分 (`Value` / `Evaluate`)
当 `propose` (或者系统代码化 `deterministic` 枚举) 给出多个可走的独立步（Child Thoughts）后，由于是搜索过程，不是所有道路都能走通，因此需要对每一条路的潜力进行评估（Evaluation）：
- **逻辑落地 (`models.py` + `methods/bfs.py`)**: 运行脚本会将每一个可能的“未来棋局状态”回传给 LLM。模型扮演评委，分析该状态下“曹操”距离逃生口的远近、前方的阻碍数量，然后给出一个评价结果（通常归一化为评分 0~10 的打分或 `certain/possible/impossible` 的分类）。
- 本项目中映射的即是 `bfs.py` 中的 `step_evaluate`：每个当前活着的叶子节点被发送进行 `value` prompt 请求，最后提取对应的分数作为它的权重（priority）。

### 3. 选择与剪枝 (`Select` / `BFS Beam Search`)
探索空间如果随着步数指数爆炸将会消耗惊人的 Token。
- **逻辑落地 (`methods/bfs.py`)**: 每推进一层，BFS 函数将所有分支汇总，随后执行 `greedy` 式（或称作 Beam Search）的裁剪。根据打分结果排序，仅保留前 `n_select_sample` 个最高分节点，果断舍弃剩余低分节点。
- 被选出的“优秀分支”作为新的“当前叶子”，循环回到第 1 步继续被提议和拆解，直到出现“曹操已到达逃生口边界”的状态则停止搜索，回溯链路输出为最优解析解答。

通过这一套 Generate -> Evaluate -> Select 的循环，LLM 就像一位懂得纵览大局的深思熟虑的棋手，通过 ToT 构建了多路径试错树，有意识地朝最终目标逼近。
