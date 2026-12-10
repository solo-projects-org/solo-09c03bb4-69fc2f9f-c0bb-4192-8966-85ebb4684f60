# DPO 多机微批协调 API（DPO Coordinator）

面向**多机 / 多 worker 微批汇总变长偏好对**的 DPO 协调服务：维护无偏置的
`V×D` 当前权重与参考权重，按“开步（对号集 + β + 学习率）→ 收微批 →
评估 / 提交 / 中止”的状态机工作，保证补齐掩码不泄漏、梯度按全步对均摊、
重传单计、步内参考冻结、非法/冲突输入拒收且原状不变。

纯 Python 标准库 HTTP 服务 + NumPy 分块数学；提供 Dockerfile 与
Docker Compose（`mem_limit: 128m`，同时监听 `8080` 与 `8000`）。

## 1. 数学约定（与题面锚点逐位核对）

权重 `W ∈ ℝ^{V×D}`（行=词号，列=隐维），无偏置。位置 `j` 的隐向量
`h_j ∈ ℝ^D`、词号 `t_j ∈ [0,V)`、掩码 `m_j ∈ {0,1}`。

* 位置 logits：`z_j = W · h_j`（即 `z_{j,v} = Σ_d W_{v,d} h_{j,d}`）。
* 回复分（只统计有效位）：

  ```
  S(W; h, t, m) = Σ_{j: m_j=1} [ z_{j,t_j} − log Σ_{v=0}^{V-1} exp(z_{j,v}) ]
                = Σ_{j: m_j=1} log_softmax(z_j)[t_j]
  ```

  `m_j=0` 的位**不参与前向、反向与指纹之外的任何计算**，因此增删零掩码位
  结果不变（无 padding 泄漏）。

* 偏好对相对参考分差：

  ```
  Δ = (S_chosen(W) − S_chosen(W_ref)) − (S_rejected(W) − S_rejected(W_ref))
  ```

* 损失（β 为**外层乘子**，即题面“β 乘胜负相对参考分差的负对数 sigmoid”）：

  ```
  L = β · (−log σ(Δ)) = β · softplus(−Δ)
  ```

* 单对梯度 `g_p = ∂L_p/∂W`（参考权重固定）。开步声明 `N` 个对号；微批到达时
  逐对累计 `Σ_p g_p`，提交时按**全步声明对**均摊并做普通梯度下降：

  ```
  W_new = W − lr · (1/N) · Σ_{p=1..N} g_p
  ```

锚点：`W0 = W_ref = [[1000,0],[0,0]]`；胜方有效位 `h=[1,2], t=0`，附零掩码位
`h=[9,9], t=1, m=0`；败方 `h=[0,2], t=1`；`β=lr=1`，连跑两步：

| 步 | 损失 | `W[0,1]` |
|---|---|---|
| 1 | 0.6931471806 (= ln2) | 0.5000000000 |
| 2 | **0.2138249429 → 0.213825** | **0.8391249675 → 0.839125** |

服务默认以 float64 分块计算（权重/梯度亦为 float64），锚点第二步实测
`loss=0.2138249429`、`W[0,1]=0.8391249675`，与题给值逐位一致。前向在
log-softmax 不变性下按列下界平移权重行（`w - w.min(axis=0)`），因此当权重
行带有巨大公共偏移（如 `1e18`）或提交极小学习率（如 `1e-7`）的微步时，
delta 仍不丢有效位：`[[1e18,10],[1e18,0]]` 起按题面锚点提交一步后，
无状态评估得到 `delta=4e-7`（误差 ≤1e-12）。如需完全使用 float32 路径可设置
`dpo_coordinator.math_core.COMPUTE_DTYPE = np.float32`（精度会下降，锚点仍
在 1e-5 内）；自检的有限差分显式使用 float64。

## 2. 启动

### Docker Compose（推荐）

```bash
cd /workspace
docker compose up --build -d
docker compose ps                 # healthcheck 转 healthy
curl -s http://127.0.0.1:8080/health
```

* 端口：`8080`（主）与 `8000`（兼容常见约定）均映射到宿主；
* 容器内存上限 `128 MiB`（`docker-compose.yml` 中 `mem_limit`）；
* 构建时优先使用 `vendor/numpy-2.4.6-cp311-...whl` 离线安装，不匹配平台时回退 PyPI；
* 健康检查：`GET /health`。

### 本地直接运行（开发/验证）

```bash
python3 -m pip install -r requirements.txt   # 仅需 numpy
python3 -m dpo_coordinator                     # 监听 0.0.0.0:8080,8000
# 或：DPO_PORTS=18080 python3 -m dpo_coordinator
bash scripts/run_local.sh
```

环境变量：`DPO_HOST`（默认 `0.0.0.0`）、`DPO_PORTS`（逗号分隔，默认
`8080,8000`；`DPO_PORT` 单端口也兼容）、`DPO_LOG_LEVEL`、`DPO_BLAS_THREADS`
（默认按 cgroup CPU 配额自动设置 BLAS 线程数，上限 8）。

## 3. HTTP API

基址 `http://127.0.0.1:8080`，所有请求/响应均为 JSON（二进制微批除外）。
`GET /` 返回机器可读端点清单（`Accept: text/html` 时返回状态页）。

### 3.1 健康与状态

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | `{"ok":true,"status":"ok","phase":"idle\|open","V":..,"D":..}` |
| GET | `/api/v1/state` | 全局状态：阶段、权重形状、当前步摘要、累计计数 |
| GET | `/api/v1/steps` | 当前步 + 最近历史摘要 |
| GET | `/api/v1/steps/{sid}` | 单步状态（声明对、已收对、缺失对） |
| POST | `/api/v1/reset` | 清空步/历史/计数（保留权重），便于测试隔离 |
| GET | `/debug/rss` | 服务进程 `VmRSS` 与 `ru_maxrss`（KiB） |

### 3.2 权重（仅空闲可改）

```http
PUT /api/v1/weights
Content-Type: application/json

{"weights": [[1000, 0], [0, 0]]}          # 同时设置当前 W 与参考 W_ref
```

也可分别设置：

```json
{"current": [[...]]}                       # 只设当前权重（参考未初始化时自动复制）
{"reference": [[...]]}                    # 只设参考权重
{"current": [[...]], "reference": [[...]]} # 两者形状必须一致
```

* `GET /api/v1/weights/current`、`GET /api/v1/weights/reference` →
  `{"V":2,"D":2,"weights":[[...]]}`。
* `POST /api/v1/weights/sync-reference`：**空闲时**把当前权重复制为参考权重。
  步内调用返回 `409 step_open`，两者保持不变。

### 3.3 开步

```http
POST /api/v1/steps
{"pair_ids": [0, 1, 2], "beta": 1.0, "lr": 1.0}
```

* `pair_ids`：非空、唯一；元素为 int 或 str（浮点整数也接受，布尔拒绝）。
  对号即全步集合，提交时必须全部到齐。
* `beta`、`lr`：有限非负数值（`lr` 亦接受 `learning_rate`）。
* 已有打开的步时再开 → `409 step_already_open`。
* 权重未初始化 → `409 weights_not_initialized`。
* 成功返回 `201` 与 `step_id`（服务端生成 `st_<hex>`；也可用 `step_id`/`id`
  自带），并回显 `missing_pair_ids`。

### 3.4 收微批

```http
POST /api/v1/steps/{sid}/batches
Content-Type: application/json

{
  "batch_id": "optional",
  "pairs": [
    {
      "pair_id": 0,
      "chosen": {
        "h":        [[1.0, 2.0], [9.0, 9.0]],
        "token_ids": [0, 1],
        "mask":     [1, 0]
      },
      "rejected": {"h": [[0.0, 2.0]], "token_ids": [1], "mask": [1]}
    }
  ]
}
```

回复字段别名（大小写/常见命名均兼容）：

* 隐向量：`h` / `hidden` / `hidden_states` / `vectors` / `embeddings` / `x`；
* 词号：`token_ids` / `tokens` / `word_ids` / `input_ids` / `ids` / `t`；
* 掩码：`mask` / `masks` / `attention_mask` / `padding_mask` / `valid` / `keep`
  （缺省视为全 1）；
* 偏好对角色：`chosen` 别名 `winner/win/positive/chosen_reply/selected`，
  `rejected` 别名 `loser/lose/negative/rejected_reply`；
* 也接受题面简写风格的位置序列：
  `"chosen": {"positions": [[[1,2], 0], [[9,9], 1]], "mask": [1,0]}`，
  或直接把回复写成 `[[h_vector, token_id], ...]`。
* **空回复**（有效位为空）显式允许：`{"h": [], "token_ids": [], "mask": []}`、
  `{"h": [], "token_ids": []}`、`{"positions": []}` 或 `[]`，其回复分为 0、
  梯度为 0；这四种写法在指纹上视为同一内容（见下）。

校验规则（任一不满足 → 整个微批 `400 invalid_input`，**状态不变**）：
`h` 每行长度等于开步时的 `D`；`token_ids` 长度等于位置数且词号在 `[0,V)`；
`mask` 长度一致且元素为 0/1；隐向量有限；对号属于开步集合；同批/跨批
`pair_id` 不与已收内容冲突。另外，若某对的 logits/softmax、损失、delta 或
梯度出现非有限值（数值溢出），同样整批 `400` 且状态不变。

响应：

```json
{"ok": true, "accepted": 1, "duplicates": 0, "merged_pairs": 1,
 "received_pair_ids": [0], "missing_pair_ids": []}
```

**重传去重**：同一 `pair_id` 且内容指纹一致 → 计为 `duplicates`，梯度只单计
一次；同号不同内容 → `409 conflict`，整批拒绝、原数据与累计梯度不动。指纹
只覆盖**有效位**（`mask==1`）的 `(h, token_id)`：增删/改动零掩码位不算内容
变化；`h` 按精确 float64 字节、词号按 int64 参与哈希，任何真实的数值差异都会
判为冲突。**空回复**在 JSON、DPC1 float32、DPC1 float64 下都规范化为同一种
编码（`T=0` 空内容），因此跨格式“空回复重传”计为 duplicate 而非 409。非空
回复若以不同 dtype 传输，float32 量化后的值与 float64 值可能不同——这属于
真实内容差异，会判 409（客户端应保持同一 dtype 重传）。微批为事务：全部对先
校验/计算，再合并；若任一对的分数/损失/梯度非有限，整批 4xx。并发请求由锁
串行化合并，多机同时投递同一对也安全；逐对计算在锁外进行，慢速/停滞的
DPC1 流不会阻塞 `/health`、`/api/v1/state` 或独立评估。

> 大负载请用二进制编码（见 §4），避免 JSON 浮点对象在 128 MiB 容器内膨胀。

### 3.5 评估

步内评估（使用**步内冻结的参考权重**与当前权重；开步期间当前权重不变）：

```http
POST /api/v1/steps/{sid}/evaluate
{}                                              # 评估全部已收对
POST /api/v1/steps/{sid}/evaluate
{"pair_ids": [0, 2]}                            # 只评估指定已收对
```

返回每对的 `loss/delta/chosen_score/rejected_score/chosen_ref/rejected_ref`
与聚合 `loss`（已收对的算术平均）。微批原子合并，在途（未完成）微批不会
出现在评估结果中。

无状态评估任意偏好对（不改任何步状态，使用当前 `W` 与 `W_ref`）：

```http
POST /api/v1/evaluate
{"beta": 1.0, "pairs": [ { ...同上... } ]}
```

### 3.6 提交 / 中止

```http
POST /api/v1/steps/{sid}/commit
POST /api/v1/steps/{sid}/abort
```

* `commit`：若声明对有缺失 → `409 missing_pairs`，响应 `detail` 列出缺失
  对号，步保持打开、已收数据与累计梯度保留；全部到齐后
  `W ← W − lr·(grad_sum/N)`，返回
  `{"status":"committed","n":N,"loss":...,"grad_norm":...,"weights_updated":true}`
  并回到 `idle`（结果进入历史）。
* `abort`：丢弃本步全部数据与梯度，回到 `idle`；对已结束/未知步操作 → 404。

### 3.7 状态码与拒收矩阵

| 情形 | 状态 | error code | 状态是否改变 |
|---|---|---|---|
| 步内同步参考 / 改权重 | 409 | `step_open` | 否 |
| 已有开步时再开步 | 409 | `step_already_open` | 否 |
| 未设权重即开步/同步/评估 | 409 | `weights_not_initialized` | 否 |
| 提交时缺对 | 409 | `missing_pairs` | 否（步仍开） |
| 同对重传内容冲突 / 批内同号冲突 | 409 | `conflict` | 否（整批回滚） |
| 重复开空集/重复对号/β、lr 非法 | 400 | `invalid_input` | 否 |
| 形状/长度/词号越界/掩码非法/NaN 隐向量 | 400 | `invalid_input` | 否 |
| 对号不在声明集合 | 400 | `invalid_input` | 否 |
| 单对分数/损失/梯度非有限（溢出） | 400 | `invalid_input` | 否（整批回滚） |
| 提交时梯度/新权重非有限 | 400 | `numeric_overflow` | 否（步仍开，权重不变） |
| 权重含 NaN/Inf | 400 | `invalid_input` | 否 |
| 未知/已结束 step id | 404 | `not_found` | — |
| JSON 解析失败 / 二进制截断、魔数错、长度失配、尾随字节 | 400 | `invalid_input` | 否 |

服务对任何请求异常都返回 JSON 错误而不退出；异常堆栈写入容器日志。凡在
解析请求体之前就拒收的请求（如重复开步 409、未知路由 404），服务都会按
`Content-Length` 丢弃未读请求体；只有无法在限定时间内排空（对端停滞或提前
断开）时才关闭该连接，已成功消费完整声明长度的连接可继续复用。

## 4. DPC1 二进制微批协议（流式，省内存）

`POST .../batches` 带 `Content-Type: application/octet-stream` 即按 DPC1
解析（小端）：

```
header : "DPC1" | u8 version=1 | u8 dtype_code | u8 reserved=0 | u8 flags=0
       | u32 num_pairs
per pair:
  i64 pair_id
  chosen  : i32 T | i32 D | T*D floats(dtype) | i32[T] token_ids | u8[T] mask
  rejected: same
dtype_code: 0 = float32(<f4>), 1 = float64(<f8>)
```

服务端**逐对流式读取、逐块计算**，不缓存整个请求体；每批只保留一个
`V×D` 的批次梯度累加器。请求体按 `Content-Length` 精确分帧：读取绝不越过
声明长度，因此响应后同一 keep-alive 连接上的下一个请求不会被本请求的字节
污染。以下情形一律 400 且步状态不变：

* 魔数/版本/dtype 错、声明对数或维度为负/越界；
* 读取的数据短于声明长度（截断）；
* 解析完声明对数后，声明的 `Content-Length` 内仍有剩余字节（长度失配）；
* 词号越界、掩码非 0/1、隐向量含 NaN/Inf。

若截断/坏包发生时声明长度内的大部分字节尚未到达，服务会有限度地排空剩余
字节（5s 宽限，超过 256 MiB 直接断开），保证发满声明长度后同连接可继续使用。

Python 客户端可用
`dpo_coordinator.binary.encode_batch(pairs, dtype="<f4")` 编码（见
`tests/verify_scale.py`）。空回复编码为 `T=0, D=0` 后跟空的词号/掩码数组
（读取端也接受 `T=0, D=<step D>`），在指纹上与 JSON 空回复等价。

## 5. 验证

| 脚本 | 作用 | 结果 |
|---|---|---|
| `python -m dpo_coordinator.selftest` | 锚点数值、有限差分梯度、状态机拒收、拆批/换序/重传/掩码不变性、大偏移微步、空回复跨格式去重、非有限值守卫 | 全部通过 |
| `python3 tests/verify_anchor.py` | 黑盒 HTTP 复现题面两步锚点（可 `--base-url http://127.0.0.1:8080` 打 Compose） | 通过，loss=0.2138249429、W[0,1]=0.8391249675 |
| `python3 tests/verify_lifecycle.py` | 36 项 HTTP 契约/拒收/不变性/二进制/18 线程并发去重 | 全过 |
| `python3 tests/verify_robustness.py` | 原始 socket 验证 DPC1 截断/坏包/长度失配/尾随字节/连接复用、停滞流不阻塞状态与独立评估、跨格式空回复去重、非有限值 4xx、大偏移 4e-7 锚点 | 36 项全过 |
| `python3 tests/verify_scale.py` | 4096×64、512 对、长 512、float32 二进制微批（8 对/批）、RSS<128MiB、与独立梯度对账 | **通过**：服务峰值 `ru_maxrss≈97 MiB`、稳态 VmRSS≈62 MiB；512 个微批 HTTP 单批约 1.0–1.5s；提交 W 与客户端独立累计梯度一致 |
| `bash scripts/verify_all.sh` | 依次跑上述除全量规模外的套件 | — |

全量规模（本机 8 CPU、f64 分块 256、64 个微批、`lr=1e-3`）：
服务峰值 `ru_maxrss` **≈97 MiB**（< 128 MiB 上限，稳态 VmRSS 约 62 MiB）；
服务端每个 8 对微批的 HTTP 处理约 1.0–1.5s。提交权重与独立流式累计
梯度一致。`--quick` 为 32 对/长 64 的冒烟。

对已启动的 Compose 服务跑黑盒：

```bash
python3 tests/verify_anchor.py     --base-url http://127.0.0.1:8080
python3 tests/verify_lifecycle.py  --base-url http://127.0.0.1:8080
python3 tests/verify_robustness.py --base-url http://127.0.0.1:8080
python3 tests/verify_scale.py      --base-url http://127.0.0.1:8080 --no-check-gradient
```

（测试客户端 `tests/dpo_client.py` 仅用标准库；二进制/规模脚本需要 NumPy。）

## 6. 目录结构

```
dpo_coordinator/
  __init__.py      # 包版本 + cgroup 感知的 BLAS 线程配置
  __main__.py      # python -m dpo_coordinator 入口
  math_core.py     # 稳定 log-softmax、回复分、DPO 损失、分块解析梯度、指纹
  binary.py        # DPC1 流式二进制编解码
  store.py         # Coordinator 状态机、JSON 容错解析、批事务、去重/拒收
  server.py        # ThreadingHTTPServer 路由与 HTTP 映射、/debug/rss
  selftest.py      # 进程内自检
tests/
  dpo_client.py        # 纯标准库客户端 + 子进程启动器
  verify_anchor.py     # 题面锚点黑盒
  verify_lifecycle.py  # 契约/拒收/不变性/并发
  verify_robustness.py # 原始 socket：分帧/连接复用/停滞流/非有限值/大偏移
  verify_scale.py      # 4096x64 / 512 对 / 512 长 / 128MiB
scripts/run_local.sh
vendor/            # 离线 NumPy wheel（Docker 构建兜底）
Dockerfile  docker-compose.yml  requirements.txt  .dockerignore
```

## 7. 设计要点与权衡

* **冻结参考**：参考权重只在空闲时经 `sync-reference`（或显式 PUT）改变；
  开步期间任何权重写操作都被拒绝，从协议层面杜绝“步内换参考撕裂同步”。
* **单计与幂等**：对号集在开步固定；有效位内容指纹 + 锁内检查使重传同对只计
  一次，冲突即整批拒绝；批事务保证“拒收保原状”。
* **数值稳健**：前向按 `w - w.min(axis=0)` 平移（log-softmax 不变），大公共
  偏移下 delta 仍保留低阶位；默认 float64 计算使 `lr=1e-7` 的微步可见；任何
  非有限的分数/损失/梯度都在合并前拒绝，提交时再校验新权重。
* **顺序无关**：每对梯度独立计算后求和（float64 累加），拆批/换序只改变
  浮点结合顺序（实测 ~1e-19），零掩码位在索引阶段即剔除，增删不影响结果。
* **内存**：不保存任何原始隐向量；微批到达即算完梯度并入累加器；数学按
  位置分块，`(chunk,V)` 临时数组有界；二进制流式解析；服务基线 RSS 约
  36–45 MiB，满规格峰值 < 128 MiB。
* **并发**：`ThreadingHTTPServer` + 单把可重入锁保护状态合并；逐对解析/计算
  在锁外完成，只有短小的合并临界区持锁，因此慢速或停滞的 DPC1 上传不会
  阻塞健康检查、状态查询或独立评估。微批在合并时会按实时状态重新核对重复/
  冲突，并发重复投递仍只计一次。提交以新数组替换权重，在途读者不会看到
  半步更新。
