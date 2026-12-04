# 当前结论（midterm）

CSE 611 · Budgeted, Break-Even-Aware Physical KV-Cache Compaction
更新于 2026-10-29。完整数字、表格和复现方式见 `RESULTS.md`，本文只汇总结论。

## 实验设置

- 硬件与模型：RTX 5090（32 GB），Qwen2.5-1.5B-Instruct FP16（28 层，2 个 KV head，head_dim 128）。
- 数据：SWE-smith agent 轨迹，每个场景 48 个 session。
  - S-agent：多轮，每轮 prefill 后压缩，再 decode。
  - S-single：同一轨迹合并成一个长 prompt，压缩后 decode 192 个 token。
- Eviction：budget 1024 token；prefill 结束时做 SnapKV（窗口 64，平均池化核 5），decode 时做 H2O（保留最近 128 个）。
- Compaction 在 GPU 上真实执行：fp16 页池，页表按 (request, layer, kv_head) 维护。每次 compaction 用一次批量拷贝把 victim 页里的存活 token 搬进同一条 stream 的空洞，再释放 victim 页。
- 公平性：所有超参数只在 10 个 dev session 上调；E4–E6 在 38 个 test session 上报告，每格 3 个到达顺序 seed。

## 一句话结论

在 multi-turn agent 场景中，eviction 留下的空洞足以让不做 compaction 的系统死锁，在 GPU 上搬运数据的代价又极低。所以重点是"做不做 compaction、什么时候做"，而不是"用哪个精巧的策略"。我们的预算化策略（Ours）在 S-agent 中是搬运量最少的在线策略，但优势很小，而且它在 S-single 中失效。

## C1：空洞从哪来、有多少（E1）

1. **S-agent 有 27.4% 的页可回收**（页大小 16，append-only，session 后半段均值），超过预先定的 10% go/no-go 门槛。
2. **空洞主要来自 prefill 压缩。** 只回放 decode 阶段的 eviction 时，S-agent 只剩 7.9%，S-single 只剩 1.1%。prefill 压缩产生 1217 万次 eviction，decode 阶段只有 177 万（S-agent）和 26 万（S-single）次。
3. **S-single 并不是"没有浪费"的对照组。** SnapKV 压缩之后，后半段有 45.3% 的页可回收。旧版报告的 1.2% 是 trace 记录 bug 造成的。
4. **slot reuse 只能部分补救。** S-agent 从 27.4% 降到 17.5%，S-single 几乎不变（45.3% → 44.3%）。原因是每步只写入一个 token，填不满成批产生的空洞。
5. **页越大，碎片比例越高**：页大小 16 / 32 / 64 对应 27.4% / 32.1% / 36.1%。

图：`figures/e1a_reclaimable_curve.png`、`figures/e1_reclaimable_bar.png`

## C2：compaction 有多贵（E2）

1. **成本模型 cost(n) = a + b·n 成立。** a ≈ 3.5 µs，就是一次 kernel launch，和页大小无关。b 与页的字节数成正比，和带宽上界 2·page_bytes / 1518 GB/s 相差 1–3%。
2. **一次 compaction 远小于一个 decode step。** HF decode step 为 6.5–7.0 ms（batch 1–32），搬 1024 个 slot 只要 7 µs。E4 中 compaction 占 step 时间的比例，S-agent 最多 0.50%，S-single 的在线策略最多 0.90%。
3. **物理布局不影响 attention 速度。** 分散布局和连续布局的耗时比是 0.999–1.002。所以 compaction 换来的只有内存和并发，不会让 attention 变快，对应 proposal 中的风险 2。
4. 把拷贝放到另一个 stream 并行反而慢 5%：拷贝量太小，延迟主导，并行省不下时间。

图：`figures/e2_copy_cost.png`、`figures/e2_breakeven.png`

## 正确性（E3）

compaction 是无损的。

- 单元测试：随机做 eviction 和 compaction，检查页表不变量、payload 逐位一致、分页 attention 与 dense 参考一致，最大误差 2.4e-7。
- 端到端：Qwen 的 KV cache 放在页池中，每 4 步做一次 compaction，96 个 greedy token 与不做 compaction 时完全一致，logits 最大差 0.047（FP16 舍入）。
- 回放中每次 compaction 后都抽查，E4 共 539,812 次检查，全部通过。

## C3：策略对比（E4–E6）

### S-agent（`figures/e4_main_s-agent.png`）

1. **compaction 只在一个窄区间内是必需的。** 池小于等于最小占用的 1.3 倍时，Never 在 3 个 seed 中全部死锁；从 1.4 倍起，不做 compaction 也能全部完成。
2. **只要做 compaction，各策略的吞吐就没有差别。** 所有能完成的策略都是 38/38，goodput 都在 1.913–1.922 sess/s。拷贝太便宜，唯一能区分策略的是搬运量。
3. **Ours 是搬运量最少的在线策略，但领先不多。** 池为 1.1–1.3 倍时，Ours 每 1k token 搬 2.0–2.1 MB，比 Eager-per-turn（2.30 MB）少 8–13%，比 Every-step、Threshold、Periodic 少约 35–39%，比 Oracle（1.27 → 0.46 MB）多 1.7–4.3 倍。
4. **Ours 的压力门控停得不够早。** 池为 1.4–1.5 倍时 Never 已经能完成，Ours 还在搬（1.92 / 0.95 MB/1k，Oracle 只有 0.20 / 0.07）。池达到 1.7 倍及以上时，Ours 完全停止搬运；Eager-per-turn 无论池多大都固定搬 2.30 MB/1k。
5. **DiffKV 式的 Eager-per-turn 是很强的基线**：池为 1.1–2.0 倍时全部完成。

### S-single（`figures/e4_main_s-single.png`）：Ours 的失效场景

1. **compaction 在这里直接提高吞吐。** 池为 1.2–1.7 倍时，Eager-per-turn 和 Every-step 约 46–47 sess/s，平均并发约 31；Never 约 27 sess/s，并发约 17。不压缩时，压缩留下的空洞要等 session 结束才能释放，新 session 进不来。
2. **Ours 在这个区间一次都没有触发**，结果和 Never 完全相同，比 Eager-per-turn 低 42%。
3. **原因已经验证。** 池为 1.2 倍时，池使用率最高只有 0.917，没有达到 0.95 的启动水位；但在 211 步中有 87 步，下一个 session 因为页不够而无法接纳。Ours 的压力信号只看占用率，不看接纳需求；水位阈值又只在 S-agent 的 dev 集上调过。

### 负载扫描（E5，`figures/e5_load.png`）

1. **高负载时，decode 阶段的 compaction 是必需的。** 到达间隔为 0–20 步时，Eager-per-turn 在 9 次运行中死锁 8 次，Never 全部死锁；Every-step、Ours、Oracle 全部完成。
2. Ours 和 Every-step、Oracle 基本重合，只有间隔 20 步时低 4%（1.68 对 1.75 sess/s），原因同样是水位推迟了 compaction。
3. **负载变轻后，各策略趋于一致**：间隔大于等于 40 步时都能全部完成，间隔 160 步时连 Never 也能完成。
4. P99 token 间隔一直在 6.7–6.9 ms，反映的是 batch 大小，不是 compaction。

### 消融（E6，`figures/e6_ablation.png`）

1. **关掉任何一个组件都不会死锁。** 6 个组件全部关掉也能 38/38 完成，只是搬运量升到 5.69 MB/1k（完整策略为 2.11）。
2. **真正起作用的只有两个组件**：压力门控（关掉后搬运量 +79%，2.11 → 3.78）和"最少搬运优先"的 victim 选择（关掉后 +40%）。
3. **break-even 门控、byte cap、跳过快结束的 session 这三个组件不起作用**，关掉后搬运量变化不超过 0.01 MB/1k。拷贝太便宜，break-even 门控从不拒绝；调出来的 byte cap 从没被触到。
4. **hysteresis 起反作用**：关掉后搬运量反而降低 16%。
5. **剩余长度怎么估几乎无所谓**：保守先验、真实值、±50% 噪声，结果都在 2.06–2.11 MB/1k。
6. 页大小为 16 / 32 / 64 时，Ours 都比 Eager-per-turn 少搬 13% / 13% / 25%。

## 过程中发现并修正的问题

第一版实现有几个 bug，修正后好几条原来的结论被推翻，所以我们按修正后的实现重跑了全部实验：

- trace 中每轮的 prefill/decode 记录错位，回放丢掉了 42% 的 S-agent token；
- 策略收到的 phase 永远是 decode，Eager-per-turn 从没触发过；
- 没有真正的 GPU 页池，计时拷贝的数据和 compaction 无关；
- 端到端正确性测试先打乱再还原，不可能失败；
- 在线策略读取了 session 的真实剩余长度。

被推翻的旧结论包括："S-single 只有 1.2%，与 S-agent 差 28 倍""Ours 比 Every-step 少搬 25 倍""Eager-per-turn 等同于 Never""victim selection 和 hysteresis 缺一个就死锁"。逐条对照见 `RESULTS.md` 第 0 节和第 8 节。

## 局限

1. step 时间中模型前向的部分来自 E2 实测的 HF step 时间，按 batch 大小插值，不是端到端运行；页池、接纳、eviction 和每次 compaction 都在 GPU 上真实执行。
2. 用死锁代替了 preemption。真实的 serving 系统会 swap 或重算卡住的 session，所以 1.4 倍以下的绝对数字会变。
3. 页表按 (layer, kv_head) 维护，和 vLLM 一个 block 存所有 head 的布局不同。
4. 只测了一个模型、一个 budget（1024）、38 个 test session、3 个 seed。
5. SnapKV/H2O 的分数会跨轮累加。

## 下一步

1. **给 Ours 加接纳触发**：下一个 session 因为页不够无法接纳时也做 compaction。S-single 的失效和 E5 中 4% 的差距都指向这个原因。改完要在 dev 集上重新调参，并同时重跑 S-agent，确认搬运量的优势还在。
2. 删掉三个不起作用的组件，把 hysteresis 改为默认关闭，简化策略。
3. 用 roofline step 时间做分母，测 compaction 成本的敏感性。
4. 增加 budget（2K、4K）和第二个模型的敏感性测试。
