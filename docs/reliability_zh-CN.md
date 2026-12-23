# 从概率校准到人工复核策略

[English](reliability.md) · **简体中文**

校准衡量概率与实际正确率是否一致。复核策略还要看模型能否把容易出错的样本排在后面。温度缩放可能改善 NLL，同时让 ECE 或自动处理效果变差。可靠性报告独立于排行榜的官方评分。

## 复用已有评测

先按客户、对话或媒体来源分组，确保各组不与训练集重叠。若复用已评测的公开基准，请注明这是回顾性分析，在查看结果前固定分组种子。

先按[使用指南](quickstart_zh-CN.md)完成一次原生 Valen 的完整 JevBench 评测。保留 `JEVALKIT_DATA_ROOT` 环境变量和本地权重。JevBench 的 `meta.group_id` 将关联任务归到同一组。以下离线工具只依赖 Python 标准库。请随运行结果保存 `recipe.json`，协议变化时同步更新。

```bash
echo '{"benchmark":"JevBench","prompt":"original","grouping":"meta.group_id"}' > recipe.json
jeval reliability-export "$JEVALKIT_DATA_ROOT/results/Valen-Decision-1.5-0.8B/JevBench" \
  --root "$JEVALKIT_DATA_ROOT" --role unassigned \
  --protocol recipe.json --group-namespace jevbench-v1 \
  --group-by meta --output raw.json

jeval reliability split raw.json --seed my-frozen-seed --output cache
jeval reliability pipeline \
  --calibration-cache cache/calibration.json \
  --policy-cache cache/policy.json --test-cache cache/test.json \
  --output evidence
```

默认的 `--group-by meta` 需要每条记录都有 `meta.group_id`。纯文本可以用 `normalized-state` 忽略大小写与空白差异，但它无法识别所有近似重复。三个分区和各模型必须使用相同的分组命名空间。

如果已有三份相互独立的结果，可分别用 `--role calibration`、`policy`、`test` 导出。导出器检查覆盖范围与数据哈希，保留失败记录，拒绝重复校准。软标签不会被强行转为硬标签。概率为正时可用 `softmax(log(p)/T)` 重放。若四舍五入后出现零概率，需用 Valen 的 `python -m valen.reliability_collect` 采集原始 logits。

## 拟合温度、固定阈值、评测

上面的 `pipeline` 会完成全部步骤。如需单独选择一项策略，可以分别执行以下命令。

```bash
jeval reliability fit cache/calibration.json --output temperature.json
jeval reliability select cache/policy.json --calibration temperature.json \
  --max-error 0.05 --min-accepted 30 --output policy.json
jeval reliability report cache/test.json --calibration temperature.json \
  --policy policy.json --output single-policy
```

默认在有效校准题上拟合一个标量温度，在 `[0.01,100]` 内最小化平均 NLL。`--per-type` 按 Choice、Score、Noul 分开拟合，重放时遇到缺少温度的题型会报错。失败题不参与概率指标，仍计入覆盖率和硬标签准确率的分母。

在验证集上，候选阈值必须满足最低接受数和错误率 Wilson 95% 逐点上界，再选覆盖率最高的阈值。并列样本一并处理。`threshold=null` 表示全部复核。测试集只用于评估。这个上界没有校正多次筛选、组内相关性和分布变化，不能保证线上错误率。

`pipeline` 默认评估 1%、2%、5%、10% 四档目标，可重复传入 `--max-error` 自定目标。`calibration.json` 保存温度和数据指纹，`policy-*.json` 保存阈值，`report.json` 汇总校准前后的 NLL、Brier、ECE、Score MAE/RPS、失败数和风险覆盖率。另有 CSV 和 SVG 图表。

ECE 使用最大候选概率和 15 个等宽区间。API 的 `confidence` 表示集中程度，JevBench 官方 ECE 单独使用 10 个区间。纯软标签参与 NLL、Brier 和 Score 指标，计算准确率和 ECE 还需要硬标签。覆盖率分母是所有符合条件的硬标签题，错误率分母是接受的题。仅比较覆盖范围和失败口径一致的 AURC。

## 在原生 Valen 适配器中加载温度

下面的完整重跑用于验证参数加载，含参与拟合的数据。请用 `evidence/report.json` 中独立测试分区的结果判断校准效果。

```bash
jeval run --model Valen-Decision-1.5-0.8B --data JevBench --output calibrated-run \
  --option model="$JEVALKIT_DATA_ROOT/models/Valen-Decision-1.5-0.8B" \
  --option calibration=evidence/calibration.json \
  --option calibration_protocol=recipe.json
```

适配器校验模型、版本、后端、精度、协议指纹和已绑定文件的哈希，启用校准后拒绝请求覆盖温度。协议应记录实际使用的提示、候选、标签、媒体和分组版本。数据分布或推理设置变化后需重新拟合。[历史 BANKING77 研究](https://github.com/Valen-Team/Valen/tree/main/evaluation/reliability)使用留存的运行记录，JevBench 需单独拟合。

## 缓存协议 v1

JSON 缓存包含 `schema_version`（1）、`role`（`unassigned`、`calibration`、`policy` 或 `test`）、`identity`、`dataset`、`group_namespace` 和 `rows`。`identity` 保存模型、版本、后端、精度、`protocol_sha256` 和 `artifacts_sha256`。

每行需要唯一的 `id`、稳定的 `group_id`、题型 `type`、有序的 `candidates`、归一化 `target` 和 `status`。成功行还需同序的有限 `logits` 或严格为正且归一化的 `probabilities`。`gold` 可记录独立的硬标签。工具会检查分区之间的分组哈希重叠，训练集污染和语义重复仍需另行排查。

仅用汇总报告即可检查指标计算并重绘图表。核实原始输入还需要保留预测及其哈希。

```bash
jeval reliability audit evidence/report.json --output checked-figures
```
