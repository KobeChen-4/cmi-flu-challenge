# cmiflu.py 特征表独立验证 — Task 1.1 / 1.2（2026-09-08）

_验证方法：不 import `cmiflu.py`，只按官方任务表 `Prediction tasks (1).xlsx` 的定义（`analyte=IP10`、`name=Classical_monocytes`、"Pre-vacc = 任何基线时点 + 官方 pre-vacc 平均值"）从原始 tsv 独立写一套构建代码（`independent_build.py`），生成 1.1 / 1.2 两张特征表，与 `analysis/data_preview/task1.1_features.csv`、`task1.2_features.csv` 逐行逐列逐格对比。所有数字都是实测。_

## 一句话结论

**该放进去的 study 和列一个都没被磨掉。** 两个任务的行集合（127 / 81 人）、列集合（94 / 25 列）、标签 y、目标同款基线（`cyto_IP10`、`flow_Classical_monocytes`）、人口学、疫苗史列，独立重建后与现有 csv **逐格相同**。1.1 的最终模型（IP10 + age + sex）和 1.2 的最终模型（Classical_monocytes + age + sex，76 人）用到的每一个输入都验证一致。

出入集中在**flow 的非目标列**：`cmiflu.wide()` 按 `name` 合并、忽略 `population_definition`，把不同 gate 平均成一列，并且在官方 Pre-vacc ≠ 原始 draw 均值的格子里算出第三个数。这些列没有进最终模型，但 1.2 handoff 里"LJI 侧也有、因而可用"的 7 个 flow 列，除 `Classical_monocytes` 和 `T_cells` 外都不是和 LJI 同一个细胞群。另有两条不属于特征表本身、但下游应知道的事：cmiflu.py 现在读旧版 `investigations.tsv`，跑 `build_all_features.ipynb` 复现不出磁盘上的 1.1 csv；SDY296 和 SDY301 有 26 个人是同一批人，1.2 的"两折 LOSO"实际是同一队列的两季。

## 1. 源头筛选逐项核对（这是你最担心的一层）

| 筛选点 | cmiflu.py 的做法 | 原始数据实测 | 结论 |
|---|---|---|---|
| 基线时点 | 硬编码 `BASELINE = [Pre-vacc, 0, -14, -7, -5, -21]` | 6 个 assay 文件全部 timepoint 取值：public cytokine {0, 1, Pre-vacc}；public flow {-21, -7, -5, 0, 1, 7, Pre-vacc}；public serology {0, 28, 90, 365, Pre-vacc}；LJI 三个文件 {-14, 0, Pre-vacc} | 没有列表外的基线标签，**无遗漏** |
| 1.1 标签 | `analyte == "IP10"` 精确匹配，需同时有 `Pre-vacc` 和 `1` | 4 个 cytokine study 都叫 `IP10`，无 IP-10/CXCL10 变体；127 人有 D1，127 人有 Pre-vacc，且 Pre-vacc 与 day 0 逐格相等 | **127 人完整** |
| 1.2 标签 | `name == "Classical_monocytes"` 且 `timepoint == "1"` | 有 D1 flow 的 study 共 7 个（SDY296/301/416/180/80/1086/224）；SDY180、SDY80、SDY1086、SDY224 在 `name` 和 `population_definition` 里都**没有任何** mono/CD14 群体 | **81 人完整**（SDY296 36 / SDY301 40 / SDY416 5） |
| 非流感臂 | 正则 `Saline|Pneunomax|Placebo` 只看 `arm_name` | 独立实现同时查 `arm_description` 和 `vaccine` 列 | 1.1 同样的 16 人（全在 SDY180）；1.2 零人。**一致** |
| `drop_empty` | 删全空列 | 独立表与现有表列集合完全一致 | **没有删掉任何有数据的列** |
| 其它 assay | RNA-seq / bulkBCR / HLA 不进表 | 对 7 个文件直接 grep 这 7 个 study 的 participant_id：**0 命中**；HLA subject 交集 0 | 结构性缺失，不是代码漏掉 |
| LJI 侧 | 76 个 LJI 特征列 | 1.1 表里有 32 个，1.2 表里有 8 个 | 训练 study 没测，数据限制 |

## 2. 逐格对比结果

**Task 1.1**（127 × 94）：82/94 列逐格相同，包括 y、全部 62 个 `cyto_`、5 个 `sero_`、人口学、`vax_*`、`is_flu_arm`。12 个 `flow_` 列有差异，其中 7 列只是 ≤5e-6 的舍入（源文件的 Pre-vacc 保留 4 位小数，cmiflu 的均值不舍入）；5 列有真实差异，共 18 格：`flow_CD4_T_cells` 3、`flow_CD4_Tcm` 4、`flow_CD4_Tem` 2、`flow_CD8_T_cells` 8、`flow_Th1` 1，最大相对差 0.97。全部来自 SDY180 —— 它的 12 个 `name` 每个下面挂 2–5 个不同 gate。1.1 的 feature_screen 早已把 flow 列筛掉，**对 1.1 提交无影响**。

**Task 1.2**（81 × 25）：20/25 列逐格相同，包括 y、`flow_Classical_monocytes`（81/81）、`flow_T_cells`、5 个 `sero_`、人口学、`vax_*`。5 列有差异：

| 列 | 真实差异格数（/81） | 每人基线下 ≥2 个 gate 的人数 | 最大相对差 |
|---|---|---|---|
| `flow_CD4_T_cells` | 1 | **81** | 0.91 |
| `flow_CD8_T_cells` | 17 | 17 | 0.59 |
| `flow_Conventional_DCs` | 28 | 18 | 0.89 |
| `flow_Tfh__CXCR5plus_CD4_T_cells` | 24 | 5 | 0.96 |
| `flow_Th1_CXCR3plus_CD4_T_cells` | 13 | 2 | 0.99 |

注意 `flow_CD4_T_cells` 只有 1 格数值不同，但 81 人全部是两个 gate 的平均——因为独立版按官方 `name=` 约定建的对照列也在平均，数值对比抓不到这一层。语义问题要看 `population_definition`：

```
SDY301  CD4_T_cells = Singlets/WBC/Lymph/CD3/CD4/DR            中位 16.6 cells/µl   (HLA-DR+ 活化 CD4)
                    + Singlets/WBC/Lymph/CD3/CD4/TH/1-17/DR    中位  3.1 cells/µl   (Th1-17 活化亚群)
SDY301  T_cells     = Singlets/WBC/Lymph/CD3                   中位 1452 cells/µl
2025LJI CD4_T_cells = CD3+CD14-CD19-CD4+CD8-                   全部 CD4 T
```

一个"CD4 T 细胞"只占 T 细胞 1% 是不可能的，所以 SDY296/301 的 `CD4_T_cells` 根本不是 CD4 T 细胞总量，而是两个活化亚群的平均；LJI 的同名列是 CD4 T 总量。`CD8_T_cells` 更差：SDY296 的 CCR6+/CXCR5+/DR+ 三个亚群分布在不同的人身上（12/26/22 人，17 人身上有两个以上被平均），同一列里不同人装的是不同东西。`Conventional_DCs` 同理（CD2/CD40+/CD86+）。**1.2 handoff 把这 7 列列为"LJI 侧也有、因而可用"，其中 5 列与 LJI 不是同一细胞群**——"加特征买不到东西"那张表实测的是噪声。最终模型没用它们，所以提交不受影响，但这个结论应改写。

## 3. `wide()` 的第二个问题：Pre-vacc 不总是 draw 的均值

log.md 2026-09-05 (1) 记"Pre-vacc 重复计数数学上恒等，LJI/SDY296/SDY301 实测差 0"。恒等的前提是文件里的 Pre-vacc 恰好等于文件里出现的原始 draw 的均值。当时只验了 `Classical_monocytes`（确实为 0），但对 public flow 全部 (人 × gate) 做同样检查：**6905 格里 973 格不等**（SDY404 741、SDY296 114、SDY180 70、SDY301 39、SDY1086 9）。典型形态：

```
SDY296.SUB122716  Tfh (TFH/1-17/DR)   day0 = 0.2231   Pre-vacc = 0.1116   (= day0 / 2)
                                       cmiflu mean{Pre-vacc, day0} = 0.1674  <- 第三个数
```

官方 Pre-vacc 像是"按计划 draw 数除"（-7 缺失时仍除以 2），cmiflu 把它和原始 draw 再平均，得到既不是官方值也不是 draw 均值的数。SDY404 的 741 格是另一回事（Pre-vacc 与 day0 差百倍，像量纲错位），不在 1.1/1.2 里。对 1.1/1.2 的目标基线列无影响；对上表那 5 列是差异来源之二。

## 4. 两条特征表以外、但下游应该知道的事

**4a. cmiflu.py 复现不出磁盘上的 task1.1_features.csv。** 现在的 cmiflu.py（220 行原版，log 09-05 (3) 回滚）读 `investigations.tsv`（旧），而磁盘上的 1.1 csv 是 09-04 用 `_260821` 版建的：SDY56 的 `vaccine_season` csv 里是 2010，现跑出来是 NaN，60 格不同。1.2 csv 逐格可复现。对 1.1 模型无影响（SDY56 的 `vax_*` 两版都是 NaN，模型也不用它们），但 `build_all_features.ipynb` 再跑一次会静默改写 1.1 csv。where-to-start 里"cmiflu.py still reads the old names"这句是对的，log 09-05 (2) 说加了 `UPDATED` 重定向、(3) 回滚——现在磁盘上没有重定向。

**4b. SDY296 和 SDY301 有 26 个人是同一批人。** 1.2 训练的 76 行只有 **50 个不同的 subject**；SDY301 的 40 人里 26 人在 SDY296 里也有（前一季），年龄字段两季完全相同。1.1 handoff Trap 6 写"574 subjects appear in several seasons — but none of them are in our four studies"，那是 1.1 的四个 study 验的，到 1.2 不成立，而 1.2 handoff 和 01/02/03 三个 notebook 都没有提。实测同一人两季 Spearman：基线单核 +0.53，D1 单核 +0.80。分开看基线→D1 的 rho：SDY296 共享 26 人 +0.61 / 独有 10 人 +0.75；SDY301 共享 26 人 +0.82 / 独有 14 人 +0.70——**LOSO 分数没有明显被抬高**，但"两个 study"实际是同一 Yale 队列的两季，`02_baseline` 里"bootstrapped over subjects"把 76 行当独立样本，有效 n 是 50。提交说明里的"跨 study 泛化"要降级为"跨季"。

**4c. SDY416 的 5 个 D1 标签来自 4 个不同 gate**（hCD14+/hCD14 × hFCGR3A+/hFCGR3A × hCD2/hCD40 各种组合），单位还是 `ul`。在单位问题之前，这 5 个 y 就不是同一个量。`01_integrate` 已排除 SDY416，这条只是补充第五个理由。

## 5. 建议的改动（按值得做的顺序）

1. **让 `read()` 指回 `_260821`**（或把 1.1 csv 用旧文件重建），二选一，让 `build_all_features.ipynb` 的输出与磁盘一致。一行映射即可。
2. **`wide()` 对 flow 加两个断言**：同一 (participant, timepoint, name) 只允许一个 `population_definition`；同一 study 内一个 `name` 只允许一个 `unit`。违反就报错而不是平均。取值改为优先用文件自带的 `Pre-vacc` 行，只在没有时才对原始 draw 取均值——这样 §3 的第三个数就不会出现。
3. **1.2 handoff 补记 26 人重叠**，并把 `02_baseline` 的 bootstrap 改成按 subject 重抽。
4. 1.2 handoff"LJI 侧也有、因而可用"的 12 列改写：`flow_Classical_monocytes`、`flow_T_cells`、`sero_hai_California`、age、biological_sex 是同一个量；其余 5 个 flow 列与 LJI 不是同一细胞群（`vaccine_season` 在 LJI 内恒为 2025，`vax_*` 本次未核）。
5. 2.2 / 2.3 建议用同一套 `independent_build.py` 思路再验一遍——它们的 study 集合完全不同，`is_flu_arm` 正则漏掉的 H5N1 / "TIV control group"（SDY3427）、SDY311 的 "flow_cytometry control samples" 都在那边。

## 附件（`analysis/data_preview/verify_independent/`）

`independent_build.py`（独立构建，英文注释）、`compare.py`、`indep_task1.1_features.csv`、`indep_task1.2_features.csv`（多出的 `flowfull_*` 列按 name‖definition‖unit 拆开，用来看谁被平均了）、`compare_task1.1.csv`、`compare_task1.2.csv`（逐列差异统计）、`flow_diff_explained_task*.csv`（每列差异的原因分解）、`prevacc_mismatch_flowfull.csv`（§3 的 973 格清单）。
