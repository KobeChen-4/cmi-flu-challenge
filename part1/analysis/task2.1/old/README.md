# old/ — superseded task 2.1 notebooks

移入日期 2026-09-17。这些文件**不再运行**，留着只是为了对照。

```
02_scale_and_traps.ipynb                 一个文件问了三个问题（尺度 / 迁移性 / 陷阱）
03_build_predictors.ipynb                构建 + 验证 + 讲解 + 决策记录，四件事混在一起
04_imputation.ipynb                      四个 arm 的比较；逻辑本身可用，结构要重做
imputation_arms.csv                      04 的输出
01_target_definition.pre-2026-09-17.ipynb    01 加第 4 节之前的快照
01_target_definition.2026-09-17-with-section4.ipynb
                                             加了第 4 节（替代株扫描）的版本
```

## 2026-09-17 晚：01 整个重写

读完 Kaggle discussion 后，01 的核心结论被推翻了两处：

**一、「literal target 不可建」是错的。** 01 第 1 节自己打印了
`people with at least one of the three: 903`，下一格却写成
"Not thin — absent"。当时只看了「集齐三株 = 0」。组织方（741246）明确说训练标签
就该按 2025 三株构造，有几株算几株。

**二、第 4 节那套替代株分层作废。** 组织方（738561）说 `virus_in_vaccine`
编码的是 exact preparation 不是 component identity，`_cell` 行永远是 0/unknown
是设计如此；参考表 2024-25/2025-26 只列了细胞版、漏了鸡胚版，下一版会补。
我当时评为「无争议」的两例（SDY3010 `A/Perth/16/2009_cell`、2024_UGA
`A/Massachusetts/18/2022`）两例都站不住。

详见 vault `engineering/Ay_CMI-Flu/task-2.1-note.md`。
新的 01 是 `01_target_candidates.ipynb`，问的是「y 能是什么」，列出三个候选
（A 本季成分株 / B 2025 三株 / C 按谱系槽位）并各自量覆盖，不选。

为什么重做：见 vault `engineering/Ay_CMI-Flu/task-2.1-note.md` 和
skill `working-guideline`。核心是一个文件只回答一个问题，
文件里出现的数字必须由这个文件算出来。

`02` 和 `03` 里有几段结论是**在别处测的、只在 markdown 里复述**的
（三价对齐 +0.5481 vs +0.5327、UGA 身份验证四项检查），
重做后这些不进 notebook，只留 vault。
