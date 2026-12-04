# 数据与预测文件格式约定

本文档约定全组共用的 BIO 数据格式、预测输出格式与配置职责，保证数据集、HMM 核心代码、多基线模型与统一评测脚本互相解耦。

---

## 1. 标准 BIO 数据集格式

每个数据集清洗后放在 `data/processed/<dataset>/` 下，编码为 UTF-8，文件拆分以根目录 [config.json](../config.json) 中的 `splits` 为准：

- 必须提供 `train.bio` 与 `test.bio`；若数据集原版没有官方验证集，如 MSRA，`splits.dev` 可设为 `null`，或在预处理时切分 `dev.bio` 后再更新配置
- 每行包含 2 列，以制表符 `\t` 分隔：`字符\tBIO标签`
- 句子之间以**单个空行**分隔
- 非实体统一标为 `O`，实体起始标为 `B-<类型>`，实体内部标为 `I-<类型>`，实体类型名称须与 `config.json` 中对应数据集的 `entity_types` 一致

### 示例

```text
张	B-PER
三	I-PER
毕	O
业	O
于	O
清	B-ORG
华	I-ORG
大	I-ORG
学	I-ORG
。	O

李	B-PER
四	I-PER
在	O
北	B-LOC
京	I-LOC
工	O
作	O
。	O
```

---

## 2. 统一模型预测输出格式

无论是 HMM 还是任意基线模型，在测试集跑完后，统一将预测结果输出到 `outputs/predictions/<dataset>_<model>.pred.txt`，例如：

- `outputs/predictions/msra_hmm_base.pred.txt`
- `outputs/predictions/msra_hmm_opt.pred.txt`
- `outputs/predictions/msra_crf.pred.txt`
- `outputs/predictions/msra_bert.pred.txt`

文件格式为 UTF-8，每行 3 列，以制表符 `\t` 分隔：`字符\t真实标签\t预测标签`，句子之间以**单个空行**分隔：

```text
张	B-PER	B-PER
三	I-PER	I-PER
毕	O	O
业	O	O
于	O	O
清	B-ORG	B-ORG
华	I-ORG	I-ORG
大	I-ORG	I-ORG
学	I-ORG	I-ORG
。	O	O
```

HMM 的初始概率矩阵、状态转移矩阵与发射概率矩阵统一导出到 `outputs/matrices/`。

---

## 3. 实体类别对齐说明

- 不同数据集的实体类型集合不同，例如 Resume 中人名为 `NAME`，Weibo 原版带有 `.NAM` / `.NOM` 后缀。预处理阶段需明确最终写入的类别名并同步到 `config.json`。
- 对于只能识别通用三类实体的现成工具，如 `jieba` 词性标注：
  - 按 `nr -> PER`、`ns -> LOC`、`nt -> ORG` 进行映射，其余词性映射为 `O`；若数据集人名标签为 `NAME`，评测前按对应类别对齐
  - 在细粒度多类别数据集上，报告中单独说明现成工具的类别覆盖范围，并与可训练基线分开对比

---

## 4. 配置职责划分

- 根目录 [config.json](../config.json) 仅维护全组共享的公共契约：随机种子、统一标注体系、目录路径、数据集拆分与实体类型列表。
- 各模型专属超参数，如 HMM 平滑系数与未登录字策略、CRF 正则系数、深度学习学习率与批大小，由对应模块自行在 `hmm/` 或 `baselines/` 内管理，避免多人同时修改根目录配置产生冲突。
