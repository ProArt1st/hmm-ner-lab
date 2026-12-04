# hmm-ner-lab

基于隐马尔可夫模型与维特比算法的中文命名实体识别实验仓库，包含多数据集评测、HMM 模型优化、多基线对比及案例分析。

## 目录结构

```text
hmm-ner-lab/
├── README.md                  # 项目说明与协作规范
├── config.json                # 全局公共配置：数据集路径与类别、随机种子、统一输出目录
├── requirements.txt           # 全员基础依赖
├── requirements-dl.txt        # 深度学习基线专用依赖，按需安装
├── data/
│   ├── scripts/               # 同学 A：数据集下载、转 BIO 与统计图表脚本
│   └── processed/             # 清洗后的标准 BIO 数据集，本地生成不入库
├── hmm/                       # 同学 B：HMM + 维特比核心实现、优化与三矩阵导出
├── baselines/                 # 同学 C：多基线模型实现
├── eval/                      # 同学 C：统一评测脚本与 Case Study 自动筛选
├── outputs/                   # 本地实验产物，不入库
│   ├── predictions/           # 各模型预测文件
│   ├── metrics/               # 评测汇总结果
│   ├── matrices/              # HMM 初始/转移/发射概率矩阵导出
│   └── figures/               # 矩阵热力图与对比图
└── docs/                      # 同学 D：接口约定、PPT 大纲、报告草稿与精选图表
    ├── data_contract.md       # 数据与预测文件统一格式约定
    └── assets/                # 精选入库的最终图表
```

## 环境准备

建议使用 Python 3.10 及以上版本，并在根目录创建独立虚拟环境，下面两种方式任选其一即可：

**方式一：标准 `venv` + `pip`**
```bash
python3 -m venv .venv
# Linux / macOS 激活：source .venv/bin/activate
# Windows 激活：.venv\Scripts\activate
pip install -r requirements.txt
```

**方式二：使用 `uv`（可选，不强制）**
```bash
uv venv --python 3.12
uv pip install -r requirements.txt
```

需要运行 BiLSTM-CRF 或预训练语言模型基线时，再额外安装深度学习依赖：

```bash
pip install -r requirements-dl.txt
# 或：uv pip install -r requirements-dl.txt
```

## 数据与预测格式约定

请全组成员先阅读 [docs/data_contract.md](docs/data_contract.md)，所有模型统一按约定格式读写数据，由 `eval/` 统一计算指标与筛选案例。

## 代码编写规范

1. 跨平台兼容：所有文件读写显式指定 `encoding="utf-8"`，禁止硬编码系统专属命令或路径分隔符 `\`，Python 语法保持 3.10+ 兼容。
2. 禁止写死绝对路径：统一通过 `pathlib.Path(__file__).resolve().parent.parent` 定位项目根目录，再拼接相对路径。
3. 配置分层：数据集路径、实体类别、随机种子与输出目录统一从根目录 [config.json](config.json) 读取；各模型专属超参数在 `hmm/` 或 `baselines/` 内自行管理。

## Git 协作规范

- `main` 分支仅保留可运行的稳定代码与公共文档。
- 按分工各自开分支并只修改对应目录：
  - `feat/data`：修改 `data/scripts/`
  - `feat/hmm`：修改 `hmm/`
  - `feat/eval-baselines`：修改 `eval/` 与 `baselines/`
  - `feat/docs`：修改 `docs/`
- 阶段完成后提交 Pull Request 合并回 `main`。
- 修改 [requirements.txt](requirements.txt) 后须在聊天群提醒队友，拉取代码后重新执行 `pip install -r requirements.txt`。
