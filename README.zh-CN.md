# RAG Retrieval Benchmark

[English](README.md) | [完整实验报告](docs/BENCHMARK_REPORT.md)

## 项目简介

这是一个独立的 RAG 检索技术评估项目，旨在通过控制变量实验，分析不同切分策略、向量索引、相似度指标和多路检索方法对检索效果与性能的影响。

项目基于开源 chunking_evaluation 评估框架进行扩展，接入 DashScope 模型服务和 Milvus 向量数据库。

## 实验规模

- 5 个不同类型的语料库
- 328208 个源文本 Tokens
- 472 个标注问题
- 最终采用 R03 递归切分，得到 1187 个 Chunk
- 向量维度：1024

## 核心实验成果

| 检索方案 | 召回率 | 精确率 | IoU |
|---|---:|---:|---:|
| Dense | 92.6134% | 3.7702% | 3.7666% |
| BM25 | 92.2122% | 3.5399% | 3.5362% |
| Hybrid + RRF | 95.7327% | 3.7923% | 3.7890% |
| Hybrid + RRF + Rerank | 96.9418% | 3.7734% | 3.7700% |

相比单独使用稠密向量检索，最终方案的答案文本召回率提高了 4.3284 个百分点。

## 技术路线

1. 文档加载与文本切分。
2. 调用 Qwen Embedding API 生成向量。
3. 使用 SQLite 缓存向量，避免重复调用模型。
4. 将文档及向量写入 Milvus。
5. 构建 HNSW 稠密向量索引和 BM25 稀疏倒排索引。
6. 分别获取 Dense Top-5 和 BM25 Top-5。
7. 使用 RRF 对排名进行融合。
8. 将完整去重候选池交给 Qwen Reranker。
9. 返回最终 Top-5 Chunk。
10. 使用标注的答案字符区间计算 Recall、Precision 和 IoU。

## 实验内容

| 阶段 | 测试内容 |
|---|---|
| 文本切分 | Fixed、Recursive、Cluster Semantic |
| 索引构建 | FLAT、IVF_FLAT、HNSW |
| 相似度指标 | COSINE、IP、L2 |
| 稀疏检索 | BM25 |
| 混合检索 | Dense + BM25 |
| 排名融合 | RRF |
| 精细排序 | Qwen Reranker |

## 快速启动

详细的依赖安装、模型配置和运行命令见英文 README。

### 安装环境

```powershell
conda create -n rag-benchmark python=3.11 -y
conda activate rag-benchmark

python -m pip install -r requirements.txt
python -m pip install -e .
```

### 配置模型

```powershell
Copy-Item .env.example .env
```

填写自己的 DashScope API Key 和模型接口配置。

### 启动数据库

```powershell
docker compose -p rag-benchmark -f infrastructure/milvus/docker-compose.yml up -d
```

### 复现最终检索方案

```powershell
python -u run_recursive_benchmark.py --config R03

python -u run_milvus_bm25_benchmark.py

$env:BENCHMARK_BM25_RUN_ID = "实际生成的BM25实验ID"
python -u run_milvus_rrf_benchmark.py

$env:BENCHMARK_RRF_RUN_ID = "实际生成的RRF实验ID"
python -u run_rerank_benchmark.py
```

本地 Embedding 和 Rerank 缓存不会上传到 GitHub。首次运行需要重新生成缓存，过程中可能产生模型 API 费用。

## 核心结论

- Chunk 切分方式直接影响检索质量、上下文冗余与存储成本。
- HNSW 在当前小规模测试中表现出了较好的搜索速度和召回平衡。
- 当前使用的 Embedding 向量已经归一化，三种相似度指标的精确 Top-5 结果一致。
- BM25 与 Dense 检索具有明显的互补性。
- RRF 无需额外的模型调用即可有效改善整体召回率。
- 扩大候选池并不一定能提高最终 Top-K 召回率。
- Reranker 在相同候选池中能够进一步改善答案文本覆盖率，但增加了模型调用延迟。

## 实验边界

这里的召回率和精确率是答案字符区间级别的检索指标，不是最终 LLM 回答准确率。

实验在同一批问题上选型与评估，没有独立留出测试集。数据规模和实际运行环境也会限制性能结论的泛化。

## 项目来源

基于原作者的开源项目：

https://github.com/brandonstarxel/chunking_evaluation

实验使用的原始源码版本为 e708410，保留原作者的 MIT License、版权声明与原始文档。

第三方语料应遵守其各自的授权和使用条款。
