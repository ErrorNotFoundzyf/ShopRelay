"""BM25 lexical retriever over a jieba-tokenised inverted index."""

from __future__ import annotations

from collections import defaultdict

from rank_bm25 import BM25Okapi

from app.retrieval.scope import RetrievalScope
from app.retrieval.text import retrieval_text
from app.retrieval.tokenizer import tokenize
from app.schemas.retrieval import RetrievedChunk


class BM25Retriever:
    """基于关键词匹配的 BM25 检索器，擅长命中政策数字、商品型号等精确表达。

    ``build()`` 在应用启动时用知识块建立索引，``search()`` 在用户提问时查询该索引。
    它与向量检索互补：BM25 看词语是否出现，向量检索看整体语义是否接近。
    """

    # 建库链：ingest_knowledge -> BM25Retriever(chunks) -> build()。
    # 查询链：HybridRetriever.retrieve -> BM25Retriever.search -> RRF 融合。

    def __init__(self, corpus: list[RetrievedChunk] | None = None) -> None:
        """创建检索器，并在传入 corpus 时立即建立 BM25 索引。

        Args:
            corpus: 知识文本块列表。每个 ``RetrievedChunk.content`` 是一篇待检索文本；
                可以暂时不传，之后再调用 ``build()``。
        """
        # 保存原始文本块。查询得到分数后，要靠相同下标取回正文和来源。
        self._chunks: list[RetrievedChunk] = []
        # rank_bm25 提供的索引和评分对象；尚未 build 时用 None 表示不可查询。
        self._bm25: BM25Okapi | None = None
        if corpus:
            # BM25Retriever(chunks) 会在构造对象时直接进入 build(chunks)。
            self.build(corpus)

    def build(self, corpus: list[RetrievedChunk]) -> None:
        """对知识块分词并建立 BM25 索引。"""
        # BM25 是进程内索引：服务启动时用当前 chunks 重建，不会持久化到磁盘或 Qdrant。
        # 复制列表，避免调用方之后增删原列表时破坏文本与索引的位置对应关系。
        self._chunks = list(corpus)
        # BM25 不能直接处理整句字符串，要先把每个 chunk.content 切成词语列表。
        # tokenized[i] 与 self._chunks[i] 始终表示同一个知识块。
        tokenized = [tokenize(retrieval_text(chunk)) for chunk in self._chunks]
        # BM25Okapi requires a non-empty corpus; keep None if ingest has not run.
        # BM25Okapi 会统计词频、文档频率和文档长度，并在内部完成词频饱和与长度归一化。
        # tokenized 的每个子列表对应 self._chunks 的同一位置，后续分数按下标回查原文。
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    def search(
        self, query: str, *, top_k: int, scope: RetrievalScope | None = None
    ) -> list[RetrievedChunk]:
        """按 BM25 得分返回与 query 关键词最相关的前 top_k 个文本块。"""
        # 没有建立索引或知识库为空时，没有可搜索内容。
        if self._bm25 is None or not self._chunks:
            return []
        # 查询也必须使用与建库相同的 tokenize()；scores[i] 是第 i 个 chunk 的 BM25 分数。
        scores = self._bm25.get_scores(tokenize(query))
        # 先生成所有下标，再按对应分数降序排列，最后只保留前 top_k 个下标。
        # 注意：这里不按 score > 0 过滤；查询没有词面命中时，仍可能返回 top_k 个 0 分块。
        # Python 的排序是稳定的：分数相同时保留 chunks 原顺序，便于结果复现。
        candidates = [
            i for i, chunk in enumerate(self._chunks) if scope is None or scope.accepts(chunk)
        ]
        ranked = sorted(candidates, key=lambda i: scores[i], reverse=True)[:top_k]
        results: list[RetrievedChunk] = []
        for rank, index in enumerate(ranked, start=1):
            # BM25 IDF can be negative on tiny corpora; still return the ranked docs.
            # 小语料上 IDF 可能为负，总分也随之为负；这不代表块不可用，仍按相对排名返回。
            # 复制文本块再填写本次查询的分数和排名，避免污染索引中保存的原对象。
            chunk = self._chunks[index].model_copy(deep=True)
            # score 只用于本路内部排序；HybridRetriever 融合时使用的是 rank。
            chunk.score = float(scores[index])
            chunk.rank = rank
            chunk.source = "bm25"
            results.append(chunk)
        return results


class InvertedIndex:
    """供测试观察分词覆盖率的简化倒排索引，不参与 BM25Retriever 的正式评分。"""

    def __init__(self, corpus: list[RetrievedChunk]) -> None:
        # postings 的结构是：词语 -> 包含该词语的 chunk_id 集合。
        self.postings: dict[str, set[str]] = defaultdict(set)
        for chunk in corpus:
            for token in tokenize(chunk.content):
                self.postings[token].add(chunk.chunk_id)
