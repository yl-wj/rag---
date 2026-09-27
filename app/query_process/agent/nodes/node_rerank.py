import sys
from app.utils.task_utils import *

from dotenv import load_dotenv
import sys
from app.lm.reranker_utils import get_reranker_model
from app.core.logger import logger
from app.utils.task_utils import add_running_task

load_dotenv()
# -----------------------------
# Rerank / TopK 全局常量（不从 state 读取）
# -----------------------------
# 动态 TopK 硬上限：最多取前 N 条（<=10）
RERANK_MAX_TOPK: int = 10
# 最小 TopK：至少保留前 N 条（>=1，且 <= RERANK_MAX_TOPK）
RERANK_MIN_TOPK: int = 1
# 断崖阈值（相对）
RERANK_GAP_RATIO: float = 0.25
# 断崖阈值（绝对）
RERANK_GAP_ABS: float = 0.5 # 最大间断分值


def step_1_merge_rrf_mcp(state):
    """
        进行rrf + mcp数据整合
        :param state:
        :return:
        """
    # 1. state获取不同路的数据
    rrf_chunks = state.get("rrf_chunks", [])
    web_search_docs = state.get("web_search_docs", [])
    # 2. 准备一个列表容器
    chunks_list = []
    # 3. 循环进行数据添加
    # 3.1 local rrf
    for chunk in rrf_chunks:
        # chunk {id,distance,entity}
        # chunk.get("entity") if "entity" in chunk else chunk
        entity = chunk.get('entity')
        chunk_id = entity.get('chunk_id')
        content = entity.get('content')
        title = entity.get('title')
        chunks_list.append({
            "chunk_id": chunk_id,
            "text": content,
            "title": title,
            "source": "local",
            "url": ""
        })
    # 3.2 web   mcp
    for doc in web_search_docs:
        text = doc.get("snippet")
        url = doc.get("url")
        title = doc.get("title")
        chunks_list.append({
            "chunk_id": "",
            "text": text,
            "title": title,
            "source": "web",
            "url": url
        })

    logger.info(f"多路数据融合，最终结果为:{chunks_list}")
    return chunks_list


def step_2_rerank_doc_list(doc_list, state):
    doc_list_with_score = []
    # 没有任何召回结果时直接返回：既避免对空列表调用 reranker 触发 IndexError，
    # 也避免为一次空检索白白加载上 GB 的重排模型
    if not doc_list:
        logger.info("无召回结果，跳过重排")
        return doc_list_with_score
    query_rewritten = state.get("rewritten_query") or state.get("original_query")
    reranker = get_reranker_model()
    rank_list = [ [query_rewritten,doc.get("text")] for doc in doc_list]
    scores = reranker.compute_score(rank_list,normalize=True)
    #把分数添加到原来的doc_list中
    for score,item in zip(scores,doc_list):
        item["score"] = score
        doc_list_with_score.append(item)


    doc_list_with_score.sort(key=lambda x: x["score"], reverse=True)
    logger.info(f"rerank排序，最终结果为:{doc_list_with_score}")

    return doc_list_with_score


def step_3_prevent_gap(rerank_score_list, state):
    """
        对rerank模型打分以后得有序集合进行再次算法筛选！
        取出动态的topk元素即可

        问题稠密和稀疏向量           =   （问题进行向量混合搜索）
                                                                        =》 rrf(同源的排序 rank + weight ) => rrf
        问题+假设性答案稠密和稀疏向量  =   （问题+假设性答案进行向量混合搜索）                                                => rerank => 算法 =》 topk
                                                                                                         => mcp
        :param rerank_score_list:
        :return:
        """
    """
       [
         {
               text:内容 snippet content,
               chunk_id: chunk_id rrf有  mcp None,
               title: title ,
               url : rrfNone mcp url ,
               source: web -> mcp  || local -> rrf ,
               score: rerank打的分
         }
       ]
    """
    max_topk = RERANK_MAX_TOPK  # 至多获取的元素的数量
    min_topk = RERANK_MIN_TOPK  # 至少获取的元素数量
    gap_abs = RERANK_GAP_ABS  # 断崖的分差    0.9  0.64 =》 0.26 （分）
    gap_ratio = RERANK_GAP_RATIO  # 断崖的百分比  （1-2）/ 1  =》 0.25 保留
    topk = min(max_topk, len(rerank_score_list))
    if topk <= min_topk:
        topk_doc_list = rerank_score_list[:topk]

    else:
        pre_score = None
        for index,item in enumerate(rerank_score_list,start=1):

            current_score = item.get("score",0)
            if pre_score is None:
                pre_score = current_score
                continue

            gap = pre_score - current_score
            rel = gap / (abs(pre_score) + 1e-6)

            if gap > gap_abs or rel > gap_ratio:
                topk = index-1
                break

            pre_score = current_score



    topk = max(topk,min_topk)
    topk_doc_list = rerank_score_list[:topk]
    return topk_doc_list











def node_rerank(state):
    """
    节点功能：使用 Cross-Encoder 模型对 RRF 后的结果进行精确打分重排。
    """
    print("---Rerank处理---")
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    #对mcp搜索到的结果和rrf排序得到的结果进行合并
    """
    节点作用： rrf + mcp -> 精排序 rerank -> chunk - 打分  -> 算法 -> top k
    算法理解： 算法 （最多10条 最少1条  相对0.25 绝对 0.5）
             0.93 0.91  0.90 [断崖]  0.39  -》 top 3
             0.6 0.5 0.4 .....  [归一化 0 -1 ] -》 top 10
             0.4 (0.1) / 0.4    ||  0.3 (0.1/0.3)  0.2   -》 top 2
    节点功能：使用 Cross-Encoder 模型对 RRF 后的结果进行精确打分重排。
    """
    print("---Rerank处理---")
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    # 1. 非同源路的结果合并 （rrf + mcp） 捏到一个集合中
    """
      [
         rrf = {id:chunk_id,distance:0.x,entity:{chunk_id,content,title}}
         mcp = {snippet: 内容,title:标题,url:关联的文章或者图片的地址}
         {
            text:内容 snippet content,
            chunk_id: chunk_id rrf有  mcp None,
            title: title ,
            url : rrfNone mcp url ,
            source: web -> mcp  || local -> rrf 
         }
      ]
    
    """
    doc_list = step_1_merge_rrf_mcp(state)
    """
        [
          {
                text:内容 snippet content,
                chunk_id: chunk_id rrf有  mcp None,
                title: title ,
                url : rrf None mcp url ,
                source: web -> mcp  || local -> rrf ,
                score: rerank打的分 
          }
        ]
        """
    rerank_score_list = step_2_rerank_doc_list(doc_list, state)
    
    #对得到的chunk进行防断崖处理
    topk_doc_list = step_3_prevent_gap(rerank_score_list, state)
    state['reranked_docs'] = topk_doc_list
    


    # ...
    add_done_task(state['session_id'], sys._getframe().f_code.co_name, state.get("is_stream"))
    return state


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print(">>> 启动 node_rerank 本地测试")
    print("=" * 50)

    # 1. 模拟数据
    # 1.1 RRF 本地文档数据
    mock_rrf_chunks = [
        {"entity":{"chunk_id": "local_1", "content": "RRF是一种倒数排名融合算法", "title": "算法介绍", "score": 0.9}},
        {"entity":{"chunk_id": "local_2", "content": "BGE是一个强大的重排序模型", "title": "模型介绍", "score": 0.8}},
        {"entity":{"chunk_id": "local_3", "content": "无关的测试文档内容", "title": "测试文档", "score": 0.1}}  # 预期低分
    ]

    # 1.2 MCP 联网搜索数据
    mock_web_docs = [
        {"title": "Rerank技术详解", "url": "http://web.com/1", "snippet": "Rerank即重排序，常用于RAG系统的第二阶段"},
        {"title": "无关网页", "url": "http://web.com/2", "snippet": "今天天气不错，适合出去游玩"}  # 预期低分
    ]

    mock_state = {
        "session_id": "test_rerank_session",
        "rewritten_query": "什么是RRF和Rerank？",  # 查询意图：想了解这两个算法
        "rrf_chunks": mock_rrf_chunks,
        "web_search_docs": mock_web_docs,
        "is_stream": False
    }

    try:
        # 运行节点
        result = node_rerank(mock_state)
        reranked = result.get("reranked_docs", [])

        print("\n" + "=" * 50)
        print(">>> 测试结果摘要:")
        print(f"输入文档总数: {len(mock_rrf_chunks) + len(mock_web_docs)}")
        print(f"输出文档总数: {len(reranked)}")
        print("-" * 30)

        print("最终排名:")
        for i, doc in enumerate(reranked, 1):
            print(f"Rank {i}: Source={doc.get('source')}, Score={doc.get('score'):.4f}, Text={doc.get('text')[:20]}...")

        # 验证逻辑：
        # 预期 "local_1", "local_2", "Rerank技术详解" 分数较高
        # 预期 "local_3", "无关网页" 分数较低，可能被截断或排在最后

        top1_score = reranked[0].get("score")
        if top1_score > 0:
            print("\n[PASS] Rerank 打分正常")
        else:
            print("\n[FAIL] Rerank 打分异常 (均为0或负数)")

        print("=" * 50)

    except Exception as e:
        logger.exception(f"测试运行期间发生未捕获异常: {e}")
