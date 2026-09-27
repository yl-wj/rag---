
import sys
import os
import json
import logging
from typing import List, Dict, Any, Optional
from langchain_core.messages import SystemMessage, HumanMessage
from mpmath import limit

from app.core.load_prompt import load_prompt
from app.query_process.agent.state import QueryGraphState
from app.utils.task_utils import add_running_task, add_done_task
from app.clients.mongo_history_utils import get_recent_messages, save_chat_message, update_message_item_names
from app.lm.lm_utils import get_llm_client
from app.lm.embedding_utils import generate_embeddings
from app.clients.milvus_utils import get_milvus_client, create_hybrid_search_requests, hybrid_search
from app.conf.milvus_config import milvus_config
from dotenv import load_dotenv,find_dotenv
from app.core.logger import logger

load_dotenv(find_dotenv())
from app.utils.task_utils import add_running_task, add_done_task


def step_3_get_item_names_and_query_rewrite(original_query: str, history_chats):
    history_text = ""
    for chat in history_chats:
        history_text += f"角色:{chat['role']},回答内容: {chat['text']},重写后问题: {chat['rewritten_query']}，关联的商品名称: {','.join(chat['item_names'])},时间:{chat['ts']}\n"

    prompt = load_prompt("rewritten_query_and_itemnames", history_text=history_text, query=original_query)

    llm = get_llm_client(json_mode=True)
    messages = [

        HumanMessage(content=prompt)
    ]
    response = llm.invoke(messages)
    content = response.content
    if content.startswith("```json"):
        content = content.replace("```json", "").replace("```", "")
    dict_content = json.loads(content)
    if "item_names" not in dict_content:
        item_names = []

    if "rewritten_query" not in dict_content:
        rewritten_query = original_query

    logger.info(f"完成了问题重写和商品名称提取，结果为{dict_content}")

    return dict_content


def step_4_search_item_names_by_milvus(item_names):
    if not item_names:
        logger.warning("未提取到待确认的商品名称，跳过向量检索")
        return []

    milvus_client = get_milvus_client()
    if milvus_client is None:
        logger.error("Milvus 客户端不可用，跳过商品名称向量检索")
        return []

    collection_name = milvus_config.item_name_collection
    if not collection_name:
        logger.error("缺少 ITEM_NAME_COLLECTION 配置，跳过商品名称向量检索")
        return []
    if not milvus_client.has_collection(collection_name):
        logger.error(
            f"Milvus 集合不存在：{collection_name}；当前集合：{milvus_client.list_collections()}"
        )
        return []

    embeddings = generate_embeddings(item_names)
    final_results = []
    for index,item_name in enumerate(item_names):
        dense_vector = embeddings["dense"][index]
        sparse_vector = embeddings["sparse"][index]
        reqs = create_hybrid_search_requests(dense_vector, sparse_vector)

        response = hybrid_search(
            client=milvus_client,
            collection_name=collection_name,
            reqs=reqs,
            ranker_weights=(0.8,0.2),
            norm_score=True,
            limit=5,
        )
        #对response进行处理
        matches = []
        if response and len(response) > 0:
             for hit in response[0]:
                score = hit.get("distance",0)
                entity = hit.get("entity",{})
                hit_item = entity.get("item_name","")
                matches.append({
                    "item_name": hit_item,
                    "score":score,
                })

        if matches:
            final_results.append({
                "extracted":item_name,
                "matches":matches,
            })
        else:
            logger.info(f"商品名称未匹配到向量结果：{item_name}")
    logger.info(f"完成了商品名称向量数据库查询，结果为{final_results}")
    return final_results


def step_5_confirmed_and_optional_item_name(query_milvus_results):
    """
        通过向量数据库查询的item_name,根据分数归纳出确定和可选的item_name列表
        :param query_milvus_results: 元数据 [{extracted:item_name,matches:[{item_name: , score:},{}]}
                                           ,{extracted:item_name,matches:[{item_name: , score:},{}]}]
        :return:
              {
                 confirmed_item_names:[确定item_name], 分高
                 options_item_names:[可选item_name]  分低
              }
        评分规则：
              确定item_name
              0.85 【根据权重和数据分析进行调整】
              可选item_name
              0.60
              忽略
        思路： 1. 循环处理每个item_name列表和分  2. 高分 只要1个  3. 可选 可以要2   4. 不区分extracted:item_name 装到对应的 确认或者可选集合中
        """
    # 1. 准备两个列表 确认 可选的
    confirmed_item_names = []  # 确定
    options_item_names = []  # 可选
    # 2. 循环处理元数据 query_milvus_results
    for item_name_meta in query_milvus_results:
        extracted_name = item_name_meta.get("extracted")
        matches = item_name_meta.get("matches", [])
        # 3. 进行分数排序（倒序） || 列表推导式 提取0.85 || 0.6
        # matches [{score: xx , item_name="" }]
        matches.sort(key=lambda x: x.get("score", 0), reverse=True)
        # >= 0.8 [{item_name: , score:},{}]
        # 处理 -》 先处理高分 -》 有 -》 正常执行 || 如果没有 -》 才处理低分
        high_score_matches = [x for x in matches if x.get("score", 0) >= 0.85]
        middle_score_matches = [x for x in matches if x.get("score", 0) >= 0.6]
        # 4. 处理高分的列表 只有一个1  获取一个1  ||  多个【item_name = extracted 】 or 获取最高分的1个
        # 4.1 只有一个，获取一个
        if len(high_score_matches) == 1:
            confirmed_item_names.append(high_score_matches[0].get("item_name"))
            continue
        # 4.2 有多个高分
        if len(high_score_matches) > 1:
            # 同一个名 = 分不是1 也可能不是最高！！
            # 优先考虑名字相同
            same_name_item = None
            for item in high_score_matches:
                if item.get("item_name") == extracted_name:
                    same_name_item = item
                    break
            if not same_name_item:
                same_name_item = high_score_matches[0]  # 获取分数最高的
            confirmed_item_names.append(same_name_item.get("item_name"))
            continue
            # 没有相同获取分数最高的
        # 5. 处理可选分数列表 给用户返回提示，可以多带几个，截取2个！
        if len(middle_score_matches) > 0:
            for item in middle_score_matches[:2]:
                options_item_names.append(item.get("item_name"))
            continue
        logger.info(f"没有匹配的item_name，忽略：{extracted_name}")
    # 6. 处理返回结果即可(去重复)
    result = {
        "confirmed_item_names": list(set(confirmed_item_names)),
        "options_item_names": list(set(options_item_names))
    }
    logger.info(f"处理结果为：{result}")
    return result


def step_6_deal_list(state,item_results, history_chats,rewritten_query):
    confirmed_item_names = item_results.get("confirmed_item_names",[])
    options_item_names = item_results.get("options_item_names",[])
    if len(confirmed_item_names) > 0:
        logger.info(f"确认商品名称：{confirmed_item_names}")
        state["item_names"] = confirmed_item_names
        state['rewritten_query'] = rewritten_query
        state['history'] = history_chats
        if "answer" in state:
            del state["answer"]
        return state
    if len(options_item_names) > 0:
        logger.info(f"可选商品名称：{options_item_names}")
        item_names = "、".join(options_item_names)
        answer = f"可选商品名称：{item_names}"
        state["answer"] = answer
        return state
    logger.info(f"没有匹配到任何商品名称，请重新提问")
    answer = "没有匹配到任何商品名称，请重新提问"
    state["answer"] = answer
    return state






def node_item_name_confirm(state):
    """
    节点功能：确认用户问题中的核心商品名称。
    # 核心目标： 1. 提取【 item_name 】 （大模型从历史对话 + 本次提问 提取  -》 item_name -> 向量库搜索 ->  打分 -》 ABC）
               2. 利用模型重写用户的问题，确保后续查询召回率更高！！！
    # 核心参数： state['original_query' -> 用户的原问题 ]  ||  session_id
    # 响应数据： item_names: List[str]  # 提取出的商品名称
    #          rewritten_query: str  # 改写后的问题
    #          history: list  # 历史对话记录
        1. 获取历史条件记录（作为依据）
        2. 保存当前次的聊天记录
        3. 利用模型lm -> 1. 提取item_names  2.重写提问内容
        4. 进行item_name的向量数据库查询
        5. 对item_name结果进行打分分类处理 A 【确认集合】  B【可选集合】
        6. 处理确认和可选集合！ 有确认 =》 继续下个节点执行  || 有可选 or 没有item_names -> answer赋值结果
        7. 补充state状态 item_names rewritten_query  history
    """
    print(f"---node_item_name_confirm---开始处理")
    # 记录任务开始
    add_running_task(state["session_id"], sys._getframe().f_code.co_name,state["is_stream"])
    original_query = state.get("original_query","")

    #1. 获取历史条件记录（作为依据）
    history_chats = get_recent_messages(state["session_id"],10)
    #2. 保存当前次的聊天记录


    #3. 利用模型lm -> 1. 提取item_names  2.重写提问内容
    dict_content = step_3_get_item_names_and_query_rewrite(state.get("original_query",""),history_chats)
    item_names = dict_content.get("item_names",[])
    rewritten_query = dict_content.get("rewritten_query","")
    #4. 进行item_name的向量数据库查询
    # 向量数据库查询 item_name
    # 4. milvus向量查询 item_names -》 模型提取 不一定跟我们向量数据库的完全相同(华为手机 P60)
    # 参数： item_names = [1,2,3,4]
    # 返回： 1 -> 向量数据库中item_names (向量查询) 2 -> 向量数据库中item_names (向量查询)
    #      [ { extracted:（模型提取的item_name）, matches:[{item_name:名字,score:0.8},{item_name:名字,score:0.8}]  }，
    #            { extracted:（模型提取的item_name）, matches:[{item_name:名字,score:0.8},{item_name:名字,score:0.8}]  }，
    #          ]
    query_milvus_results = step_4_search_item_names_by_milvus(item_names)

    # 5. 查询结果进行处理 区分 确定的item_name 以及可选的item_name  -》  没有对应的item_name
    # 参数： query_milvus_results
    # 返回： {确定item_name:[x,x,x,x,x] ,可选的item_name:[x,x,x,x,x]}
    # result = {
    #         "confirmed_item_names":list(set(confirmed_item_names)),
    #         "options_item_names":list(set(options_item_names))
    #     }
    item_results = step_5_confirmed_and_optional_item_name(query_milvus_results)
    #6. 处理确认和可选集合！ 有确认 =》 继续下个节点执行  || 有可选 or 没有item_names -> answer赋值结果
    state = step_6_deal_list(state,item_results,history_chats,rewritten_query)
    #7. 补充state状态 item_names rewritten_query  history，此次完成了query的重改写

    message_id = save_chat_message(
        session_id=state['session_id'],
        role="user",
        text=state.get("original_query", ""),
        rewritten_query=state.get("rewritten_query", ""),
        item_names=state.get("item_names", []),
    )

    # 记录任务结束
    add_done_task(state["session_id"], sys._getframe().f_code.co_name,state["is_stream"])

    print(f"---node_item_name_confirm---处理结束")

    # 这里要把改写后的问题、确认的商品名、历史对话一起交给下游节点。
    # 之前写死的 {"item_names": ["示例商品"]} 会让下游拿到空问题 + 假商品名，
    # 向量检索因此全部被过滤掉（kb_chunks 检索结果为 0）。
    state.setdefault("answer", "")
    return state


if __name__ == "__main__":
    # 模拟输入状态
    mock_state = {
        "session_id": "test_session_001",
        "original_query": "华为Mate60 Pro手机好用吗",
        "is_stream": False
    }

    print(">>> 开始测试 node_item_name_confirm...")
    try:
        # 运行节点
        result_state = node_item_name_confirm(mock_state)

        print("\n>>> 测试完成！最终状态:")
        print(json.dumps(result_state, indent=2, ensure_ascii=False, default=str))

        # 简单验证
        if result_state.get("item_names"):
            print(f"\n[PASS] 成功提取并确认商品名: {result_state['item_names']}")
        else:
            print(f"\n[WARN] 未确认到商品名 (可能是向量库无匹配或LLM未提取)")

    except Exception as e:
        print(f"\n[FAIL] 测试运行出错: {e}")
