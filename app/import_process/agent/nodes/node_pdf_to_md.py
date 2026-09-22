import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from app.conf.mineru_config import mineru_config
from pymupdf.mupdf import pdf_signature_drop_distinguished_name
import requests
from app.core.logger import logger
from app.import_process.agent.nodes.node_entry import node_entry
from app.import_process.agent.state import ImportGraphState, create_default_state
from app.utils.path_util import PROJECT_ROOT
from app.utils.task_utils import add_running_task, add_done_task
from app.utils.format_utils import summarize_state
"""
   node_pdf_to_md 
     参数： state [is_pdf_read_enabled = True | pdf_path = xxx.pdf | local_dir = output ]  
     返回： state [md_path = 地址 | md_content = 内容 ]
     1. 日志和任务状态
     2. step_1_validate_paths路径校验
     3. step_2_upload_and_poll minerU的交互
     4. step_3_download_and_extract 下载和解压
     5. 日志和任务状态 return state 
   step_1_validate_paths
     参数：state pdf_path = xxx.pdf | local_dir = output
     返回： pdf_path_obj Path  local_dir_obj Path 
     1. 非空校验 
     2. 文件校验 pdf_path_obj 没有抛异常 local_dir_obj 没有给与默认
     3. 返回完成可用的Path对象即可
   step_2_upload_and_poll
     参数：pdf对应Path  pdf_path_obj
     返回：str zip url地址
     1. 进行申请，获取要上传文件的地址 
     2. 进行文件上传 session | requests.put 
     3. 轮询获取返回结果 zip_url  （确定一个最大等待时间 1页pdf 1s 间隔时间3 错误码 200 -》 500能容忍）
     4. 返回地址即可
   step_3_download_and_extract
     参数：zip_url , out_dir_obj , 原文件名 path.stem
     返回：解压后的.md的str地址 
     1. zip下载 get    output / stem_result.zip
     2. 检查解压的文件夹地址  output / stem 
     3. 检查解压的文件夹进行防重复处理
     4. 进行解压 zipFile  extractall(解压的目标文件夹)
     5. 考虑文件名字 原文件件名 还是 full 还是其他 
     6. 重命名处理
     7. 路径转成字符串 获取绝对路径最终返回即可！
"""

def step_1_validate_paths(state:ImportGraphState):
    logger.debug(f"【在step_1_validate_paths】pdf转md下，开始进行文件格式校验")
    pdf_path = state["pdf_path"]
    local_dir = state['local_dir']
    if not pdf_path :
        logger.error("step_1_validate_paths检查发现没有输入文件，无法继续解析")
        raise ValueError(f"step_1_validate_paths检查发现没有输入文件，无法继续解析")

    if not local_dir:
        local_dir =str(PROJECT_ROOT/"output")
        logger.info(f"step_1_validate_paths检查发现local_dir没有赋值，给与默认值：{local_dir}!")

    pdf_path_obj = Path(pdf_path)
    local_dir_obj = Path(local_dir)
    if not pdf_path_obj.exists():
        logger.error(f"step_1_validate_paths检查发现pdf_path不存在，请检查输入文件路径是否正确")
        raise FileNotFoundError(f"step_1_validate_paths检查发现pdf_path不存在，请检查输入文件路径是否正确")
    if not local_dir_obj.exists():
        local_dir_obj.mkdir(parents=True,exist_ok=True)

    return pdf_path_obj,local_dir_obj



def step_2_upload_and_poll(pdf_file_obj):


    token = "API管理页面自定创建的token"
    url = f"{mineru_config.base_url}/file-urls/batch"
    header = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {mineru_config.api_key}"
    }
    data = {
        "files": [
            {"name": f"{pdf_file_obj.name}"}
        ],
        "model_version": "vlm"
    }

    response = requests.post(url=url,headers=header,json=data)
    if response.status_code != 200 or response.json()['code'] != 0:
        logger.error(f"step_2_upload_and_poll请求minerU解析接口失败，请检查输入文件路径是否正确！！")
        raise RuntimeError(f"step_2_upload_and_poll请求minerU解析接口失败，请检查输入文件路径是否正确！！")
    batch_id = response.json()['data']['batch_id']
    file_urls =  response.json()['data']['file_urls']
    upload_file_url = file_urls[0]
    # 2. 将文件上传到对应的解析地址
    # 使用Put请求，将pdf_path_obj文件传递到uploaded_url地址即可！
    # 注意： 不能直接使用put! 这块很大概率报错！ 原因：电脑开了各种代理，put的请求头，添加一些额外的参数头！将文件真的转存到第三方的文件存储服务器！
    # 文件存储服务器检查都比较严格！ 拒绝存储！报错！ get post 宽进宽出  put严进严出！
    http_session = requests.session()
    http_session.trust_env = False
    try:
        with open(pdf_file_obj,"rb") as f:
            data = f.read()
        upload_response = http_session.put(upload_file_url,data=data)
        if upload_response.status_code !=200:
            logger.error(f"step_2_upload_and_poll上传文件到minerU失败，请检查输入文件路径是否正确！！")
            raise RuntimeError(f"step_2_upload_and_poll上传文件到minerU失败，请检查输入文件路径是否正确！！")
    except Exception as e:
        logger.error(f"step_2_upload_and_poll上传文件到minerU失败，请检查输入文件路径是否正确！！")
        raise RuntimeError(f"step_2_upload_and_poll上传文件到minerU失败，请检查输入文件路径是否正确！！")
    finally:
        http_session.close()

    url = f"{mineru_config.base_url}/extract-results/batch/{batch_id}"
    header = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {mineru_config.api_key}"
    }
    time_out_seconds = 600
    poll_interval = 3
    start_time = time.time()
    while True:
        if time.time() - start_time >time_out_seconds:
            logger.error(f"step_2_upload_and_poll等待minerU解析超时，超时时间：{time_out_seconds}秒！")
            raise TimeoutError(f"step_2_upload_and_poll等待minerU解析超时，超时时间：{time_out_seconds}秒！")


        res = requests.get(url, headers=header)
        if res.status_code != 200:
            if  500 <= res.status_code <600:
                time.sleep(poll_interval)
                continue
            raise RuntimeError(f"step_2_upload_and_poll请求minerU解析接口失败，返回的状态码：{res.status_code}")
        json_data = res.json()
        if json_data['code'] != 0:
            logger.error(f"step_2_upload_and_poll请求minerU解析接口失败，返回错误信息：{json_data['message']}")
            raise RuntimeError(f"step_2_upload_and_poll请求minerU解析接口失败，返回错误信息：{json_data['message']}")

        logger.info(f"step_2_upload_and_poll轮询到的完整JSON: {json_data}")  # 加这行

        extract_result = json_data['data']['extract_result'][0]
        if extract_result['state'] != 'done':
            time.sleep(poll_interval)
            continue
        logger.info(f"step_2_upload_and_poll请求minerU解析接口成功，返回的下载文件地址：{extract_result['full_zip_url']},解析时长：{time.time() - start_time}秒")
        return extract_result['full_zip_url']












def step_3_download_and_extract(zip_url, local_dir_object, stem):
    response = requests.get(zip_url)
    if response.status_code != 200:
        logger.error(f"step_3_download_and_extract下载zip包失败，请检查输入文件路径是否正确！！")
        raise RuntimeError(f"step_3_download_and_extract下载zip包失败，请检查输入文件路径是否正确！！")
    bin_content = response.content
    zip_save_path = local_dir_object/f"{stem}.zip"
    with open(zip_save_path,"wb") as f:
        f.write(bin_content)
    logger.info(f"step_3_download_and_extract下载zip包成功，保存路径：{zip_save_path}")

    extract_target_dir = local_dir_object/f"{stem}"
    if extract_target_dir.exists():
        shutil.rmtree(extract_target_dir)
    extract_target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_save_path, 'r') as zip_file:
        zip_file.extractall(extract_target_dir)
    md_file_list = list(extract_target_dir.rglob("*.md"))
    if not md_file_list:
        logger.error(f"[step_3_download_and_extract]没有找到md文件，请检查输入文件路径是否正确！！")
        raise RuntimeError(f"[step_3_download_and_extract]没有找到md文件，请检查输入文件路径是否正确！！")

    target_md_file = None  # 存储最终md文件
    # 检查有没有原文件名的md
    for md_file in md_file_list:
        # stem 文件名 二狗子
        if md_file.name == stem + ".md":
            target_md_file = md_file
            break
    # 检查有没有full.md (第一次没有找到，才找full)
    if not target_md_file:
        for md_file in md_file_list:
            # stem 文件名 二狗子
            if md_file.name.lower() == "full.md":
                target_md_file = md_file
                break
    # 实在没有我就获取第一个就行
    if not target_md_file:
        target_md_file = md_file_list[0]

    # md文件名  二狗子.md  full.md  不知道.md
    # 统一改成  原文件名（stem）.md
    # 不是原名字的时候，我才重命名
    if target_md_file.stem != stem:
        # 进行重命名
        # target_md_file.with_name(f"{stem}.md") 修改path对象 （不涉及文件操作） 返回结果是修改后path对象
        # target_md_file.rename(target_md_file.with_name(f"{stem}.md")) 修改磁盘中的文件名称（修改名称了） return 新的路径path
        target_md_file = target_md_file.rename(target_md_file.with_name(f"{stem}.md"))


    # 最终的md文件获取绝对路径，并且返回字符串类型
    final_md_str_path = str(target_md_file.resolve())
    logger.info(f"[step_3_download_and_extract]完成md解压，最终存储md路径为：{final_md_str_path}")
    return final_md_str_path



def node_pdf_to_md(state: ImportGraphState) -> ImportGraphState:

    """
        节点: PDF转Markdown (node_pdf_to_md)
        为什么叫这个名字: 核心任务是将 PDF 非结构化数据转换为 Markdown 结构化数据。
        未来要实现:
            1. 进入的日志和任务状态的配置
            2. 进行参数校验 （local_dir -》 给与默认值 | local_file_path完成字面意思的校验 -》 深入校验校验的文件是否真的存在）
            3. 调用minerU进行pdf的解析（local_file_path）返回一个下载文件的地址 xx.zip url地址
            4. 下载zip包，并且解析和提取 （local_dir）
            5. 把md_path地址进行赋值，读取md的文件内容 md_content赋值（文本内容）
            6. 结束的日志和任务状态的配置
            容错率处理！！ try异常处理
        """
    function_name = sys._getframe().f_code.co_name
    logger.info(f" >>>[{function_name}]正在执行，状态摘要: {summarize_state(state)}")
    add_running_task(state["task_id"], function_name)

    try:
        pdf_file_obj,local_dir_object = step_1_validate_paths(state)

        zip_url = step_2_upload_and_poll(pdf_file_obj)

        md_path = step_3_download_and_extract(zip_url,local_dir_object,pdf_file_obj.stem)


        #给state补充对应的值
        state['md_path'] = md_path
        with open(md_path,"r",encoding="utf-8") as f:
            state['md_content'] = f.read()

        state['local_dir'] = local_dir_object


    except Exception as e:
        logger.error(f" >>>[{function_name}]执行异常，minerU解析失败：{str(e)}")

        raise


    finally:
        logger.info(f" >>>[{function_name}]执行完成，状态摘要: {summarize_state(state)}")
        add_done_task(state["task_id"], function_name)
    return state



if __name__ == "__main__":

    # 单元测试：验证PDF转MD全流程
    logger.info("===== 开始node_pdf_to_md节点单元测试 =====")

    from app.utils.path_util import PROJECT_ROOT
    logger.info(f"测试获取根地址：{PROJECT_ROOT}")

    test_pdf_name = os.path.join("doc", "hak180产品安全手册.pdf")
    test_pdf_path = os.path.join(PROJECT_ROOT, test_pdf_name)

    # 构造测试状态
    test_state = create_default_state(
        task_id="test_pdf2md_task_001",
        pdf_path=test_pdf_path,
        local_dir=os.path.join(PROJECT_ROOT, "output")
    )

    node_pdf_to_md(test_state)

    logger.info("===== 结束node_pdf_to_md节点单元测试 =====")
