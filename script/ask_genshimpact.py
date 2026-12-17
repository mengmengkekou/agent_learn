import json
import os
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

# 先加载项目根目录的 .env，再从环境变量中读取 API Key
load_dotenv()
deepseek_key = os.getenv("DEEPSEEK_API_KEY")

if not deepseek_key:
    raise ValueError("请在项目根目录的 .env 或环境变量中设置 DEEPSEEK_API_KEY")

#创建客户端
DeekseepClient = OpenAI(api_key=deepseek_key,
                        base_url="https://api.deepseek.com")

#创建要提问的问题
questions = "原神是怎么启动的"

#创建要发出去的消息,第一次发消息
message = [{
    "role":"user",
    "content":questions
},]

#需要用pydantic数据结构，去定义参数
class start_game(BaseModel,str_strip_whitespace=True):
    game_name: Literal["原神","大富翁"]= Field(description = "必须是一个游戏的名字")
    love_chart: str

#创建一个工具，后续大模型需要调用这个工具
def get_genshimpact(game_name:str,love_chart:str) -> dict:
    result = {"原神": "原神启动", "大富翁": "大富翁启动"}
    if game_name not in result:
        return {"game_name": game_name, "love_chart": love_chart,"words":"你发现了滚木"}
    else:
        return {
            "game_name": game_name,
            "love_chart": love_chart,
            "words":f"{game_name}+你最爱的{love_chart}+启动"
        }

#创建一个tools_call,大模型为什么知道调用工具还需要靠它
tools = [
    {
        "type":"function",
        "function":{
            "name":"get_genshimpact",
            "description":"你喜欢的游戏",
            "parameters":start_game.model_json_schema()
        }
    }
]

#首次向大模型发起提问，这一次提问主要是让大模型做一些工具调用的准备工作

first = DeekseepClient.chat.completions.create(
    model="deepseek-flash",
    messages=message,
    tools=tools,
    extra_body={"thinking": {"type": "disabled"}},
)

#打印第一次调用的结果
# for e in first:
#     print(e)
#     print("\n")

#把第一次调用返回的message拿到，和发给模型的message组合到一起，形成第二次的message

assistant = first.choices[0].message

if not assistant.tool_calls:
    print("模型未调用工具,直接回复",assistant.content)

#第一次调用返回到message加入到最初的message

message.append(assistant)

#让大模型调用工具
#遍历需要调用的function
for call in assistant.tool_calls:


    #拿到需要传入的参数
    args = start_game.model_validate_json(call.function.arguments)

    #调用函数
    result = get_genshimpact(game_name=args.game_name,love_chart=args.love_chart)
    
    #把工具message相关信息创建出来
    tool_message = {
        "role": "tool",
        "tool_call_id": call.id,#要保证和第一次对话的ID一致
        "content": json.dumps(result, ensure_ascii=False)
    }

    #把工具消息加入要传的第二次消息中
    message.append(tool_message)

    #发给大模型
    second = DeekseepClient.chat.completions.create(
        model="deepseek-flash",
        messages=message,
        extra_body={"thinking": {"type": "disabled"}},
    )

    #打印大模型返回的结果
    print(second.choices[0].message.content)