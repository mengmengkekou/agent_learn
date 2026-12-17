"""运行示例：uv run python script/function_calling.py "杭州天气怎么样？用摄氏度。" """

import json
import os
import sys
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from pydantic import BaseModel, Field


# 这段 Python 在本地运行。两个城市的数据都是模拟的。
def get_weather(city: str, unit: str) -> dict:
    weather = {"杭州": (24, "多云"), "北京": (18, "晴")}
    if city not in weather:
        return {"city": city, "error": "没有该城市的模拟数据"}

    temperature, condition = weather[city]
    if unit == "fahrenheit":
        temperature = round(temperature * 9 / 5 + 32, 1)
    return {
        "city": city,
        "temperature": temperature,
        "unit": unit,
        "condition": condition,
    }


# 同一份参数定义有两个用途：告诉模型怎么填参数，以及在本地检查参数。
class WeatherArgs(BaseModel, extra="forbid", str_strip_whitespace=True):
    city: str = Field(min_length=1, description="中文城市名，例如杭州、北京，不带市字")
    unit: Literal["celsius", "fahrenheit"] = Field(description="摄氏度或华氏度")


tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市的模拟天气。",
            "parameters": WeatherArgs.model_json_schema(),
        },
    }
]


def main(question: str):
    load_dotenv()
    client = OpenAI(
        api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com"
    )
    model = "deepseek-flash"
    options = {"thinking": {"type": "disabled"}}
    messages = [
        {
            "role": "system",
            "content": "城市或温度单位缺失时先追问。信息齐全时调用 get_weather。"
            "根据工具结果用不少于一句中文回答，注明是模拟数据，查不到就如实说明。",
        },
        {"role": "user", "content": question},
    ]
    print("用户提问", question)

    # 1. 第一次请求把工具说明发给模型，模型返回函数名和 JSON 格式的参数。
    first = client.chat.completions.create(
        model=model, messages=messages, tools=tools, extra_body=options
    )
    assistant = first.choices[0].message
    if not assistant.tool_calls:
        print("模型未调用工具，直接回复", assistant.content)
        return

    # 保留模型的完整请求，其中包含每次工具调用的 id。
    messages.append(assistant)
    for call in assistant.tool_calls:
        print("1. 模型请求", call.id, call.function.name, call.function.arguments)
        if call.function.name != "get_weather":
            raise ValueError(f"未知工具 {call.function.name}")

        # 2. 解析并校验 JSON，再由 Python 真正执行函数。
        args = WeatherArgs.model_validate_json(call.function.arguments)
        result = get_weather(city=args.city, unit=args.unit)
        print("2. 本地执行", result)

        # 3. 结果用同一个 id 回填到对话中。此时还没有发出第二次请求。
        tool_message = {
            "role": "tool",
            "tool_call_id": call.id,
            "content": json.dumps(result, ensure_ascii=False),
        }
        messages.append(tool_message)
        print("3. 回填消息", tool_message)

    # 4. 把包含工具结果的完整对话发给模型，这次只需要文字回答。
    second = client.chat.completions.create(
        model=model, messages=messages, extra_body=options
    )
    print("4. 模型总结", second.choices[0].message.content)


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "杭州天气怎么样？"
    try:
        main(question)
    except OpenAIError as exc:
        raise SystemExit(
            f"模型请求失败（{type(exc).__name__}），请检查网络及 API 配置。"
        ) from None
