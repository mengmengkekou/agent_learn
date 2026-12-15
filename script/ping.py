import os
import time

from dotenv import load_dotenv
from openai import OpenAI,OpenAIError

#加载apikey文件
load_dotenv()

#读取key
API_KEY = os.getenv("DEEPSEEK_API_KEY")

if not API_KEY:
    raise ValueError("API_KEY not set")

#创建deepseek客户端
DeekseepClient = OpenAI(api_key=API_KEY,
                        base_url="https://api.deepseek.com")

#设置问题
question = "蓝桥杯应该怎么准备"

print("===== DeepSeek API Ping =====")
print(f"问题: {question}")
try:
    #记录开始时间
    start_time = time.time()

    #调用大模型
    response = DeekseepClient.chat.completions.create(
                model="deepseek-flash",
                messages=[
                    {
                        "role": "user",
                        "content": question,
                    }
                ],
                stream=False,
            )
    print("response 类型:", type(response))
    print("response 内容:", repr(response))
    #记录结束时间
    end_time = time.time()

    # 7. 获取 AI 回复
    answer = response.choices[0].message.content

    # 8. 获取 Token 用量
    usage = response.usage

    print("\nAI 回复:")
    print(answer)

    print(f"\n请求耗时: {end_time - start_time:.2f} 秒")

    print("\nToken 用量:")
    print(f"输入 Token: {usage.prompt_tokens}")
    print(f"输出 Token: {usage.completion_tokens}")
    print(f"总计 Token: {usage.total_tokens}")

    print("\n请求成功！")

except OpenAIError as e:
    print("调用失败")