import json
from langchain_openai import ChatOpenAI
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent

def dataframe_agent(openai_api_key, df, query):
    model = ChatOpenAI(
        model="deepseek-chat",
        openai_api_key=openai_api_key,
        openai_api_base="https://api.deepseek.com",
        temperature=0,
    )

    agent = create_pandas_dataframe_agent(
        llm=model,
        df=df,
        verbose=True,
        agent_executor_kwargs={"handle_parsing_errors": True}
    )

    format_instructions = """

        你必须按照以下步骤操作：
        1. 首先在 Thought 阶段分析问题。
        2. 如果需要计算，在 Action 阶段调用工具。
        3. 只有当你确定了最终答案，且在输出 'Final Answer:' 这几个字之后，才可以使用 JSON 格式。

        最终答案的格式要求（仅限 Final Answer 之后）：
        - 文字回答：{"answer": "具体内容"}
        - 表格回答：{"table": {"columns": ["A"], "data": [[1]]}}

        注意：在 Final Answer 之前，严禁使用任何 { 或 } 字符。
        """

    full_query = query + format_instructions

    try:
        response = agent.invoke({"input": full_query})
        output_str = response["output"]
        return json.loads(output_str)
    except Exception as e:
        # 兜底：如果 JSON 解析还是失败，返回原始文本
        return {"answer": response.get("output", str(e)) if 'response' in locals() else str(e),
                "status": "parsing_failed"}