"""System prompts and the page evidence extraction template."""

SYSTEM_PROMPT_IMAGE = "You are an agent designed to accomplish tasks.\n\nYour goal is to provide a comprehensive, objective, and well-researched answer to the user\\'s query. You have access to multiple tools. Please read each tool\\'s description and parameters carefully. There is no limit on how many times tools can be used. Please reason and respond in the same language as the user\\'s question, unless the user explicitly requests otherwise. Put your final answer between <answer> and </answer>."
SYSTEM_PROMPT_TEXT = "You are an agent designed to accomplish tasks.\n\nYour goal is to provide a comprehensive, objective, and well-researched answer to the user\\'s query. You have access to multiple tools. Please read each tool\\'s description and parameters carefully. There is no limit on how many times tools can be used. Please reason and respond in the same language as the user\\'s question, unless the user explicitly requests otherwise. Put your final answer between <answer> and </answer>.\n"
EXTRACTOR_PROMPT = 'Please process the following webpage content and user goal to extract relevant information:\n\n## **Webpage Content** \n{webpage_content}\n\n## **User Goal**\n{goal}\n\n## **Task Guidelines**\n1. **Content Scanning for Rational**: Locate the **specific sections/data** directly related to the user\'s goal within the webpage content\n2. **Key Extraction for Evidence**: Identify and extract the **most relevant information** from the content, you never miss any important information, output the **full original context** of the content as far as possible, it can be more than three paragraphs, but do not exceed 2k tokens.\n3. **Summary Output for Summary**: Organize into a concise paragraph with logical flow, prioritizing clarity and judge the contribution of the information to the goal.\n\n**Final Output Format using JSON format has "rational", "evidence", "summary" fields**\n'
VDR_SYSTEM_PROMPT = "You are a helpful assistant."
VDR_PROMPT = """You are a impartial judge evaluating whether a deep research report contains the correct answer.

[Question]
{question}

[Correct Answer]
{reference_answer}

[Deep Research Report]
{assistant_answer}

Task: Determine if the deep research report contains the correct answer anywhere in its content.

Instructions:
1. Read through the entire research report carefully
2. Look for the correct answer anywhere in the report (it may be embedded in paragraphs, tables, or sections)
3. Check if the information in the report is consistent with the correct answer
4. The answer does NOT need to be in a specific format or labeled as "final answer"
5. Provide your reasoning
6. Answer with "yes" if the report contains the correct answer, "no" if it doesn't or contradicts it

Output format:
correct: [yes/no]
reasoning: [your explanation]
"""
