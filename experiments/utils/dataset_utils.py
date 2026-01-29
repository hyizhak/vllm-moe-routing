import random

def format_gsm8k_prompt(question):
    return f"You are a helpful assistant. Solve the following problem step-by-step and you must provide the final answer in the end.\nReminder: only include the final numeric answer on the last line. Question: {question}\nAnswer:"

def format_mcq_prompt(question):
    return f"You are a highly knowledgeable assistant. Reason step by step, and then choose the best answer to the following question.\nRespond with the letter corresponding to the correct choice: A, B, C, or D. Question: {question}\nAnswer:"

def format_humaneval_prompt(question):
    return f"You are an intelligent programming assistant. Complete the python function provided. Return only the code logic inside the function. Do not include any explanations. Write a solution to the following problem and make sure that it passes the tests:\n```python\n{question}\n```\n"

def maybe_oversample_requests(requests, target_count):
    """Oversample the list of requests to reach the target count."""
    if len(requests) >= target_count:
        return requests[:target_count]
    
    if len(requests) < target_count:
        additional = random.choices(requests, k=target_count - len(requests))
        oversampled = requests + additional
    return oversampled