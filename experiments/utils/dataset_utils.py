def format_gsm8k_prompt(question):
    return f"You are a helpful assistant. Solve the following problem step-by-step and you must provide the final answer in the end.\nReminder: only include the final numeric answer on the last line. Question: {question}\nAnswer:"

def format_mcq_prompt(question):
    return f"You are a highly knowledgeable assistant. Please choose the best answer to the following question.\nRespond only with the letter corresponding to the correct choice: A, B, C, or D. Question: {question}\nAnswer:"