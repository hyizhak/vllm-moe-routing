import random

def format_gsm8k_prompt(question):
    return f"You are a helpful assistant. Solve the following problem step-by-step and you must provide the final answer in the end.\nReminder: only include the final numeric answer on the last line. Question: {question}\nAnswer:"

# The standard 8 chain-of-thought exemplars (Wei et al.), one (Q, A) pair per
# entry so callers can take the first n for an n-shot prompt.
GSM8K_FEWSHOT_EXEMPLARS = [
    ("There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
     "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. The answer is 6."),
    ("If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
     "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5."),
    ("Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
     "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. The answer is 39."),
    ("Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?",
     "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. The answer is 8."),
    ("Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?",
     "Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9. The answer is 9."),
    ("There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?",
     "There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers were added. 9 + 20 is 29. The answer is 29."),
    ("Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?",
     "Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more, he had 35 - 2 = 33 golf balls. The answer is 33."),
    ("Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
     "Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 dollars left. 23 - 15 is 8. The answer is 8."),
]

def format_gsm8k_fewshot_prompt(question, n_shots=8):
    n = max(0, min(n_shots, len(GSM8K_FEWSHOT_EXEMPLARS)))
    if n == 0:
        return format_gsm8k_prompt(question)
    shots = "\n\n".join(
        f"Q: {q}\nA: {a}" for q, a in GSM8K_FEWSHOT_EXEMPLARS[:n]
    )
    return f"{shots}\n\nQ: {question}\nA:"

def format_gsm8k_8shot_prompt(question):
    return format_gsm8k_fewshot_prompt(question, n_shots=8)

def format_mcq_prompt(question):
    return f"You are a highly knowledgeable assistant. Reason step by step, and then choose the best answer to the following question.\nRespond with the letter corresponding to the correct choice: A, B, C, or D. Question: {question}\nAnswer:"

def format_humaneval_prompt(question):
    return f"You are an intelligent programming assistant. Complete the python function provided. Return only the code logic inside the function. Do not include any explanations. Write a solution to the following problem and make sure that it passes the tests:\n```python\n{question}\n```\n"

# Solved completion exemplars for few-shot HumanEval. Deliberately NOT drawn
# from HumanEval's 164 problems (every one of those is in the eval pool, so
# reusing them as shots would leak solutions); written in the same
# signature+docstring style instead.
HUMANEVAL_FEWSHOT_EXEMPLARS = [
    ('def sum_of_squares(numbers: list) -> int:\n    """Return the sum of the squares of the given integers.\n    >>> sum_of_squares([1, 2, 3])\n    14\n    >>> sum_of_squares([])\n    0\n    """\n',
     '    return sum(x * x for x in numbers)\n'),
    ('def count_vowels(text: str) -> int:\n    """Count the vowels (a, e, i, o, u, case-insensitive) in the text.\n    >>> count_vowels("Hello World")\n    3\n    >>> count_vowels("xyz")\n    0\n    """\n',
     '    return sum(1 for ch in text.lower() if ch in "aeiou")\n'),
    ('def second_largest(numbers: list) -> int:\n    """Return the second largest distinct value in the list.\n    Assumes at least two distinct values exist.\n    >>> second_largest([4, 1, 3, 4, 2])\n    3\n    """\n',
     '    distinct = sorted(set(numbers), reverse=True)\n    return distinct[1]\n'),
    ('def is_balanced(s: str) -> bool:\n    """Return True if the parentheses in s are balanced.\n    Only considers the characters \'(\' and \')\'.\n    >>> is_balanced("(())")\n    True\n    >>> is_balanced(")(")\n    False\n    """\n',
     '    depth = 0\n    for ch in s:\n        if ch == "(":\n            depth += 1\n        elif ch == ")":\n            depth -= 1\n            if depth < 0:\n                return False\n    return depth == 0\n'),
]

def format_humaneval_fewshot_prompt(question, n_shots=2):
    n = max(0, min(n_shots, len(HUMANEVAL_FEWSHOT_EXEMPLARS)))
    if n == 0:
        return format_humaneval_prompt(question)
    shots = "\n".join(
        f"### Problem:\n```python\n{sig}```\n### Solution:\n```python\n{sig}{sol}```\n"
        for sig, sol in HUMANEVAL_FEWSHOT_EXEMPLARS[:n]
    )
    return (
        "You are an intelligent programming assistant. Complete the python "
        "function provided. Return only the code logic inside the function. "
        "Do not include any explanations. Here are examples of completed "
        "problems:\n\n"
        f"{shots}\n"
        "Write a solution to the following problem and make sure that it "
        f"passes the tests:\n```python\n{question}\n```\n"
    )

def maybe_oversample_requests(requests, target_count):
    """Oversample the list of requests to reach the target count."""
    if len(requests) >= target_count:
        return requests[:target_count]
    
    if len(requests) < target_count:
        additional = random.choices(requests, k=target_count - len(requests))
        oversampled = requests + additional
    return oversampled