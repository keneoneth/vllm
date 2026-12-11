"""Exact frozen grading function bodies; no dataset or API dependency."""
import ast
import re
INVALID = -9999999
ANSWER_PATTERN = '(?i)Answer[ \\t]*:[ \\t]*\\$?([A-D])\\$?'
def reference_constants():
    return {"ANSWER_PATTERN_MULTICHOICE": ANSWER_PATTERN}

def get_answer_value(answer_str):
    answer_str = answer_str.replace(",", "")
    numbers = re.findall(r"\d+", answer_str)
    if not numbers:
        return INVALID
    try:
        return ast.literal_eval(numbers[-1])
    except SyntaxError:
        return INVALID

def grade(text, expected):
    match = re.search(reference_constants()["ANSWER_PATTERN_MULTICHOICE"], text)
    answer = match.group(1) if match else None
    return {
        "extracted_answer": answer,
        "correct": answer == expected,
        "invalid": answer is None,
    }
