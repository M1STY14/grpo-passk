import re


def last_boxed(text):
    """Return the content of the last \\boxed{...}, or None if there is none."""
    start = text.rfind("\\boxed{")
    if start == -1:
        return None

    # count brackets because the answer can contain them, e.g. \frac{1}{2}
    start += len("\\boxed{")
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        if depth == 0:
            return text[start:i]
    return None


def to_number(text):
    """Convert text to a number. If there are several numbers, use the last one."""
    text = re.sub(r"\\text\{[^}]*\}", "", text)
    for symbol in ["\\$", "$", "\\%", "%", "\\!"]:
        text = text.replace(symbol, "")

    fraction = re.search(r"\\d?frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", text)
    if fraction:
        try:
            return float(fraction.group(1)) / float(fraction.group(2))
        except (ValueError, ZeroDivisionError):
            return None

    numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if len(numbers) == 0:
        return None
    return float(numbers[-1].replace(",", ""))


def extract_answer(text):
    """Answer from \\boxed{}, or the last number in the text if there is no box."""
    boxed = last_boxed(text)
    if boxed is not None:
        number = to_number(boxed)
        if number is not None:
            return number
    return to_number(text)


def is_correct_gsm8k(text, solution):
    answer = extract_answer(text)
    if answer is None:
        return False
    return abs(answer - solution) < 1e-4


def is_correct_math(text, solution):
    """MATH answers can be expressions (fractions, roots...), so we use math-verify."""
    from math_verify import parse, verify

    boxed = last_boxed(text)
    if boxed is None:
        return False
    return verify(parse("\\boxed{" + solution + "}"), parse("\\boxed{" + boxed + "}"))
