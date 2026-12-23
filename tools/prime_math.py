"""Exact grading of one closed-form number in LaTeX. Standard library only, no eval. See docs/PRIME_EVAL.md."""

import math
import re
from decimal import Decimal, DecimalException, localcontext
from fractions import Fraction

PRECISION = 80
TOLERANCE = Decimal("1e-50")
MAX_TEXT = 2000
MAX_BITS = 200_000
MAX_DEPTH = 40
PI = Decimal(
    "3.14159265358979323846264338327950288419716939937510"
    "58209749445923078164062862089986280348253421170679821480865132823"
)
TOKEN = re.compile(r"\s*(\\[a-zA-Z]+|[0-9]+(?:\.[0-9]+)?|\.[0-9]+|[-+*/^!(){}\[\]]|e(?![a-zA-Z]))")
# Presentation only. None of these changes the value.
IGNORED = re.compile(r"\\(?:left|right|displaystyle|limits|[bB]igg?[lr]?)(?![a-zA-Z])|\\[,;:! ]|~")
DEGREES = re.compile(r"\^\s*(?:\{\s*\\circ\s*\}|\\circ(?![a-zA-Z]))")
SEPARATOR = re.compile(r"(?<=[0-9])(?:\\,|\\;|\\:|\\ |~|\{,\}|,\\!|,\\,)(?=[0-9]{3}(?![0-9]))")
GROUPED = re.compile(r"(?<![0-9.])[0-9]{1,3}(?:,[0-9]{3})+(?![0-9])")
SIGNS = str.maketrans({"−": "-", "–": "-", "×": "*", "·": "*", "π": r"\pi "})


class Unreadable(ValueError):
    """The text is not one closed-form real number."""


def decimal(value):
    return Decimal(value.numerator) / Decimal(value.denominator) if isinstance(value, Fraction) else value


def combine(a, b, exact, approximate):
    if isinstance(a, Fraction) and isinstance(b, Fraction):
        return exact(a, b)
    return approximate(decimal(a), decimal(b))


def divide(a, b):
    if b == 0:
        raise Unreadable("Division by zero")
    return combine(a, b, lambda x, y: x / y, lambda x, y: x / y)


def multiply(a, b):
    return combine(a, b, lambda x, y: x * y, lambda x, y: x * y)


def root(value, degree):
    if not isinstance(degree, Fraction) or degree.denominator != 1 or not 2 <= degree <= 64:
        raise Unreadable("Unsupported root")
    n = int(degree)
    if value < 0:
        if n % 2 == 0:
            raise Unreadable("Not a real number")
        return -root(-value, degree)
    if isinstance(value, Fraction):
        parts = [round(Decimal(p) ** (Decimal(1) / n)) for p in (value.numerator, value.denominator)]
        if parts[0] ** n == value.numerator and parts[1] ** n == value.denominator:
            return Fraction(*parts)
    x = decimal(value)
    return x.sqrt() if n == 2 else x ** (Decimal(1) / n)


def power(base, exponent):
    if isinstance(exponent, Fraction) and exponent.denominator == 1:
        n = int(exponent)
        if base == 0 and n < 0:
            raise Unreadable("Division by zero")
        if isinstance(base, Fraction):
            bits = max(base.numerator.bit_length(), base.denominator.bit_length())
            if bits * abs(n) > MAX_BITS:
                raise Unreadable("Number too large")
            return base**n
        return base**n
    if isinstance(exponent, Fraction) and 2 <= exponent.denominator <= 64:
        return power(root(base, Fraction(exponent.denominator)), Fraction(exponent.numerator))
    if base <= 0:
        raise Unreadable("Not a real number")
    return decimal(base) ** decimal(exponent)


def whole(value, limit):
    if not isinstance(value, Fraction) or value.denominator != 1 or not 0 <= value <= limit:
        raise Unreadable("Expected a small integer")
    return int(value)


class Parser:
    """Recursive descent over the tokens of one expression."""

    def __init__(self, text):
        self.tokens = []
        position = 0
        text = text.strip()
        while position < len(text):
            match = TOKEN.match(text, position)
            if not match:
                raise Unreadable("Unexpected symbol")
            self.tokens.append(match[1])
            position = match.end()
        self.index = 0
        self.depth = 0

    def peek(self):
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def take(self, expected=None):
        token = self.peek()
        if token is None or (expected is not None and token != expected):
            raise Unreadable("Unexpected end or symbol")
        self.index += 1
        return token

    def parse(self):
        value = self.total()
        if self.peek() is not None:
            raise Unreadable("Trailing text")
        return value

    def total(self):
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise Unreadable("Expression too deep")
        value = self.product()
        while self.peek() in ("+", "-"):
            sign = 1 if self.take() == "+" else -1
            other = multiply(Fraction(sign), self.product())
            value = combine(value, other, lambda x, y: x + y, lambda x, y: x + y)
        self.depth -= 1
        return value

    def product(self):
        if self.peek() in ("+", "-"):
            sign = -1 if self.take() == "-" else 1
            return multiply(Fraction(sign), self.product())
        value = self.factor()
        while (token := self.peek()) is not None and token not in ("+", "-", ")", "}", "]"):
            if token in ("*", r"\cdot", r"\times"):
                self.take()
                value = multiply(value, self.signed())
            elif token in ("/", r"\div"):
                self.take()
                value = divide(value, self.signed())
            elif token[0].isdigit() or token[0] == ".":
                # "2 3" is a typing error or a mixed number, not a product.
                raise Unreadable("Adjacent numbers")
            else:
                value = multiply(value, self.factor())
        return value

    def signed(self):
        if self.peek() == "-":
            self.take()
            return multiply(Fraction(-1), self.factor())
        return self.factor()

    def factor(self):
        value = self.atom()
        while self.peek() in ("^", "!"):
            if self.take() == "!":
                if self.peek() == "!":
                    raise Unreadable("Unsupported double factorial")
                value = Fraction(math.factorial(whole(value, 3000)))
                continue
            exponent = self.group() if self.peek() == "{" else self.short()
            value = power(value, exponent)
        return value

    def group(self, left="{", right="}"):
        self.take(left)
        value = self.total()
        self.take(right)
        return value

    def short(self):
        """Read a LaTeX argument. Without braces it is one character, as in \\frac12."""
        token = self.peek()
        if token == "{":
            return self.group()
        if token and token.isdigit() and len(token) > 1:
            self.tokens[self.index] = token[1:]
            return Fraction(int(token[0]))
        return self.atom()

    def atom(self):
        token = self.take()
        if token[0].isdigit() or token[0] == ".":
            return Fraction(token)
        if token in ("(", "[", "{"):
            self.index -= 1
            return self.group(token, {"(": ")", "[": "]", "{": "}"}[token])
        if token in (r"\frac", r"\dfrac", r"\tfrac", r"\cfrac"):
            above = self.short()
            return divide(above, self.short())
        if token in (r"\binom", r"\dbinom", r"\tbinom"):
            n = whole(self.short(), 20_000)
            return Fraction(math.comb(n, whole(self.short(), 20_000)))
        if token == r"\sqrt":
            degree = self.group("[", "]") if self.peek() == "[" else Fraction(2)
            return root(self.short(), degree)
        if token == r"\pi":
            return PI
        if token == "e":
            return Decimal(1).exp()
        if token in (r"\ln", r"\log"):
            if token == r"\log":
                raise Unreadable("Ambiguous logarithm base")
            value = self.factor()
            if value <= 0:
                raise Unreadable("Not a real number")
            return decimal(value).ln()
        raise Unreadable("Unsupported command")


def evaluate(text):
    """Return a Fraction for a rational value, else a Decimal. Raise Unreadable for anything else."""
    if len(text) > MAX_TEXT:
        raise Unreadable("Expression too long")
    text = IGNORED.sub(" ", SEPARATOR.sub("", text.translate(SIGNS)))
    text = DEGREES.sub("", GROUPED.sub(lambda m: m[0].replace(",", ""), text)).strip()
    if text.startswith("$") and text.endswith("$"):
        text = text.strip("$")
    try:
        with localcontext() as context:
            context.prec = PRECISION
            value = Parser(text).parse()
            return value if isinstance(value, Fraction) else +value
    except (DecimalException, ArithmeticError, RecursionError) as exc:
        raise Unreadable(str(exc)) from None


def equal(a, b):
    if isinstance(a, Fraction) and isinstance(b, Fraction):
        return a == b
    with localcontext() as context:
        context.prec = PRECISION
        x, y = decimal(a), decimal(b)
        return abs(x - y) <= TOLERANCE * max(abs(x), abs(y), Decimal(1))


def boxes(text):
    """Return the content of each box on the last line that has one."""
    start = text.rfind(r"\boxed")
    if start < 0:
        return []
    position = text.rfind("\n", 0, start) + 1
    found = []
    while (match := re.compile(r"(?P<sign>[-−]\s*)?\\boxed\s*\{").search(text, position)) is not None:
        depth, position = 1, match.end()
        while position < len(text) and depth:
            if text[position] in "{}" and text[position - 1] != "\\":
                depth += 1 if text[position] == "{" else -1
            position += 1
        if depth or match["sign"]:
            return []
        found.append(text[match.end() : position - 1])
    return found


def value(box):
    """Read the number in one box. Accept a restated unknown, a unit and an added approximation."""
    box = re.split(r"\\approx(?![a-zA-Z])", box)[0]
    box = re.sub(r"\\(?:text|mathrm)\s*\{[^{}]*\}[\s.]*$", "", box.strip())
    return evaluate(box.rsplit("=", 1)[-1].strip().rstrip("."))


def correct(text, gold):
    """Every box on the last boxed line must hold the reference value. Two different values are a hedge."""
    found = boxes(text)
    try:
        return bool(found) and all(equal(value(box), evaluate(gold)) for box in found)
    except Unreadable:
        return False
