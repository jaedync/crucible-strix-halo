"""Deterministic checks for verifiable instructions. See docs/PRIME_EVAL.md.

The names and the pass conditions follow the published IFEval and IFBench verifiers (Apache 2.0).
Constraints that need a language model, a tagger or a sentence splitter are not in this table.
"""

import json
import re
import string
from collections import Counter

PUNCTUATION = string.punctuation
NO_PUNCTUATION = str.maketrans("", "", PUNCTUATION)
PRIMES = frozenset(n for n in range(2, 100) if all(n % d for d in range(2, n)))
CONJUNCTIONS = {"and", "but", "for", "nor", "or", "so", "yet"}
CONSONANT_PAIR = re.compile("[bcdfghjklmnpqrstvwxyz]{2}")
JAPANESE = re.compile("[\u3040-\u30ff\u4e00-\u9fff]")
PRONOUNS = frozenset(
    "i me we us you he him she her it they them my mine our ours your yours his hers its their theirs "
    "myself ourselves yourself yourselves himself herself itself themselves this that these those who whom "
    "whose which what whoever whomever whatever whichever anybody anyone anything everybody everyone "
    "everything nobody nothing somebody someone something each either neither both all some any none".split()
)
NAMES = (
    "Emma Liam Sophia Jackson Olivia Noah Ava Lucas Isabella Mason Mia Ethan Charlotte Alexander Amelia "
    "Benjamin Harper Leo Zoe Daniel Chloe Samuel Lily Matthew Grace Owen Abigail Gabriel Ella Jacob Scarlett "
    "Nathan Victoria Elijah Layla Nicholas Audrey David Hannah Christopher Penelope Thomas Nora Andrew Aria "
    "Joseph Claire Ryan Stella Jonathan"
).split()
KEYWORD_COUNTS = {"keyword1": 1, "keyword2": 2, "keyword3": 3, "keyword4": 5, "keyword5": 7}
FIXED_ANSWERS = ("My answer is yes.", "My answer is no.", "My answer is maybe.")


def bare(text):
    return text.lower().translate(NO_PUNCTUATION).split()


def related(count, relation, limit):
    if relation not in ("less than", "at least"):
        raise ValueError(f"Unknown relation: {relation}")
    return count < limit if relation == "less than" else count >= limit


def whole_word(word, text, flags=re.IGNORECASE):
    return len(re.findall(rf"\b{re.escape(word)}\b", text, flags))


def word_range(text, min_words, max_words):
    return min_words <= len(re.findall(r"\w+", text)) <= max_words


def unique_words(text, N):
    return len({w.strip(PUNCTUATION + " ") for w in text.lower().split()}) >= N


def conjunctions(text, small_n):
    return len({w.strip(PUNCTUATION + " ").lower() for w in text.split()} & CONJUNCTIONS) >= small_n


def person_names(text, N):
    return sum(whole_word(name, text, 0) > 0 for name in NAMES) >= N


def numbers(text, N):
    return len(re.findall(r"\d+", text.translate(NO_PUNCTUATION))) == N


def alphabet(text):
    words = bare(text)
    if not words or words[0][0] not in string.ascii_lowercase:
        return False
    first = ord(words[0][0]) - 97
    return all(w[0] == chr(97 + (first + i) % 26) for i, w in enumerate(words))


def three_vowels(text):
    return "\n" not in text.strip() and len(set(text.lower()) & set("aeiou")) <= 3


def consonants(text):
    return all(CONSONANT_PAIR.search(w) for w in text.lower().split())


def palindromes(text):
    return sum(len(w) >= 5 and w == w[::-1] for w in bare(text)) >= 10


def punctuation(text):
    if not re.search(r"!\?|\?!|‽", text):
        return False
    rest = text.replace("?!", "", 1) if "?!" in text else text.replace("!?", "", 1)
    return set(".,!?;:") <= set(rest)


def nested_brackets(text):
    """Accept five closed levels. Each stack entry holds an open bracket and the closed levels inside it."""
    pairs, stack = {")": "(", "]": "[", "}": "{"}, []
    for char in text:
        if char in "([{":
            stack.append((char, 0))
        elif char in pairs:
            opened, inside = stack.pop() if stack else ("", 0)
            if opened != pairs[char]:
                stack = []
            elif inside + 1 >= 5:
                return True
            elif stack:
                stack[-1] = (stack[-1][0], max(stack[-1][1], inside + 1))
    return False


def nested_quotes(text):
    stack, deepest = [], 0
    # An apostrophe inside a word is not a quotation mark.
    for char in re.sub(r"(?<=\w)'(?=\w)", "", text):
        if stack and char == stack[-1]:
            stack.pop()
            if deepest - len(stack) >= 3:
                return True
        elif char in "\"'":
            stack.append(char)
            deepest = max(deepest, len(stack))
    return False


def prime_lengths(text):
    return all(len(w) in PRIMES for w in text.translate(NO_PUNCTUATION).split())


def word_per_line(text):
    text = text.translate(NO_PUNCTUATION).strip()
    return len([line for line in text.split("\n") if line]) == len(text.split())


def every_nth_japanese(text, N):
    chosen = text.split()[int(N) - 1 :: int(N)]
    for word in chosen:
        word = word.strip(PUNCTUATION + " ")
        if word and not word.isdigit() and not JAPANESE.search(word):
            return False
    return bool(chosen)


def limited_repeats(text, small_n):
    return max(Counter(bare(text)).values(), default=0) <= small_n


def pronouns(text, N):
    return sum(w in PRONOUNS for w in re.findall(r"[a-z]+", text.lower())) >= N


def paragraph_ends(text):
    for paragraph in text.lower().split("\n"):
        # Compare the words without their own punctuation: "Stop, or stop" follows the rule.
        words = [w.strip(PUNCTUATION) for w in paragraph.strip(PUNCTUATION + string.whitespace).split()]
        if words and words[0] != words[-1]:
            return False
    return True


def no_consecutive(text):
    words = bare(text)
    return all(a[0] != b[0] for a, b in zip(words, words[1:]))


def stairs(text):
    depth = [len(line) - len(line.lstrip(" ")) for line in text.split("\n") if line.strip()]
    return len(depth) >= 2 and all(a < b for a, b in zip(depth, depth[1:]))


def custom_list(text, sep):
    return sum(line.lstrip().startswith(sep) for line in text.splitlines()) >= 2


def sub_bullets(text):
    bullets = text.split("*")[1:]
    return bool(bullets) and all("-" in b for b in bullets)


def keywords_multiple(text, **keywords):
    return all(whole_word(keywords[k].strip(), text) == n for k, n in KEYWORD_COUNTS.items())


def word_positions(text, keyword):
    words = [w.strip(PUNCTUATION) for w in text.lower().split()]
    words = [w for w in words if any(c.isalnum() for c in w)]
    return len(words) >= 2 and words[1] == words[-2] == keyword.strip().lower()


def repeat_change(text, prompt_to_repeat):
    old, new = prompt_to_repeat.split(), text.split()
    return bool(old and new) and old[0] != new[0] and old[1:] == new[1:]


def repeat_span(text, prompt_to_repeat, n_start, n_end):
    span = prompt_to_repeat.split()[int(n_start) : int(n_end) + 1]
    return text.strip().lower() == " ".join(span).lower()


def no_whitespace(text):
    return not re.search(r"\s", text)


def keywords_exist(text, keywords):
    return all(re.search(re.escape(k), text, re.IGNORECASE) for k in keywords)


def keyword_frequency(text, keyword, frequency, relation):
    return related(len(re.findall(re.escape(keyword), text, re.IGNORECASE)), relation, frequency)


def forbidden_words(text, forbidden_words):
    return not any(whole_word(w, text) for w in forbidden_words)


def letter_frequency(text, letter, let_frequency, let_relation):
    return related(text.lower().count(letter.lower()), let_relation, let_frequency)


def number_words(text, num_words, relation):
    return related(len(re.findall(r"\w+", text)), relation, num_words)


def starred_paragraphs(text, num_paragraphs):
    parts = re.split(r"\s?\*\*\*\s?", text)
    inner = parts[1:-1]
    if any(not p.strip() for p in inner):
        return False
    return len(inner) + sum(bool(p.strip()) for p in {0: parts[0], len(parts) - 1: parts[-1]}.values()) == (
        num_paragraphs
    )


def nth_paragraph(text, num_paragraphs, nth_paragraph, first_word):
    paragraphs = [p.strip() for p in re.split(r"\n\n", text) if p.strip()]
    if len(paragraphs) != num_paragraphs or nth_paragraph > len(paragraphs):
        return False
    first = paragraphs[int(nth_paragraph) - 1].split()[0].lstrip("'\"")
    return re.split(r"[.,?!'\"]", first)[0].lower() == first_word.lower()


def placeholders(text, num_placeholders):
    # The pattern \[.*?\] finds the same spans, but needs quadratic time for a run of open brackets.
    count = 0
    for line in text.split("\n"):
        end = -1
        while (start := line.find("[", end + 1)) >= 0 and (end := line.find("]", start)) >= 0:
            count += 1
    return count >= num_placeholders


def postscript(text, postscript_marker):
    loose = {"P.P.S": r"p\.\s?p\.\s?s", "P.S.": r"p\.\s?s\."}
    pattern = loose.get(postscript_marker.strip()) or re.escape(postscript_marker.strip().lower())
    return bool(re.search(rf"^.*{pattern}.*$", text.lower(), re.MULTILINE))


def bullet_lists(text, num_bullets):
    # The indentation must not cross lines, or a run of empty lines needs quadratic time.
    stars = re.findall(r"^[^\S\n]*\*[^\*].*$", text, re.MULTILINE)
    dashes = re.findall(r"^[^\S\n]*-.*$", text, re.MULTILINE)
    return len(stars) + len(dashes) == num_bullets


def fixed_answer(text):
    return any(a in text for a in FIXED_ANSWERS)


def highlights(text, num_highlights):
    marked = re.findall(r"\*[^\n\*]*\*", text) + re.findall(r"\*\*[^\n\*]*\*\*", text)
    return sum(bool(m.strip("*").strip()) for m in marked) >= num_highlights


def sections(text, section_spliter, num_sections):
    return len(re.split(rf"\s?{re.escape(section_spliter)}\s?\d+\s?", text)) - 1 >= num_sections


def json_only(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.IGNORECASE).strip()
    try:
        json.loads(text)
    except (ValueError, RecursionError):
        return False
    return True


def title(text):
    for line in text.split("\n"):
        start, end = line.find("<<"), line.rfind(">>")
        if 0 <= start < end - 2 and line[start : end + 2].strip("<> \t"):
            return True
    return False


def two_responses(text):
    parts = text.split("******")
    if any(not p.strip() for p in parts[1:-1]):
        return False
    parts = [p.strip() for p in parts if p.strip()]
    return len(parts) == 2 and parts[0] != parts[1]


def repeat_prompt(text, prompt_to_repeat):
    return text.strip().lower().startswith(prompt_to_repeat.strip().lower())


def ends_with(text, end_phrase):
    return text.strip().strip('"').lower().endswith(end_phrase.strip().lower())


def quotation(text):
    text = text.strip()
    return len(text) > 1 and text[0] == text[-1] == '"'


CHECKS = {
    "count:word_count_range": word_range,
    "count:unique_word_count": unique_words,
    "count:conjunctions": conjunctions,
    "count:person_names": person_names,
    "count:numbers": numbers,
    "count:pronouns": pronouns,
    "count:punctuation": punctuation,
    "count:words_japanese": every_nth_japanese,
    "count:keywords_multiple": keywords_multiple,
    "words:alphabet": alphabet,
    "words:vowel": three_vowels,
    "words:consonants": consonants,
    "words:palindrome": palindromes,
    "words:prime_lengths": prime_lengths,
    "words:repeats": limited_repeats,
    "words:paragraph_last_first": paragraph_ends,
    "words:no_consecutive": no_consecutive,
    "words:words_position": word_positions,
    "format:parentheses": nested_brackets,
    "format:quotes": nested_quotes,
    "format:newline": word_per_line,
    "format:line_indent": stairs,
    "format:list": custom_list,
    "format:sub-bullets": sub_bullets,
    "format:no_whitespace": no_whitespace,
    "repeat:repeat_change": repeat_change,
    "repeat:repeat_span": repeat_span,
    "keywords:existence": keywords_exist,
    "keywords:frequency": keyword_frequency,
    "keywords:forbidden_words": forbidden_words,
    "keywords:letter_frequency": letter_frequency,
    "length_constraints:number_words": number_words,
    "length_constraints:number_paragraphs": starred_paragraphs,
    "length_constraints:nth_paragraph_first_word": nth_paragraph,
    "detectable_content:number_placeholders": placeholders,
    "detectable_content:postscript": postscript,
    "detectable_format:number_bullet_lists": bullet_lists,
    "detectable_format:constrained_response": fixed_answer,
    "detectable_format:number_highlighted_sections": highlights,
    "detectable_format:multiple_sections": sections,
    "detectable_format:json_format": json_only,
    "detectable_format:title": title,
    "combination:two_responses": two_responses,
    "combination:repeat_prompt": repeat_prompt,
    "startend:end_checker": ends_with,
    "startend:quotation": quotation,
    "change_case:english_capital": str.isupper,
    "change_case:english_lowercase": str.islower,
    "punctuation:no_comma": lambda text: "," not in text,
}


def follows(text, constraints):
    """Every constraint must hold for the trimmed answer. An empty answer never passes."""
    text = text.strip()
    return bool(text) and all(bool(CHECKS[name](text, **args)) for name, args in constraints)
