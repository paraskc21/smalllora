from generate import count_citations, find_invalid_citations, is_refusal_slot


def chunk(title, number, part=None):
    return {"title_number": title, "section_number": number, "part": part or number.split(".")[0]}


CONTEXT = [
    chunk(26, "1.167(a)-1", part="1"),
    chunk(48, "51-9.101-1", part="51-9"),
    chunk(40, "60.4", part="60"),
    chunk(29, "1904.39", part="1904"),
]


def test_valid_citations_pass():
    answer = (
        "Yes. Depreciation is allowed (26 CFR 1.167(a)-1). It covers wear and tear "
        "(26 CFR 1.167(a)-1(b)). Records are collected under 48 CFR 51-9.101-1(a)(2); "
        "reports go to the regional office (40 CFR 60.4(b)). See 40 CFR 60.4. "
        "Report a fatality within eight hours (29 CFR 1904.39(a)(1)), as § 1904.39(a) requires. "
        "This applies under 40 CFR part 60 and 29 CFR 1904."
    )
    assert find_invalid_citations(answer, CONTEXT) == []
    assert count_citations(answer) == 8


def test_sections_not_in_context_fail():
    cases = [
        "(26 CFR 1.167(a)-2)",  # different section, same prefix
        "(26 CFR 1.167(b)-1)",  # different section
        "(26 CFR 1.167)",  # parent number only; 1.167 itself is not in context
        "(48 CFR 51-9.101-2)",
        "(40 CFR 60.41)",  # longer number sharing a prefix
        "(40 CFR 60.4-1)",
        "(41 CFR 60.4)",  # right number, wrong title
        "(40 CFR part 61)",
        "as required by § 1904.40",  # bare section reference not in context
    ]
    for text in cases:
        assert find_invalid_citations(f"Answer {text}.", CONTEXT), text


def test_parent_section_does_not_cover_suffixed_section():
    context = [chunk(26, "1.167", part="1")]
    assert find_invalid_citations("(26 CFR 1.167(a)-1)", context)
    assert find_invalid_citations("(26 CFR 1.167(a))", context) == []


def test_refusal_slots_are_about_ten_percent():
    assert sum(is_refusal_slot(i, 0.10) for i in range(200)) == 20
    assert sum(is_refusal_slot(i, 0.10) for i in range(30)) == 3
