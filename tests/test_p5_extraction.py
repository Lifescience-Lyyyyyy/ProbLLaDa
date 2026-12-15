from dataclasses import asdict

import pytest

from probllada.p5.answer_extraction import answer_protocols, extract, score


@pytest.mark.parametrize(("text","answer"),[
    ("#### 33","33"),("The answer is: 33","33"),("The answer is 33 bananas.","33"),
    ("Answer: $49,200","49200"),("Sherry needs 33 bananas.","33"),("The shortest tree is 50 feet tall.","50"),
    ("Therefore, she needs 33 bananas.","33"),("Thus, the answer is 33.","33"),("The answer is is 33.","33"),
    (r"\boxed{33}","33"),(r"\boxed{\frac{1}{2}}","1/2"),("**Answer:** $-2.5","-5/2"),
    (r"Answer: \(2.5E-2\) hours","1/40"),("Answer: -0.125","-1/8"),("Answer: 1,200.25","4801/4"),
    ("The answer is: 2/3\nFinal answer: 2/3","2/3"),("Answer: £10.","10"),
])
def test_exact_extraction(text,answer):
    result=extract(text)
    assert result.status=="parsed" and result.answer==answer
    assert score(result,answer)
    assert not score(result,"12345678")
    assert asdict(result)==asdict(extract(text))


@pytest.mark.parametrize(("text","truncated","status"),[
    ("Answer: 4\nAnswer: 5",False,"conflicting_answers"),
    ("Answer: 4 or 5",False,"ambiguous"),
    ("We compute some intermediate values. See step 44.",False,"no_answer"),
    ("Therefore she needs",True,"truncated"),
    ("Sherry needs 33",True,"truncated"),
    ("Answer: 1/0",False,"invalid_number"),
    ("Answer: 3 + 4",False,"ambiguous"),
    ("Answer: 1,02",False,"invalid_number"),
    ("The answer is 7\nAnswer: maybe",False,"ambiguous"),
])
def test_ambiguity_and_failures(text,truncated,status):
    got=extract(text,truncated=truncated)
    assert got.answer is None and got.status==status


def test_verified_calculation_and_units():
    assert extract("2+3 = 5").answer is None
    assert extract("2+3 = 5",contextual=True).answer=="5"
    assert extract("2+3 = 6",contextual=True).answer is None
    assert extract("Answer: 5 inches").unit=="inch"
    assert not score(extract("Answer: 5 inches"),"5",reference_unit="feet")
    assert extract("Answer: 5 feet\nAnswer: 5 inches").status=="conflicting_answers"
    assert extract("Answer: 5 feet\nAnswer: 5 ft").unit=="foot"
    versions=answer_protocols("The answer is 33 bananas.")
    assert versions["E1"].answer is None and versions["E2"].answer=="33"
    assert versions["E5"].status=="manual_review_pending"
