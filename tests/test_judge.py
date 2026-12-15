from rag_eval.judge import Judgement, judge_row, parse_grade, parse_yes_no, split_claims, summarize
from rag_eval.rag import REFUSAL


def test_split_claims_handles_sentences_bullets_and_code():
    answer = "Use one worker.\n- Set workers to 1 in the config\n1. Run the tests again\n```bash\nnpx playwright test --workers=1\n```"
    claims = split_claims(answer)
    assert claims[0] == "Use one worker." or claims[0].startswith("Use one")   # 3-word minimum may drop short ones
    assert "Set workers to 1 in the config" in claims
    assert "Run the tests again" in claims
    assert claims[-1] == "Code example:\nnpx playwright test --workers=1"


def test_split_claims_keeps_numbers_at_the_start_of_a_sentence():
    assert split_claims("30 seconds is the default timeout.") == ["30 seconds is the default timeout."]


def test_split_claims_closes_an_unfinished_code_block():
    assert split_claims("```js\nconst a = 1;")[-1].startswith("Code example")


def test_parse_yes_no():
    assert parse_yes_no("Yes, it is there") == "YES"
    assert parse_yes_no("NO.") == "NO"
    assert parse_yes_no("unclear rambling") == "NO"          # unclear counts as not supported
    assert parse_yes_no("The answer is not supported") == "NO"


def test_parse_grade_prefers_the_verdict_line():
    assert parse_grade("it is not wrong really\nVERDICT: PARTLY") == "partly"
    assert parse_grade("the answer is correct") == "correct"
    assert parse_grade("it is wrong, then correct, finally wrong") == "wrong"
    assert parse_grade("no idea") == "unclear"


def row(**changes):
    base = {"id": "q1", "type": "single", "question": "Q?", "expected_answer": "30 seconds.",
            "app_answer": "The default is 30 seconds.", "label": ""}
    return {**base, **changes}


def scripted(claim_reply, grade_reply):
    def chat(system, user, **kwargs):
        return claim_reply if "You check one claim" in system else grade_reply
    return chat


def test_refusal_is_detected_without_calling_the_model():
    def boom(*a, **k):
        raise AssertionError("model should not be called")
    result = judge_row(row(app_answer=REFUSAL, label="refused"), "ctx", "m", boom)
    assert (result.judge, result.faithfulness, result.agrees) == ("refused", "", True)


def test_unsupported_claim_is_flagged_and_saved():
    result = judge_row(row(), "ctx", "m", scripted("NO", "VERDICT: WRONG"))
    assert result.faithfulness == "unsupported"
    assert result.unsupported_claims == ["The default is 30 seconds."]
    assert result.judge == "wrong"


def test_unanswerable_question_with_an_answer_is_wrong_without_grading():
    result = judge_row(row(type="unanswerable"), "ctx", "m", scripted("YES", "VERDICT: CORRECT"))
    assert result.judge == "wrong"


def test_agreement_is_none_without_a_human_label():
    assert Judgement("q", "single", "", "correct", "supported").agrees is None


def test_summary_with_and_without_labels():
    labeled = [Judgement("a", "single", "correct", "correct", "supported"),
               Judgement("b", "single", "wrong", "partly", "unsupported")]
    text = summarize(labeled, "m")
    assert "1 of 2 rows" in text and "b: wrong -> partly" in text
    unlabeled = [Judgement("a", "single", "", "correct", "supported")]
    assert "No human labels" in summarize(unlabeled, "m", stale=2)
    assert "2 questions retrieved different chunks" in summarize(unlabeled, "m", stale=2)
