"""Regression tests for every VLM answer parser (audit of 26 Nov 2026; counts in scripts/audit_parsers.py).

The real parser functions are imported. Parsers written inline inside a pipeline function (POPE / D3 presence
yes-no, D3 box answers with </think> stripping, planner letters) are exercised by running that function with a stub
VLM that returns fixed text and writes to a temporary folder. Tests commented "Fixed bug" cover the mis-parses found
in the cached answers (rules: docs/answer_parsing.md).
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import d3_cell  # noqa: E402
import d3_decouple  # noqa: E402
import planner  # noqa: E402
import pope_cell  # noqa: E402
from depth_cell import parse_option  # noqa: E402
from handoff_tasks import boxes_clamped  # noqa: E402
from pope_handoff import parse as pope_handoff_parse  # noqa: E402
from seg_cell import parse_box  # noqa: E402

from vfmvlm.vlm import final_answer, match_label, parse_choice, thinking_unfinished  # noqa: E402


class StubVLM:
    """Stands in for a loaded VLM: answers every prompt with reply(prompt)."""

    def __init__(self, reply, key: str = "stub", output_tokens: int = 5, thinking: bool = False):
        self.reply, self.key, self.output_tokens = reply, key, output_tokens
        self.spec = {"backend": "stub"} | ({"thinking": True, "family": "qwen"} if thinking else {})

    def generate(self, images, prompt, max_new_tokens=None):
        return SimpleNamespace(text=self.reply(prompt), input_tokens=1, output_tokens=self.output_tokens,
                               reasoning_tokens=0, latency_s=0.0)

    def unload(self):
        pass


# --- 1. recognition: match_label / final_answer (src/vfmvlm/vlm.py) ---------------------------------------------

BIRDS = ["Black footed Albatross", "Laysan Albatross", "Sooty Albatross"]
AIRCRAFT = ["Boeing 717", "Boeing 737", "Boeing 737-300"]


@pytest.mark.parametrize("answer", ["Laysan Albatross", "laysan albatross", "Laysan_Albatross", "Laysan-Albatross.",
                                    "**Laysan Albatross**", "  Laysan Albatross\n"])
def test_match_label_formatting_variants(answer):
    assert match_label(answer, BIRDS) == "Laysan Albatross"


def test_match_label_longest_contained_candidate_wins():
    assert match_label("Boeing 737-300", AIRCRAFT) == "Boeing 737-300"
    assert match_label("Boeing 767-300", ["767-200", "767-300", "777-200"]) == "767-300"   # Qwen direct answers
    assert match_label("It is a Black-footed Albatross.", BIRDS) == "Black footed Albatross"


def test_match_label_no_candidate_is_invalid():
    assert match_label("None of the above", BIRDS) is None
    assert match_label("", BIRDS) is None
    assert match_label("Laysan Albatrosses", BIRDS) is None   # plural is not matched (word boundary): invalid


def test_final_answer_strips_think_trace_and_takes_last_answer_line():
    text = "<think>Maybe Sooty Albatross? Answer: Sooty</think>\nThe bill is pink.\nAnswer: Laysan Albatross"
    assert final_answer(text) == "Laysan Albatross"
    assert match_label(final_answer(text), BIRDS) == "Laysan Albatross"
    assert final_answer("<think>long trace naming Sooty Albatross</think>\n\nLaysan Albatross") == "Laysan Albatross"
    assert final_answer("Answer: **Sooty Albatross**") == "Sooty Albatross"


def test_final_answer_then_match_label_reads_a_boxed_final_answer():
    raw = ("The registration A40-GZ ... a variant of the 767-300 series, whereas a 767-200 would have fewer windows."
           "\n\nThe final answer is $\\boxed{\\text{767-300}}$")
    assert match_label(final_answer(raw), ["767-200", "767-300", "777-200"]) == "767-300"


JETS = ["767-200", "767-300", "777-200"]


def test_parse_choice_verbose_answer_reads_final_statement():
    # Fixed bug: Gemini thinking budgets were parsed by containment over the whole answer; cached raw
    # gemini25_flash_t16k fgvc_aircraft 1053316.jpg was stored as 767-200 (stated answer 767-300).
    raw = ("...approximately 35 windows. This number is characteristic of a 767-300, whereas a 767-200 would have "
           "fewer (around 24-25).\n\nTherefore, the aircraft is a 767-300.\n\n767-300")
    assert parse_choice(raw, JETS) == "767-300"
    boxed = ("The C-47 and the DC-3 ... are generally referred to as DC-3s.\n\n"
             "The final answer is $\\boxed{\\text{DC-3}}$")
    assert parse_choice(boxed, ["C-47", "DC-3", "DC-6"]) == "DC-3"


def test_parse_choice_answer_phrase_only_in_last_paragraph():
    raw = ("Since a logically correct answer is not available from the choices, I cannot answer.\n\n"
           "If I must choose, \"Fish Crow\" relates to the fish it eats.\n\nFish Crow")
    assert parse_choice(raw, ["American Crow", "Clark Nutcracker", "Fish Crow"]) == "Fish Crow"
    assert parse_choice("Compare the bills.\nAnswer: Laysan Albatross", BIRDS) == "Laysan Albatross"


def test_parse_choice_no_final_statement_is_invalid():
    # the answer was cut at the output-token limit mid-sentence: no containment over the reasoning
    cut = ("Both options show the same carton.\n\nUpon very close inspection, including the specific arrangement of "
           "the 767-300 and the 767-200 windows, the subtle creases in the wrap, the")
    assert parse_choice(cut, JETS) is None
    assert parse_choice("Both 767-200 and 767-300 are shown.\n\nIt is either 767-200 or 767-300.", JETS) is None


def test_parse_choice_anon_letters_take_final_letter():
    # Fixed bug: every option letter was "contained" in a verbose answer and the tie went to "A".
    raw = ("The query image shows a Lockheed L-1011 TriStar.\n- Image 1 shows a McDonnell Douglas DC-10.\n"
           "- Image 2 shows a Lockheed L-1011 TriStar.\n\nTherefore, the aircraft variant in the query image is the "
           "same as in option B.\n\nThe final answer is $\\boxed{B}$")
    assert parse_choice(raw, ["A", "B", "C"]) == "B"
    assert parse_choice("I will pick a representative answer.\n\nC", ["A", "B", "C"]) == "C"
    assert parse_choice("Therefore, the correct option is B.B", ["A", "B", "C"]) == "B"
    # limitation: a lone capital is read as that letter, even the article in a one-line answer
    assert match_label("A close match is the bird.", ["A", "B", "C"]) == "A"
    assert match_label("Options A and C look alike", ["A", "B", "C"]) is None


def test_parse_choice_poc_rank_number():
    opts = ["Ford Edge SUV 2012", "Buick Rainier SUV 2007", "Ford Escape SUV 2012"]   # POC rank order
    assert parse_choice("1", opts, ranked=True) == "Ford Edge SUV 2012"
    assert parse_choice("Option 2", opts, ranked=True) == "Buick Rainier SUV 2007"
    assert parse_choice("4", opts, ranked=True) is None
    assert parse_choice("1", opts) is None   # numbers mean nothing without a ranked list


def test_parse_choice_none_of_the_above_is_invalid():
    raw = "None of the above. The aircraft shown is a McDonnell Douglas MD-11, not a Boeing 717, CRJ-200"
    assert parse_choice(raw, ["Boeing 717", "CRJ-200", "CRJ-700"]) is None
    assert parse_choice("The bird is a Hooded Crow.\nAnswer: None of the above", BIRDS) is None
    # a reasoning that starts by rejecting the options but then states a choice keeps that choice
    raw = "None of the options matches perfectly.\n\nThe final answer is $\\boxed{\\text{Laysan Albatross}}$"
    assert parse_choice(raw, BIRDS) == "Laysan Albatross"


def test_match_label_alias_for_class_name_typo():
    assert match_label("Arctic Tern", ["Artic Tern", "Common Tern", "Forsters Tern"]) == "Artic Tern"
    assert match_label("Arctic Tern", ["Common Tern", "Forsters Tern"]) is None


def test_parse_choice_unfinished_qwen_thinking_trace_is_invalid():
    spec = {"thinking": True, "family": "qwen"}
    assert parse_choice("Got it, the bird looks like a Laysan Albatross. Wait", BIRDS, spec=spec) is None
    assert parse_choice("Got it ... Sooty?</think>\n\nLaysan Albatross", BIRDS, spec=spec) == "Laysan Albatross"
    assert thinking_unfinished("no tag", {"thinking": False}) is False


# --- 2. yes / no --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("answer", "expected"), [
    ("yes", 1), ("yes.", 1), ("no", 0), ("no.", 0),
    ("i did not find any trucks in this image.", 0),
    ("i did not find any bounding box detections for people in this image.", 0),
    ("there are no dogs in this image.", 0),
    ("", -1), ("maybe", -1),
])
def test_pope_handoff_parse(answer, expected):
    assert pope_handoff_parse(answer) == expected


def _pope_run(monkeypatch, tmp_path, replies: dict[str, str]) -> dict:
    monkeypatch.setattr(pope_cell, "CELL", tmp_path)
    monkeypatch.setattr(pope_cell, "load_vlm", lambda key: StubVLM(lambda p: replies[p.split(" Answer")[0]]))
    image = Image.new("RGB", (8, 8))
    rows = [{"question_id": i, "image": image, "question": q} for i, q in enumerate(replies)]
    pope_cell.vlm_answers("stub", rows, workers=1)
    return {r["id"]: r for r in map(json.loads, (tmp_path / "stub.jsonl").read_text().splitlines())}


def test_pope_cell_yes_no_rule(monkeypatch, tmp_path):
    replies = {"Is there a dog?": "Yes.", "Is there a cat?": "No, there is not.",
               "Is there a car?": "<think>yes? no, I see a truck</think>\nNo.",   # Qwen trace stripped
               "Is there a bus?": "I cannot tell."}
    out = _pope_run(monkeypatch, tmp_path, replies)
    assert [out[str(i)]["pred"] for i in range(4)] == [1, 0, 0, -1]


def test_pope_cell_yes_wins_when_both_words_present(monkeypatch, tmp_path):
    # Documented rule ("yes" anywhere wins). No cached POPE / D3 answer contains both words or starts with anything
    # but yes / no apart from 2 reasoning-first D3 answers (audit family 2), so the rule mis-scores nothing cached.
    out = _pope_run(monkeypatch, tmp_path, {"Is there a dog?": "No. Yes, there is a toy dog."})
    assert out["0"]["pred"] == 1


def test_d3_decouple_presence_rule(monkeypatch, tmp_path):
    monkeypatch.setattr(d3_cell, "CELL", tmp_path)
    replies = {"a dog": "no.", "a cat": "yes, on the sofa.", "a car": "<think>yes</think>no", "a bus": "unclear"}
    monkeypatch.setattr(d3_decouple, "load_vlm", lambda key: StubVLM(
        lambda p: next(v for k, v in replies.items() if f'"{k}"' in p)))
    Image.new("RGB", (8, 8)).save(tmp_path / "img.jpg")
    queries = [{"qid": k, "image": str(tmp_path / "img.jpg"), "text": k} for k in replies]
    rows = d3_decouple.presence("stub", queries, workers=1)
    assert {k: rows[k]["present"] for k in replies} == {"a dog": 0, "a cat": 1, "a car": 0, "a bus": -1}


# --- 3. multiple choice: CV-Bench parse_option (scripts/depth_cell.py), planner -----------------------------------

@pytest.mark.parametrize(("answer", "expected"), [
    ("A", 0), ("(B)", 1), ("B.", 1), ("(B) pedestrian", 1), ("(A) chair", 0),
    # the bug fixed on 25 Nov: the first A/B of the upper-cased text was "B" of "BY" / "BOX"
    ("The trailer (highlighted by a green box) is closer to the barrier than the car.\n\n"
     "The final answer is $\\boxed{A}$", 0),
    ("The correct answer is (B) car.\n\nLooking at the image, the car (blue box) appears closer than (A).", 1),
    ("The motorcycle is 10.0 meters away from the traffic cone.\nThe motorcycle is closer.\n\nA", 0),
    ("Answer: (A)", 0),
    # reasoning cut at the token cap, or an object named without a letter: no answer
    ("To determine which object is closer, we estimate 3D distances.\n1.  **Locate the objects:** the bus", -1),
    ("The chair is closer to the camera than the stationery.", -1),
    ("", -1),
])
def test_parse_option(answer, expected):
    assert parse_option(answer) == expected


def _planner_pick(monkeypatch, tmp_path, reply: str) -> str | None:
    monkeypatch.setattr(planner, "CELL", tmp_path)
    task = {"items": [{"id": "x", "image": lambda: Image.new("RGB", (8, 8)), "request": "find the dog"}],
            "options": {"specialist": ("a detector", "$0.001"), "vlm": ("a VLM", "$0.01"),
                        "vlm_think": ("a thinking VLM", "$0.05"), "split": ("detector then VLM", "$0.02")},
            "metric": "accuracy"}
    picks = planner.ask(StubVLM(lambda p: reply, key="stub"), task, "t", workers=1)
    return picks["x"]["choice"]


def test_planner_letter_only_answer(monkeypatch, tmp_path):
    assert _planner_pick(monkeypatch, tmp_path, "C") == "vlm_think"
    assert _planner_pick(monkeypatch, tmp_path / "2", " B\n") == "vlm"


def test_planner_verbose_answer_reads_stated_letter(monkeypatch, tmp_path):
    # Fixed bug: the first A-G character of the upper-cased answer was taken (the B of "BEST"); cached d3 4468_141.
    reply = "The best pipeline for this request is **A**. Here's why: ..."
    assert _planner_pick(monkeypatch, tmp_path, reply) == "specialist"
    stored = json.loads((tmp_path / "stub" / "t.jsonl").read_text())
    assert stored["raw"] == reply   # the full answer is stored


@pytest.mark.parametrize(("answer", "expected"), [
    ("C", "C"), ("(B)", "B"), ("B.", "B"), ("\\boxed{D}", "D"), ("The answer is B", "B"), ("**Answer: C**", "C"),
    ("A detector alone would miss it. I pick C.", "C"), ("Pipeline A is the cheapest.", "A"),
    ("Reasoning ...\n\nB", "B"),
    ("The user is asking for a specific object in the image: the dental chair.", None),   # no letter stated
    ("The image shows a four-engine jet airliner.", None),
])
def test_planner_parse_letter(answer, expected):
    assert planner.parse_letter(answer, "ABCD") == expected


def test_planner_unreliable_rows():
    assert not planner.unreliable({"raw": "B"}) and not planner.unreliable({"raw": " (C)\n"})
    assert planner.unreliable({"raw": "The user is asking for a dog"})
    assert not planner.unreliable({"id": "x", "error": "quota"})


# --- 4. grounding boxes -------------------------------------------------------------------------------------------

GEMINI = '```json\n[\n  {"box_2d": [100, 200, 300, 400], "label": "dog"},\n  {"box_2d": [500, 0, 1000, 250]}\n]\n```'


def test_parse_boxes_gemini_yxyx_to_pixels():
    assert d3_cell.parse_boxes(GEMINI, 2000, 1000) == [[400.0, 100.0, 800.0, 300.0], [0.0, 500.0, 500.0, 1000.0]]


def test_parse_boxes_qwen_xyxy_to_pixels():
    raw = '```json\n[\n\t{"bbox_2d": [0, 402, 517, 997], "label": "a bed"}\n]\n```'
    (box,) = d3_cell.parse_boxes(raw, 800, 600, "xyxy")
    assert box == pytest.approx([0.0, 241.2, 413.6, 598.2])


@pytest.mark.parametrize("raw", ["[]", "```json\n[]\n```", "I did not find any bounding box detections for a cat.",
                                 "I'm sorry, but I cannot fulfill that request.", ""])
def test_parse_boxes_empty_answers(raw):
    assert d3_cell.parse_boxes(raw, 100, 100) == []


def test_parse_boxes_drops_a_box_with_a_negative_coordinate():
    # Base-run behaviour (no cached base answer has a negative coordinate); the hand-off runs use boxes_clamped.
    assert d3_cell.parse_boxes('[{"box_2d": [-2, 10, 500, 600]}]', 1000, 1000) == []


def test_boxes_clamped_clamps_negative_and_large_coordinates():
    raw = '[{"box_2d": [-2, 10, 500, 600]}, {"box_2d": [990, 430, 1400, 500]}]'
    assert boxes_clamped(raw, 1000, 1000) == [[10.0, 0.0, 600.0, 500.0], [430.0, 990.0, 500.0, 1000.0]]
    assert boxes_clamped("I did not find any matching objects.", 100, 100) == []
    assert boxes_clamped(None, 100, 100) == []


def test_parse_box_single_box_orders_and_failures():
    assert parse_box('```json\n{"box_2d": [409, 450, 1000, 669]}\n```', 1000, 1000) == [450.0, 409.0, 669.0, 1000.0]
    assert parse_box('{"box_2d": [497, 467, 675, 1000]}', 1000, 1000, "xyxy") == [497.0, 467.0, 675.0, 1000.0]
    assert parse_box(GEMINI, 1000, 1000) == [200.0, 100.0, 400.0, 300.0]    # several boxes: the first is kept
    assert parse_box("There is no mirror in the image.", 100, 100) is None
    assert parse_box('```json\n{\n  "box_2d": [240, 572, 1000, 1000', 100, 100) is None   # cut at the token limit
    assert parse_box(None, 100, 100) is None


# --- 5. thinking traces in the box pipeline (scripts/d3_cell.py _vlm_answers) -------------------------------------

def _d3_boxes(monkeypatch, tmp_path, reply: str, output_tokens: int = 50, thinking: bool = False) -> list | None:
    monkeypatch.setattr(d3_cell, "CELL", tmp_path)
    monkeypatch.setattr(d3_cell, "load_vlm", lambda key: StubVLM(
        lambda p: reply if "box_2d" in p else "a dog", output_tokens=output_tokens,
        thinking=thinking and key == "stub"))
    tmp_path.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (1000, 500)).save(tmp_path / "img.jpg")
    args = SimpleNamespace(vlms=["stub"], text_vlm="stubtext", slow_vlms=[], slow_images=60, workers=1)
    d3_cell._vlm_answers(args, [{"qid": "q", "image": str(tmp_path / "img.jpg"), "text": "a dog", "calib": False}])
    return json.loads((tmp_path / "stub_boxes.jsonl").read_text())["boxes"]


def test_d3_box_answers_ignore_numbers_in_a_closed_think_trace(monkeypatch, tmp_path):
    reply = "<think>maybe [10, 10, 20, 20] or [0, 0, 5, 5]</think>\n\n```json\n[{\"bbox_2d\": [0, 0, 500, 1000]}]\n```"
    assert _d3_boxes(monkeypatch, tmp_path, reply) == [[0.0, 0.0, 1000.0, 250.0]]   # stub spec: Gemini yxyx order


def test_d3_box_answers_reject_an_unclosed_think_trace(monkeypatch, tmp_path):
    # Fixed bug: a Qwen3-VL thinking trace cut at the token cap has no </think>; its coordinates were parsed as boxes
    # (gme/qwen3vl_8b_thinking_boxes: 54 of 200 answers, d3: 6 of 98). Now an invalid answer that scores 0.
    reply = "Got it, let's find the dog. The dog might be at [100, 200, 300, 400], or maybe [0, 0, 50, 50]. Wait"
    assert _d3_boxes(monkeypatch, tmp_path, reply, output_tokens=2048, thinking=True) is None
    assert d3_cell.score(None, []) == 0.0 and d3_cell.score(None, [[0, 0, 1, 1]]) == 0.0
    assert d3_cell.score([], []) == 1.0   # a real "no box" answer still counts as a correct rejection
    closed = "Got it ... [1, 2, 3, 4]</think>\n\n[]"
    assert _d3_boxes(monkeypatch, tmp_path / "2", closed, output_tokens=2048, thinking=True) == []


def test_pope_cell_unclosed_think_trace_is_invalid(monkeypatch, tmp_path):
    monkeypatch.setattr(pope_cell, "CELL", tmp_path)
    monkeypatch.setattr(pope_cell, "load_vlm", lambda key: StubVLM(lambda p: "Got it, yes there might be a dog",
                                                                   thinking=True))
    pope_cell.vlm_answers("stub", [{"question_id": 0, "image": Image.new("RGB", (8, 8)), "question": "Dog?"}], 1)
    assert json.loads((tmp_path / "stub.jsonl").read_text())["pred"] == -1
