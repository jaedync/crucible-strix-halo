"""Plan wide, package B1: three more numbers on the crucible_turn line (logging only, no engine command changes).

- max_tokens: the request's max_tokens (the slot need of a turn is prompt plus max_tokens; tools/wide/slot_need.py).
- sampled: 1 when the request temperature is above 0, else 0 (the share of sampled turns; plan B4 step c).
- draft_lookup_rounds: the rounds whose drafts were lookup copies of the history (the engine's done event has it with
  --draft-stats); the copy share of the decoder rounds (plan R.1).
"""
import json
from unittest import mock

from server import metrics
from server.tests.test_backend_paths import collect, request, start_backend  # noqa: F401 (fixture)


def turn_lines(lines):
    return [json.loads(line.split(" ", 1)[1]) for line in lines if line.startswith("crucible_turn ")]


def done_event(lookup=None, **extra):
    event = dict(spec_steps=10, draft_proposed=30, draft_accepted=20, draft_pos_proposed=[10, 8, 6, 4, 2, 0, 0],
                 draft_pos_tested=[10, 8, 6, 4, 2, 0, 0], draft_pos_accepted=[8, 6, 4, 2, 0, 0, 0],
                 draft_len_hist=[0, 0, 2, 2, 2, 2, 2, 0], draft_passes=10, draft_ms=5.0, **extra)
    if lookup is not None:
        event["draft_lookup_rounds"] = lookup
    return event


def test_a_served_turn_names_its_max_tokens_and_whether_it_samples(start_backend):
    backend = start_backend(True, streams=2, env={"FAKE_SLOT_CONTEXTS": "128,128"})
    lines = []
    with mock.patch.object(metrics, "emit", lines.append):
        collect(backend.submit([1, 2, 3], request(9, spec=7)))
        collect(backend.submit([4, 5, 6], request(7, spec=7, temperature=0.6, seed=3)))
    greedy, sampled = turn_lines(lines)
    assert (greedy["max_tokens"], greedy["sampled"]) == (9, 0)
    assert (sampled["max_tokens"], sampled["sampled"]) == (7, 1)


def test_load_fields_take_the_first_job_and_leave_out_a_bad_value():
    first, cont = metrics.new_turn(1), metrics.new_turn(2)
    first.update(max_tokens=512, sampled=1)
    cont.update(max_tokens=99, sampled=0)
    fields = metrics.load_fields((first, cont))
    assert (fields["max_tokens"], fields["sampled"]) == (512, 1)
    for bad in (dict(max_tokens=True, sampled=2), dict(max_tokens=-1, sampled="yes"), dict(max_tokens=1.5, sampled=None)):
        turn = metrics.new_turn(3)
        turn.update(bad)
        fields = metrics.load_fields((turn,))
        assert "max_tokens" not in fields and "sampled" not in fields
    assert not {"max_tokens", "sampled"} & set(metrics.load_fields((metrics.new_turn(4),)))


def test_lookup_rounds_pass_through_when_every_job_reports_them():
    got = metrics.draft_fields((dict(spec_rounds=10), done_event(3)))
    assert got["draft_lookup_rounds"] == 3
    got = metrics.draft_fields((dict(spec_rounds=10), done_event(3)), (dict(spec_rounds=10), done_event(4)))
    assert got["draft_lookup_rounds"] == 7


def test_lookup_rounds_are_left_out_when_one_job_lacks_them_or_is_bad():
    for second in (done_event(), done_event(-1), done_event(True), done_event(2.5)):
        got = metrics.draft_fields((dict(spec_rounds=10), done_event(3)), (dict(spec_rounds=10), second))
        assert "draft_lookup_rounds" not in got
        assert got["draft_pos_proposed"] == [20, 16, 12, 8, 4, 0, 0]   # the other counters stay


def test_the_turn_line_carries_the_three_numbers():
    turn = metrics.new_turn(5)
    turn.update(max_tokens=384, sampled=0, t_first_token=1.0, t_done=2.0)
    event = dict(done_event(2), prompt_tokens=100, completion_tokens=50, finish_reason="length")
    line = metrics.turn_line(metrics.finalize(turn, event), event, metrics.draft_fields((turn, event)),
                             metrics.load_fields((turn,)))
    fields = json.loads(line.split(" ", 1)[1])
    assert (fields["max_tokens"], fields["sampled"], fields["draft_lookup_rounds"]) == (384, 0, 2)


# Plan wide C: the run histogram of full-accept rounds (9 bins, runs of 1 to 9 or more rounds) and the lookup rounds by
# draft position (7 bins). Fixed sizes; summed only when every job reports a well-formed list.
WIDE_LISTS = dict(draft_run_hist=[3, 2, 1, 0, 0, 0, 0, 0, 1], draft_lookup_pos_proposed=[4, 4, 3, 2, 1, 0, 0],
                  draft_lookup_pos_accepted=[4, 3, 2, 1, 0, 0, 0])


def test_run_and_lookup_lists_sum_over_the_jobs():
    got = metrics.draft_fields((dict(spec_rounds=10), done_event(3, **WIDE_LISTS)),
                               (dict(spec_rounds=10), done_event(4, **WIDE_LISTS)))
    assert got["draft_run_hist"] == [6, 4, 2, 0, 0, 0, 0, 0, 2]
    assert got["draft_lookup_pos_proposed"] == [8, 8, 6, 4, 2, 0, 0]
    assert got["draft_lookup_pos_accepted"] == [8, 6, 4, 2, 0, 0, 0]


def test_a_run_or_lookup_list_is_left_out_alone_when_one_job_lacks_it_or_is_bad():
    for name, bad in (("draft_run_hist", [1] * 8), ("draft_run_hist", None), ("draft_lookup_pos_proposed", [1, -1, 0, 0, 0, 0, 0]),
                      ("draft_lookup_pos_accepted", [True] * 7)):
        second = dict(WIDE_LISTS)
        if bad is None: del second[name]
        else: second[name] = bad
        got = metrics.draft_fields((dict(spec_rounds=10), done_event(3, **WIDE_LISTS)),
                                   (dict(spec_rounds=10), done_event(4, **second)))
        assert name not in got, name
        assert set(WIDE_LISTS) - {name} <= set(got), name
        assert got["draft_lookup_rounds"] == 7


def test_the_turn_line_carries_the_run_and_lookup_lists():
    turn = metrics.new_turn(6)
    turn.update(t_first_token=1.0, t_done=2.0)
    event = dict(done_event(2, **WIDE_LISTS), prompt_tokens=100, completion_tokens=50, finish_reason="length")
    line = metrics.turn_line(metrics.finalize(turn, event), event, metrics.draft_fields((turn, event)),
                             metrics.load_fields((turn,)))
    fields = json.loads(line.split(" ", 1)[1])
    assert {name: fields[name] for name in WIDE_LISTS} == WIDE_LISTS


# copy-e E1: copy runs of the lookup rounds by length in tokens (6 bins: 1-8, 9-16, 17-24, 25-31, 32-63, 64+), the count
# and the tokens of each bin. Summed only when every job reports a well-formed list, like the lists above.
COPY_LISTS = dict(draft_copy_run_hist=[2, 1, 0, 0, 1, 0], draft_copy_run_tokens=[9, 12, 0, 0, 40, 0])


def test_copy_run_lists_sum_over_the_jobs_and_reach_the_turn_line():
    got = metrics.draft_fields((dict(spec_rounds=10), done_event(3, **COPY_LISTS)),
                               (dict(spec_rounds=10), done_event(4, **COPY_LISTS)))
    assert got["draft_copy_run_hist"] == [4, 2, 0, 0, 2, 0]
    assert got["draft_copy_run_tokens"] == [18, 24, 0, 0, 80, 0]
    turn = metrics.new_turn(7)
    turn.update(t_first_token=1.0, t_done=2.0)
    event = dict(done_event(2, **COPY_LISTS), prompt_tokens=100, completion_tokens=50, finish_reason="length")
    line = metrics.turn_line(metrics.finalize(turn, event), event, metrics.draft_fields((turn, event)),
                             metrics.load_fields((turn,)))
    fields = json.loads(line.split(" ", 1)[1])
    assert {name: fields[name] for name in COPY_LISTS} == COPY_LISTS


def test_a_copy_run_list_of_the_wrong_size_is_left_out():
    second = dict(COPY_LISTS, draft_copy_run_tokens=[1] * 9)
    got = metrics.draft_fields((dict(spec_rounds=10), done_event(3, **COPY_LISTS)),
                               (dict(spec_rounds=10), done_event(4, **second)))
    assert "draft_copy_run_tokens" not in got and got["draft_copy_run_hist"] == [4, 2, 0, 0, 2, 0]
