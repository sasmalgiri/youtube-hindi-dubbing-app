"""Hosted 'a voice per speaker': same price, distinct Sarvam voices per speaker,
one-voice fallback, and the option is refused while switched off."""
import types

import cloud_stack
from billing import catalog


def _pipe(genders, speech, voice_map=True):
    from pipeline import Pipeline
    p = Pipeline.__new__(Pipeline)
    p._speaker_genders = genders
    p._speaker_speech_sec = speech
    p._voice_map = {s: "x" for s in genders} if voice_map else None
    p._hosted_cast = None
    return p


def test_same_price_as_one_voice():
    assert catalog.billable_seconds(3600, "multi_speaker", "standard") == \
        catalog.billable_seconds(3600, "dialogue", "standard")


def test_each_speaker_gets_own_voice_of_its_gender():
    p = _pipe({"A": "male", "B": "female", "C": "male", "D": "female"},
              {"A": 50, "B": 40, "C": 30, "D": 5})
    v = {s: p._hosted_sarvam_speaker({"speaker_id": s}) for s in "ABCD"}
    assert v["A"] == cloud_stack.sarvam_speaker()          # main speaker keeps the signed-off voice
    assert v["A"] in cloud_stack.SARVAM_POOL["male"] and v["C"] in cloud_stack.SARVAM_POOL["male"]
    assert v["B"] in cloud_stack.SARVAM_POOL["female"] and v["D"] in cloud_stack.SARVAM_POOL["female"]
    assert len(set(v.values())) == 4
    # stable: asking again gives the same voice
    assert p._hosted_sarvam_speaker({"speaker_id": "C"}) == v["C"]


def test_one_voice_without_speakers():
    p = _pipe({}, {}, voice_map=False)
    assert p._hosted_sarvam_speaker({"speaker_id": "SPEAKER_00"}) == cloud_stack.sarvam_speaker()
    p = _pipe({"A": "male"}, {"A": 1})
    assert p._hosted_sarvam_speaker({}) == cloud_stack.sarvam_speaker()


def test_funded_request_carries_choice(monkeypatch):
    import app
    one = app._funded_request("x.mp4", "hi", 0, True)
    many = app._funded_request("x.mp4", "hi", 0, True, multi_speaker=True)
    assert one.multi_speaker is False and many.multi_speaker is True
    assert many.cloud_only is True and many.visual_transforms is False


def test_same_person_split_is_merged_but_different_people_kept():
    from pipeline import Pipeline
    p = Pipeline.__new__(Pipeline)
    ranges = {"A": [(0, 10)], "B": [(10, 14)], "C": [(14, 20)]}
    genders = {"A": "male", "B": "male", "C": "male"}
    speech = {"A": 10.0, "B": 4.0, "C": 6.0}
    embs = {"A": [1.0, 0.0, 0.0], "B": [0.8, 0.6, 0.0], "C": [0.0, 0.0, 1.0]}   # A~B 0.2, A~C 1.0
    assert p._merge_same_person(ranges, genders, speech, embs) == 1
    assert set(ranges) == {"A", "C"} and speech["A"] == 14.0 and ranges["A"] == [(0, 10), (10, 14)]


def test_different_genders_never_merged():
    from pipeline import Pipeline
    p = Pipeline.__new__(Pipeline)
    ranges = {"A": [(0, 5)], "B": [(5, 9)]}
    assert p._merge_same_person(ranges, {"A": "male", "B": "female"}, {"A": 5, "B": 4},
                                {"A": [1.0, 0.0], "B": [1.0, 0.0]}) == 0
