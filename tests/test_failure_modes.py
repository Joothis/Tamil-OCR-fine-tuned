from tamil_ocr.eval.failure_modes import class_hits, detect, latin_share, longest_repeat_span

REF = "தமிழ்நாடு அரசு பள்ளிக் கல்வித் துறை அறிவிப்பு"


def test_clean_output_is_ok():
    r = detect(REF, REF)
    assert r.primary == "ok"
    assert not (r.empty or r.loop or r.translation or r.hallucination)


def test_empty():
    assert detect(REF, "").primary == "empty"
    assert detect("", "").primary == "ok"


def test_loop_detected():
    hyp = REF + " " + "அறிவிப்பு " * 8
    assert detect(REF, hyp).primary == "loop"


def test_dotted_leader_in_reference_is_not_a_loop():
    ref = "பெயர் ........................ முகவரி"
    assert detect(ref, ref).primary == "ok"


def test_translation_detected():
    hyp = "Tamil Nadu Government School Education Department Notice"
    assert detect(REF, hyp).primary == "translation"


def test_wrong_script_detected():
    # real base-model output for "ஸ்ரீ லட்சுமி ஹோட்டல், கும்பகோணம்" (blurred)
    r = detect("ஸ்ரீ லட்சுமி ஹோட்டல், கும்பகோணம்", "ఏనీ లేదుమీ ఖేరాట్ల, గుమ్మకొణాన్ని")
    assert r.primary == "wrong_script"
    assert detect(REF, "அcidนา在内").wrong_script


def test_mixed_script_reference_is_not_translation():
    ref = "Aadhaar எண் 1234 5678 9012 மற்றும் PAN card"
    assert detect(ref, ref).primary == "ok"


def test_hallucination_detected():
    hyp = REF + " மேலும் விவரங்களுக்கு இணையதளத்தைப் பார்வையிடவும் நன்றி வணக்கம்"
    r = detect(REF, hyp)
    assert r.primary == "hallucination"


def test_helpers():
    assert latin_share("abc") == 1.0
    assert latin_share("அஆ") == 0.0
    assert longest_repeat_span(list("xyxyxy")) == 6
    assert longest_repeat_span(list("xyz")) == 0


def test_class_hits():
    ref = "ஜனவரி ௧௨ ஸ்ரீ லட்சுமி க்ஷேத்திரம்"
    hits = class_hits(ref, ref)
    assert hits["grantha"][0] == hits["grantha"][1] > 0
    assert hits["tamil_numeral"] == (2, 2)
    assert hits["sri"] == (1, 1)
    assert hits["ksha"] == (1, 1)
    # model drops Grantha ஜ -> ச and Tamil numerals -> ASCII
    bad = class_hits(ref, "சனவரி 12 ஸ்ரீ லட்சுமி க்ஷேத்திரம்")
    assert bad["tamil_numeral"] == (0, 2)
    assert bad["grantha"][0] == bad["grantha"][1] - 1
