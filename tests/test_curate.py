from lifecycle.curate import Decontaminator, NearDedup, curate, quality_reasons

GOOD = ("The history of the printing press is a story of how ideas spread across Europe. " * 3
        + "It changed how people learned, argued and worked, and it is still studied in schools today. " * 3)


def test_quality_rules():
    assert quality_reasons(GOOD) == []
    assert "length" in quality_reasons("too short")
    assert "no_stop_words" in quality_reasons(" ".join(["printing press europe ideas"] * 20))
    spam = "\n".join(["Buy now cheap watches today"] * 20) + "\n" + GOOD
    assert "repeated_lines" in quality_reasons(spam)


def test_near_dedup_catches_small_edits():
    nd = NearDedup(0.8)
    assert not nd.is_duplicate(GOOD)
    assert nd.is_duplicate(GOOD.replace("Europe", "the continent", 1))
    assert not nd.is_duplicate("A completely different text about volcanoes and how magma rises to the surface. " * 6)


def test_decontamination_and_funnel():
    test_q = "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May."
    leaked = GOOD + " " + test_q
    dc = Decontaminator([test_q])
    assert dc.contaminated(leaked) and not dc.contaminated(GOOD)
    docs = [GOOD, GOOD, GOOD.upper(), "short", leaked]
    kept, funnel, rejected = curate(docs, [test_q])
    steps = {s["step"]: s["docs"] for s in funnel.steps}
    assert steps["raw"] == 5 and steps["quality filters"] == 4 and steps["exact dedup"] == 2
    assert steps["decontamination (13-gram)"] <= steps["near dedup (MinHash)"]
    assert rejected["length"] == 1 and kept == [GOOD]
