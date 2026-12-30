from lifecycle.tokenizer import compression, roundtrip_ok, train_bpe

CORPUS = ["The printing press changed how ideas spread across Europe. " * 5,
          "Volcanoes form where magma rises through the crust; eruptions shape islands. " * 5,
          "Students learn fractions, ratios and percentages before algebra. " * 5] * 20


def test_bpe_trains_roundtrips_and_compresses_better_than_bytes():
    tok = train_bpe(CORPUS, vocab_size=500, min_frequency=1)
    held = ["Ideas spread across Europe after the printing press.", "Magma rises; eruptions shape islands. Ünïcödé ✓"]
    assert roundtrip_ok(tok, held)  # byte-level: any text, including unseen characters, decodes exactly
    c = compression(lambda t: tok.encode(t).ids, held)
    assert c["bytes_per_token"] > 2.0  # better than 1 byte per token
