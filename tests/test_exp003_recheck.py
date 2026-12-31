from reference.exp003_recheck import load, recheck


def test_public_table_rebuilds_from_the_panel():
    pairs, rows = load()
    # One rule that changed with density, one seed. All 768 worlds run from the command line.
    pair = next(p for p in pairs if p["rule"] == "B34578/S0578")
    assert recheck([pair], rows) == ([], dict(low=1, base=0, high=0))
    key = (pair["pair"], "low")
    for column in ("stream_sha256", "first_repeat", "period", "initial_on", "final_on"):
        value = rows[key][column]
        changed = str(int(value) + 1) if value.isdigit() else value[::-1]
        altered = rows | {key: rows[key] | {column: changed}}
        assert recheck([pair], altered)[0] == [f"{pair['pair']}-low"]
