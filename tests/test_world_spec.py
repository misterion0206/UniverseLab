"""M1a: a v1 grid must be reconstructible without any observation settings."""
import csv
from hashlib import sha256
import json

import numpy as np
import pytest

from lab import engine
from lab.verify import REFERENCE


# Keep collection and the legacy controls runnable before the new API exists.
def expand(rule, seed, *, engine_version="1"):
    from lab.world_spec import WorldSpec

    return WorldSpec.from_legacy(rule, seed, engine_version=engine_version)


def decode(payload):
    from lab.world_spec import WorldSpec

    return WorldSpec.from_bytes(payload)


@pytest.fixture
def document():
    """Independent wire example derived from the frozen pilot, not the serializer."""
    pilot = json.loads(REFERENCE.with_name("pilot-v1.json").read_text(encoding="utf-8"))
    law = pilot["world"].copy()
    rule_key = law.pop("rule_column")
    seed_key = law.pop("seed_column")
    with REFERENCE.open(newline="", encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    return {
        "schema": 1,
        "engine": pilot["engine"],
        "family_version": 1,
        **law,
        "rule": row[rule_key],
        "seed": int(row[seed_key]),
        "step_ticks": 1,
        "encoding": "row-major-uint8",
    }


def test_pilot_example_is_a_valid_legacy_control(document):
    """Check our example and its step numbering independently of the new reader."""
    legacy = engine.World(document["rule"], document["seed"])
    assert legacy == engine.World("B3/S23", 1)
    with REFERENCE.open(newline="", encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    frames = list(engine.replay(legacy, end=64))
    assert len(frames) == 65
    assert list(frames[0].shape) == document["shape_yx"]
    assert str(frames[0].dtype) == document["dtype"]
    assert sha256(frames[-1].tobytes()).hexdigest() == row["sha256_t64"]


def test_expansion_is_read_only_and_resolves_original_world(document):
    spec = expand(document["rule"], document["seed"])
    expected = engine.World("B3/S23", 1)
    assert spec.to_world() == expected
    with pytest.raises(AttributeError):
        spec.seed = 2
    assert spec.to_world() == expected


@pytest.mark.parametrize("seed", [0, -1, 2**32, True, 1.0, "1"])
def test_invalid_legacy_seed(seed):
    with pytest.raises(ValueError):
        expand("B3/S23", seed)


@pytest.mark.parametrize("rule", ["B0/S", "B33/S2", "B8/S21", engine.VOLUME, engine.FIELD, engine.GRAPH])
def test_only_canonical_v1_grid_rules_can_expand(rule):
    with pytest.raises(ValueError):
        expand(rule, 1)


def test_unknown_legacy_engine_is_not_silently_upgraded():
    with pytest.raises(ValueError, match="(?i)engine"):
        expand("B3/S23", 1, engine_version="999")


def test_frozen_document_and_reordered_json_have_one_identity(document):
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
    reordered = dict(reversed(list(document.items())))
    reordered["initialization"] = dict(reversed(list(document["initialization"].items())))
    incoming = json.dumps(reordered, indent=2).encode("utf-8")
    assert incoming != canonical
    spec = expand(document["rule"], document["seed"])
    assert spec.to_bytes() == canonical
    assert spec.world_id
    for payload in (incoming, canonical):
        restored = decode(payload)
        assert restored.to_bytes() == canonical
        assert restored.world_id == spec.world_id
        assert restored.to_world() == engine.World(document["rule"], document["seed"])


@pytest.mark.parametrize(("field", "value"), [
    ("engine", "999"), ("schema", 999), ("family_version", 999),
])
def test_unknown_serialized_versions_are_explicit(document, field, value):
    document[field] = value
    with pytest.raises(ValueError, match=f"(?i){field}"):
        decode(json.dumps(document).encode("utf-8"))


@pytest.mark.parametrize(("field", "value"), [
    ("boundary", "fixed"), ("shape_yx", [128, 72]), ("step_ticks", 2),
    ("seed", True), ("seed", 2**32), ("rule", "B0/S"), ("extra_force", 1),
])
def test_reader_cannot_ignore_incompatible_physics(document, field, value):
    document[field] = value
    with pytest.raises(ValueError):
        decode(json.dumps(document).encode("utf-8"))


def test_reader_rejects_missing_physical_field(document):
    del document["boundary"]
    with pytest.raises(ValueError):
        decode(json.dumps(document).encode("utf-8"))


@pytest.mark.parametrize("field", ["generator", "on_if_below", "shift_order", "order"])
def test_reader_rejects_incomplete_initialization(document, field):
    del document["initialization"][field]
    with pytest.raises(ValueError):
        decode(json.dumps(document).encode("utf-8"))


def test_reader_cannot_ignore_changed_initialization(document):
    document["initialization"]["on_if_below"] += 1
    with pytest.raises(ValueError):
        decode(json.dumps(document).encode("utf-8"))


def test_changing_rule_or_seed_changes_identity():
    ids = {expand(rule, seed).world_id for rule, seed in [
        ("B3/S23", 1), ("B36/S23", 1), ("B3/S23", 2),
    ]}
    assert len(ids) == 3


@pytest.mark.parametrize(("rule", "seed"), [
    ("B3/S23", 1), ("B258/S01234567", 33), ("B/S", 2**32 - 1),
])
def test_round_trip_preserves_identity_and_every_shared_step(rule, seed):
    # B/S is legal in the v1 reader even though the search excludes empty B.
    original = engine.World(rule, seed)
    spec = expand(rule, seed)
    saved = spec.to_bytes()
    identity = spec.world_id
    baseline = list(engine.replay(original, end=65))
    assert len(baseline) == 66
    for end in (0, 31, 32, 33, 65):
        restored = decode(saved)
        assert restored.to_world() == original
        frames = list(engine.replay(restored.to_world(), end=end))
        assert len(frames) == end + 1
        for tick, (got, expected) in enumerate(zip(frames, baseline[:end+1], strict=True)):
            np.testing.assert_array_equal(got, expected, strict=True, err_msg=f"step {tick}")
        assert restored.to_bytes() == saved
        assert restored.world_id == identity


def test_spec_exposes_every_physical_field_from_the_pilot(document):
    from dataclasses import asdict

    spec = expand(document["rule"], document["seed"])
    document["shape_yx"] = tuple(document["shape_yx"])
    init = document["initialization"]
    init["shift_order"] = tuple(init["shift_order"])
    assert asdict(spec) == document


def test_spec_nested_values_are_immutable():
    spec = expand("B/S", 2**32 - 1)
    with pytest.raises(AttributeError):
        spec.initialization.on_if_below = 1
    with pytest.raises(TypeError):
        spec.initialization.shift_order[0] = "left 12"
    with pytest.raises(TypeError):
        spec.shape_yx[0] = 1
    assert spec.to_world() == engine.World("B/S", 2**32 - 1)


@pytest.mark.parametrize("rule", [None, 3, ["B3/S23"]])
def test_spec_rejects_non_text_rules(rule):
    with pytest.raises(ValueError, match="rule"):
        expand(rule, 1)


@pytest.mark.parametrize(("name", "value"), [("VERSION", "2"), ("H", 73), ("W", 129)])
def test_spec_refuses_incompatible_runtime(monkeypatch, name, value):
    spec = expand("B3/S23", 1)
    monkeypatch.setattr(engine, name, value)
    assert spec.engine == "1"
    assert spec.shape_yx == (72, 128)
    with pytest.raises(ValueError, match="engine"):
        spec.to_world()


def test_v1_world_id_matches_frozen_pilot_example(document):
    # Independent of WorldSpec.to_bytes() and Python's process-local hash().
    expected = "fe1d7edfac355eb39e6932067ff9ed2f5ad957bec1b78993a5af620bcd931c9b"
    spec = decode(json.dumps(document, indent=4).encode("utf-8"))
    assert spec.world_id == expected == sha256(spec.to_bytes()).hexdigest()


@pytest.mark.parametrize(("key", "value"), [
    ("schema", True), ("family_version", 1.0), ("shape_yx", [72.0, 128]),
    ("step_ticks", True), ("seed", 1.0), ("engine", 1),
])
def test_reader_distinguishes_json_types(document, key, value):
    document[key] = value
    with pytest.raises(ValueError):
        decode(json.dumps(document).encode("utf-8"))


@pytest.mark.parametrize("key", ["rule", "seed", "engine", "schema", "family_version"])
def test_reader_never_fills_in_missing_identity_fields(document, key):
    del document[key]
    with pytest.raises(ValueError, match=key):
        decode(json.dumps(document).encode("utf-8"))


@pytest.mark.parametrize("key", ["last_step", "sample_interval", "playback_speed"])
def test_observation_settings_do_not_belong_in_world_bytes(document, key):
    document[key] = 256
    with pytest.raises(ValueError, match=key):
        decode(json.dumps(document).encode("utf-8"))


def test_reader_rejects_unknown_nested_fields(document):
    document["initialization"]["offset"] = 1
    with pytest.raises(ValueError, match="offset"):
        decode(json.dumps(document).encode("utf-8"))


@pytest.mark.parametrize("key", ["seed", "generator"])
def test_reader_rejects_duplicate_keys_at_any_depth(document, key):
    # A last-key-wins parser would silently accept the original document.
    name = json.dumps(key) + ":"
    payload = json.dumps(document).replace(name, name + "null," + name, 1)
    with pytest.raises(ValueError, match=key):
        decode(payload.encode("utf-8"))


@pytest.mark.parametrize("payload", [b"[]", b"null", b"{", b"\xff"])
def test_reader_rejects_non_documents(payload):
    with pytest.raises(ValueError):
        decode(payload)


def test_reader_requires_utf8_even_when_json_can_detect_other_encodings(document):
    with pytest.raises(ValueError):
        decode(json.dumps(document).encode("utf-16"))
