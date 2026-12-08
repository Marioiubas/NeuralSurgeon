"""Model import (T1) and dataset versioning (T4). No network: models are built locally."""

from __future__ import annotations

import json

import pytest
import torch

import neuralsurgeon as ns
from neuralsurgeon.tune import DatasetChangedError, Registry


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURALSURGEON_HOME", str(tmp_path / "home"))


ROWS = [
    {"prompt": "reset my password", "completion": "Go to Settings > Security.", "label": 1},
    {"prompt": "cancel order 42", "completion": "Done, order 42 is cancelled.", "label": 0},
    {"prompt": "where is my parcel", "completion": "It ships tomorrow.", "label": 2},
]


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


# ---------------------------------------------------------------- datasets


def test_same_content_same_id_across_sources(tmp_path):
    a = ns.tune.dataset(_jsonl(tmp_path / "a.jsonl", ROWS))
    b = ns.tune.dataset(_jsonl(tmp_path / "b.jsonl", ROWS))
    (tmp_path / "c.json").write_text(json.dumps(ROWS), encoding="utf-8")
    c = ns.tune.dataset(tmp_path / "c.json")
    d = ns.tune.dataset(list(ROWS))
    assert a.id == b.id == c.id == d.id
    assert a.id.startswith("ds_") and len(a.id) == 19
    assert a.rows == 3
    assert a.schema == {"completion": ["str"], "label": ["int"], "prompt": ["str"]}
    assert a.preview[0]["prompt"] == "reset my password"


def test_any_change_gives_new_id(tmp_path):
    base = ns.tune.dataset(list(ROWS)).id
    edited = [dict(r) for r in ROWS]
    edited[1]["completion"] += "!"
    assert ns.tune.dataset(edited).id != base
    assert ns.tune.dataset(ROWS[:2]).id != base
    assert ns.tune.dataset(ROWS[::-1]).id != base
    assert ns.tune.dataset([*ROWS, ROWS[0]]).id != base
    # key order inside a row does not matter
    assert ns.tune.dataset([dict(reversed(list(r.items()))) for r in ROWS]).id == base


def test_csv_values_are_strings(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("prompt,label\nhi,1\nbye,0\n", encoding="utf-8")
    v = ns.tune.dataset(p)
    assert v.format == "csv" and v.rows == 2 and v.schema == {"label": ["str"], "prompt": ["str"]}
    assert v.id != ns.tune.dataset([{"prompt": "hi", "label": 1}, {"prompt": "bye", "label": 0}]).id
    t = tmp_path / "d.tsv"
    t.write_text("prompt\tlabel\nhi\t1\nbye\t0\n", encoding="utf-8")
    assert ns.tune.dataset(t).id == v.id


def test_numpy_and_tensor_values_are_versioned():
    np = pytest.importorskip("numpy")
    a = ns.tune.dataset([{"x": np.array([1, 2]), "y": np.int64(3), "z": torch.tensor(1.5)}])
    b = ns.tune.dataset([{"x": [1, 2], "y": 3, "z": 1.5}])
    assert a.id == b.id


def test_registry_records_and_reloads(tmp_path):
    v = ns.tune.dataset(_jsonl(tmp_path / "a.jsonl", ROWS))
    reg = Registry()
    assert reg.root == tmp_path / "home"
    rec = reg.get("datasets", v.id)
    assert rec["content_hash"] == v.content_hash and rec["kind"] == "dataset"
    again = ns.tune.dataset(_jsonl(tmp_path / "b.jsonl", ROWS))
    assert again.created_at == v.created_at  # first record wins
    assert [r["id"] for r in reg.list("datasets")] == [v.id]
    loaded = ns.tune.load_dataset_version(v.id)
    assert loaded.rows == 3 and loaded.source == v.source
    assert list(loaded.iter_rows()) == ROWS
    with pytest.raises(KeyError):
        ns.tune.load_dataset_version("ds_0000000000000000")


def test_no_register(tmp_path):
    v = ns.tune.dataset(list(ROWS), register=False)
    assert Registry().get("datasets", v.id) is None


def test_changed_file_is_detected(tmp_path):
    p = _jsonl(tmp_path / "a.jsonl", ROWS)
    v = ns.tune.dataset(p)
    assert v.verify()
    _jsonl(p, ROWS[:2])
    assert not v.verify()
    with pytest.raises(DatasetChangedError):
        list(v.iter_rows())
    assert len(list(v.iter_rows(verify=False))) == 2
    p.unlink()
    assert not v.verify()


def test_bad_inputs(tmp_path):
    with pytest.raises(FileNotFoundError):
        ns.tune.dataset(tmp_path / "missing.jsonl")
    with pytest.raises(ValueError, match="empty"):
        ns.tune.dataset([])
    with pytest.raises(TypeError, match="must be a dict"):
        ns.tune.dataset([{"a": 1}, "oops"])
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"a": 1}\n{oops\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad.jsonl:2"):
        ns.tune.dataset(bad)
    (tmp_path / "x.parquet").write_bytes(b"")
    with pytest.raises(ValueError, match="unsupported"):
        ns.tune.dataset(tmp_path / "x.parquet")
    with pytest.raises(ValueError, match="unknown record kind"):
        Registry().get("adapters", "x")
    with pytest.raises(ValueError, match="invalid record id"):
        Registry().get("datasets", "../etc")


def test_file_hash_cache(tmp_path):
    reg = Registry()
    p = tmp_path / "w.bin"
    p.write_bytes(b"a" * 10)
    h1 = reg.file_hash(p)
    assert reg.file_hash(p) == h1
    p.write_bytes(b"b" * 11)
    assert reg.file_hash(p) != h1
    cache = json.loads((reg.root / "cache" / "filehash.json").read_text())
    assert len(cache) == 1  # the stale entry was dropped


# ---------------------------------------------------------------- base models


def _tiny_model(path, seed=0, n_embd=16, n_layer=1, n_head=2):
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    vocab = {w: i for i, w in enumerate(["<unk>", "<eos>"] + [f"w{i}" for i in range(30)])}
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", eos_token="<eos>")
    torch.manual_seed(seed)
    cfg = transformers.GPT2Config(
        vocab_size=len(vocab),
        n_positions=32,
        n_embd=n_embd,
        n_layer=n_layer,
        n_head=n_head,
        eos_token_id=1,
        bos_token_id=1,
    )
    transformers.GPT2LMHeadModel(cfg).save_pretrained(path)
    tok.save_pretrained(path)
    return path


def test_load_local_base(tmp_path):
    path = _tiny_model(tmp_path / "m")
    b = ns.tune.load_base(path)
    assert b.id.startswith("bm_") and b.info.origin == "local" and b.info.pinned
    assert b.info.architecture == "GPT2LMHeadModel" and b.info.model_type == "gpt2"
    assert b.info.n_params == sum(p.numel() for p in b.model.parameters())
    assert b.info.pad_token_added and b.tokenizer.pad_token == "<eos>"
    assert b.model.config.pad_token_id == 1
    enc = b.tokenizer(["w1 w2", "w3"], return_tensors="pt", padding=True)
    assert b.model(**enc).logits.shape[:2] == enc["input_ids"].shape
    assert Registry().get("bases", b.id)["content_hash"] == b.info.content_hash

    # dtype and task do not change identity; the weights do
    b16 = ns.tune.load_base(path, dtype="bf16", register=False)
    assert b16.id == b.id and b16.info.dtype == "bfloat16"
    cls = ns.tune.load_base(path, task="seq-cls", num_labels=3, register=False)
    assert cls.id == b.id and cls.info.architecture == "GPT2ForSequenceClassification"
    assert cls.model.config.num_labels == 3
    (path / "README.md").write_text("notes", encoding="utf-8")
    assert ns.tune.load_base(path, register=False).id == b.id
    other = _tiny_model(tmp_path / "m2", seed=1)
    assert ns.tune.load_base(other, register=False).id != b.id


def test_tokenizer_hash_tracks_vocab(tmp_path):
    b = ns.tune.load_base(_tiny_model(tmp_path / "m"), register=False)
    h = ns.tune.tokenizer_hash(b.tokenizer)
    assert h == b.info.tokenizer_hash
    b.tokenizer.add_tokens(["brandnew"])
    assert ns.tune.tokenizer_hash(b.tokenizer) != h
    v = ns.tune.dataset(list(ROWS), tokenizer=b.tokenizer)
    assert v.tokenizer_hash == ns.tune.tokenizer_hash(b.tokenizer)
    assert v.id == ns.tune.dataset(list(ROWS)).id


def test_load_base_errors(tmp_path):
    pytest.importorskip("transformers")
    with pytest.raises(FileNotFoundError):
        ns.tune.load_base(tmp_path / "nope")
    with pytest.raises(ValueError, match="unknown task"):
        ns.tune.load_base(_tiny_model(tmp_path / "m"), task="vision")
    with pytest.raises(ValueError, match="unknown dtype"):
        ns.tune.load_base(tmp_path / "m", dtype="float7")


def test_cli_tune(tmp_path, capsys):
    from neuralsurgeon.cli import main

    p = _jsonl(tmp_path / "a.jsonl", ROWS)
    assert main(["tune", "dataset", str(p), "--json"]) == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec["rows"] == 3
    assert main(["tune", "dataset", str(p)]) == 0
    assert rec["id"] in capsys.readouterr().out
    assert main(["tune", "list", "datasets"]) == 0
    assert rec["id"] in capsys.readouterr().out
    assert main(["tune", "base", str(_tiny_model(tmp_path / "m"))]) == 0
    out = capsys.readouterr().out
    assert "bm_" in out and "GPT2LMHeadModel" in out
    assert main(["tune", "list", "bases", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 1
