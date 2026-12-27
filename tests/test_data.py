import json
from dataclasses import replace

import pytest
import torch

from titantrain.config import Config, DataConfig, ModelConfig, ParallelConfig, TrainConfig
from titantrain.data.corpus import documents, instructions, pack, texts, tokenize_file
from titantrain.data.identity import input_identity
from titantrain.data.loader import BatchSource, BinaryDataset, read_examples, sample_order
from titantrain.data.tokenizer import BytePair, load_tokenizer
from titantrain.parallel.comm import Group
from titantrain.parallel.topology import Mesh
from titantrain.trainer import Trainer


def test_byte_pairs(tmp_path):
    corpus = ["a pair of pairs", "spaces  are preserved", "विश्व 🌨"] * 3
    tok = BytePair.train(corpus, 300)
    assert tok.vocab_size > 258
    assert tok.merges == BytePair.train(reversed(corpus), 300).merges
    path = tmp_path / "tokenizer.json"
    tok.save(path)
    restored = load_tokenizer("bpe:" + str(path))
    for text in [*corpus, "\nunknown १२", ""]:
        assert restored.decode(tok.encode(text)) == text
    with pytest.raises(ValueError):
        BytePair([(1, 1000)])


def test_data_identity(tmp_path):
    source = tmp_path / "data"
    source.mkdir()
    first = source / "first.txt"
    first.write_bytes(b"a" * 200000)
    (source / "ignore.tmp").write_bytes(b"ignored")
    tok = tmp_path / "vocab.json"
    BytePair().save(tok)
    cfg = DataConfig(path=str(source), tokenizer="bpe:" + str(tok))
    sampled = input_identity(cfg)
    full = input_identity(replace(cfg, fingerprint="full"))
    assert sampled["train"]["files"] == 1
    first.write_bytes(b"a" * 100000 + b"b" + b"a" * 99999)
    assert input_identity(cfg) == sampled
    assert input_identity(replace(cfg, fingerprint="full")) != full
    BytePair([(3, 4)]).save(tok)
    assert input_identity(cfg)["tokenizer"] != sampled["tokenizer"]
    assert input_identity(DataConfig(path="hf:wikitext@locked:train"))["train"]["kind"] == "hub"
    with pytest.raises(ValueError):
        DataConfig(fingerprint="typo")


def test_hub_revision_forwarded(monkeypatch):
    import sys
    from types import SimpleNamespace

    calls = []

    def load(repo, subset, **kwargs):
        calls.append((repo, subset, kwargs))
        return [{"text": "example"}]

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load))
    assert list(texts("hf:wikitext@locked:validation")) == ["example"]
    assert calls[0][2] == {"revision": "locked", "streaming": True, "split": "validation"}
    with pytest.raises(ValueError):
        list(texts("hf:missing"))


def test_text_validation_and_mmap(tmp_path):
    src = tmp_path / "input.jsonl"
    src.write_text('{"text":"hello"}\n{"text":"hé"}\n{"text":"he\\u0301"}\n', encoding="utf-8")
    corpus = list(texts(str(src), deduplicate=True))
    assert corpus == ["hello", "hé"]
    tok = BytePair()
    path = tmp_path / "dataset.bin"
    total = tokenize_file(corpus, tok, path)
    dataset = BinaryDataset(str(path), 3, 0, 258)
    examples = list(pack(documents(corpus, tok), 3, 0))
    assert sum(int((y != -100).sum()) for _, y in examples) == total - 1
    assert len(dataset) == len(examples)
    for a, b in zip(examples, dataset, strict=True):
        torch.testing.assert_close(a, b)
    with pytest.raises(ValueError):
        BinaryDataset(str(path), 4, 0, 20)[0]
    src.write_text('{"wrong":0}', encoding="utf-8")
    with pytest.raises(ValueError):
        list(texts(str(src)))


def test_supervision_mask(tmp_path):
    tok = BytePair()
    path = tmp_path / "qa.json"
    path.write_text(json.dumps([{"prompt": "question", "response": "answer"}]))
    x, y = next(instructions(str(path), tok, 16, 0))
    assert y[:7].eq(-100).all() and y[-2:].eq(-100).all()
    assert y[7:14].tolist() == [*tok.encode("answer"), tok.eos_id]
    assert x[7].item() == tok.encode("n")[0]


@pytest.mark.parametrize("size", [1, 11, 64, 97])
@pytest.mark.parametrize("dp", [1, 2, 5])
def test_nonduplicating_permutation(size, dp):
    pos = 0
    visited = []
    while pos < size:
        local = [sample_order(size, pos, 7, dp, d, 17, True) for d in range(dp)]
        assert len({len(a) for a, _ in local}) == 1
        visited.extend(i for ids, _ in local for i in ids if i != -1)
        pos += local[0][1]
    assert sorted(visited) == list(range(size))
    assert sample_order(size, 0, 6, dp, 0, 17, True) == sample_order(size, 0, 6, dp, 0, 17, True)


@pytest.mark.parametrize(("stream", "workers"), [(True, 0), (False, 0), (False, 1)])
def test_resume_data(tmp_path, stream, workers):
    path = tmp_path / "text.txt"
    path.write_text("one\ntwo\nthree\nfour\nfive\n", encoding="utf-8")
    cfg = Config(
        model=replace(ModelConfig(), context=4),
        train=TrainConfig(micro_batch=2, accumulation=2),
        data=DataConfig(path=str(path), shuffle=not stream, workers=workers, streaming=stream),
    )
    loader = BatchSource(cfg, Mesh())
    for _ in range(3):
        loader.next()
    cursor = loader.cursor
    targets = [loader.next(), loader.next()]
    del loader
    restored = BatchSource(cfg, Mesh(), cursor)
    for expected in targets:
        actual = restored.next()
        assert expected.ids == actual.ids and expected.consumed == actual.consumed
        torch.testing.assert_close(expected.microbatches, actual.microbatches)


@pytest.mark.parametrize("rows", [1, 5, 6])
def test_validation_pass_and_uneven_streaming_ranks(tmp_path, rows):
    path = tmp_path / "split.txt"
    # The byte tokenizer appends one EOS. Exactly 'rows' next-token sequences.
    path.write_text("x" * (rows * 4))
    indexed = Config(
        model=ModelConfig(258, 4, 8, 1, 2, 1, 16),
        data=DataConfig(path=str(path), validation=str(path), shuffle=False),
        parallel=ParallelConfig(dp=4),
        train=TrainConfig(micro_batch=1, global_batch=3, eval_batches=10),
    )
    stream = replace(indexed, data=replace(indexed.data, streaming=True))
    visited = []
    for rank in range(4):
        mesh = Mesh(indexed.parallel, dp=Group(tuple(range(4)), rank))
        first = BatchSource(indexed, mesh, validation=True)
        second = BatchSource(stream, mesh, validation=True)
        while first.cursor < rows:
            a, b = first.next(), second.next()
            assert (a.ids, a.consumed) == (b.ids, b.consumed)
            torch.testing.assert_close(a.microbatches, b.microbatches)
            visited.extend(i for i in b.ids if i >= 0)
        assert first.cursor == second.cursor == rows
        for source in (first, second):
            with pytest.raises(StopIteration):
                source.next()
    assert sorted(visited) == list(range(rows))
    single = replace(stream, parallel=ParallelConfig())
    trainer = Trainer(single, Mesh())
    try:
        streamed = BatchSource(single, Mesh(), validation=True)
        actual = trainer.evaluate(streamed)
        expected = trainer.evaluate(
            BatchSource(replace(single, data=indexed.data), Mesh(), validation=True)
        )
        assert actual == expected and streamed.cursor == rows
    finally:
        trainer.close()
    with pytest.raises(ValueError, match="cursor"):
        BatchSource(single, Mesh(), cursor=-1)


def test_arrow_parquet(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    table = pa.table({"text": ["first", "second"]})
    parquet = tmp_path / "file.parquet"
    pq.write_table(table, parquet)
    arrow = tmp_path / "data.arrow"
    with pa.ipc.new_file(str(arrow), table.schema) as writer:
        writer.write_table(table)
    assert list(texts(str(parquet))) == list(texts(str(arrow))) == ["first", "second"]
    assert len(list(read_examples(Config(), str(arrow)))) == 1


def test_tokenizers_adapter(tmp_path):
    hf = pytest.importorskip("tokenizers")
    t = hf.Tokenizer(hf.models.WordLevel({"</s>": 0, "ok": 1}, unk_token="</s>"))
    path = tmp_path / "tokenizer.json"
    t.save(str(path))
    tok = load_tokenizer(f"hf:{path}")
    assert tok.vocab_size == 2 and tok.eos_id == 0
    assert tok.decode(tok.encode("ok")) == "ok"


def test_sentencepiece_adapter(tmp_path):
    sp = pytest.importorskip("sentencepiece")
    source = tmp_path / "sample.txt"
    source.write_text("a small training document\n" * 25, encoding="utf-8")
    prefix = str(tmp_path / "pieces")
    sp.SentencePieceTrainer.train(
        input=str(source), model_prefix=prefix, vocab_size=24, hard_vocab_limit=False, minloglevel=2
    )
    tok = load_tokenizer(f"sp:{prefix}.model")
    assert tok.eos_id >= 0 and tok.decode(tok.encode("a small document")) == "a small document"
