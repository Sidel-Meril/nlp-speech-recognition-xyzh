"""Demo coverage: contracts, n-best lists, KenLM scoring, and train/eval."""

from __future__ import annotations

import importlib
import json
import runpy
from pathlib import Path

import joblib
import pandas as pd
import pandera.pandas as pa
import pytest
from pandera.io.pandas_io import from_yaml

from speech_recognition_model.config import (
    DATA_CONTRACT_PATH,
    MAX_TOKENS,
    MIN_TOKENS,
    MODELING_COLUMNS,
    project_root,
)
from speech_recognition_model.metrics import error_type, score_model
from speech_recognition_model.model import KenLMModel
from speech_recognition_model.plots import PLOT_NAMES
from speech_recognition_model.transformations import prepare_raw, transform_text, validate
from speech_recognition_model.utils import (
    load_ua_asr_hypotheses,
    read_jsonl_table,
    write_jsonl_table,
)

ROOT = Path(__file__).resolve().parents[1]
AGGREGATED = {
    "accuracy",
    "roc_auc",
    "candidate_logprob",
    "candidate_perplexity",
    "accuracy_by_ngram",
    "perplexity_by_ngram",
    "error_counts",
    "n_samples",
    "runtime_seconds",
    "runtime_ms_per_sample",
    "memory_peak_mb",
    "memory_rss_mb",
    "memory_scoring_mb",
    "gpu_memory_mb",
}
_STAGES: dict[str, dict] = {}
_DOMAINS = ("court", "fiction", "news", "social", "wikipedia")
_SENTENCES = {
    "court": "суд ухвалив рішення у цій справі",
    "fiction": "герой вийшов з дому рано вранці",
    "news": "сьогодні у києві повідомляють про подію",
    "social": "добрий день як у вас справи",
    "wikipedia": "київ є столицею україни з давніх часів",
}


def _stage(filename: str) -> dict:
    loaded = _STAGES.get(filename)
    if loaded is None:
        loaded = runpy.run_path(str(ROOT / "src" / "speech_recognition_model" / filename))
        _STAGES[filename] = loaded
    return loaded


def _raw() -> pd.DataFrame:
    rows = []
    line_id = 1
    for domain in _DOMAINS:
        for copy in range(8):
            text = _SENTENCES[domain]
            if copy % 2:
                text = f"{text} сьогодні"
            if domain == "news" and copy == 0:
                text = "Київ, 12 людей!"
            rows.append({"line_id": line_id, "text": text, "domain": domain})
            line_id += 1
    return pd.DataFrame(rows)


def test_features_match_contract(tmp_path: Path):
    raw_path = tmp_path / "raw.jsonl"
    data_path = tmp_path / "sentences.jsonl"
    preprocessor_path = tmp_path / "speech_preprocessor.joblib"
    write_jsonl_table(_raw(), raw_path)
    frame = _stage("02_engineer.py")["run"](raw_path, data_path, preprocessor_path)
    assert preprocessor_path.is_file()
    assert list(frame.columns) == MODELING_COLUMNS
    assert list(read_jsonl_table(data_path).columns) == MODELING_COLUMNS
    news = frame.loc[frame["reference"].str.startswith("київ дванадцять")]
    assert news.iloc[0]["reference"] == "київ дванадцять людей"
    assert int(news.iloc[0]["token_count"]) == 3
    row = frame.iloc[0]
    assert row[f"candidate_{int(row['gold_slot'])}"] == row["reference"]
    assert len({row[f"candidate_{index}"] for index in range(5)}) == 5


def test_prepare_raw_strips_and_keeps_text_case():
    raw = _raw()
    punct = raw.index[raw["text"].str.startswith("Київ")][0]
    raw.loc[punct, ["text", "domain"]] = ["  Київ, 12 людей! ", " News"]
    cleaned = prepare_raw(raw)
    assert list(cleaned.columns) == ["line_id", "text", "domain"]
    assert cleaned.loc[punct, "domain"] == "news"
    assert cleaned.loc[punct, "text"] == "Київ, 12 людей!"


def _sentences(**overrides: list) -> pd.DataFrame:
    columns = {
        "sentence_id": [1],
        "text": ["київ стоїть давно"],
        "domain": ["news"],
    }
    return pd.DataFrame({**columns, **overrides})


def test_data_contract_drops_invalid_sentences():
    texts = [
        "київ стоїть давно",
        "київ",
        "",
        " ".join(["слово"] * 60),
        " ".join(["слово"] * 61),
        None,
        "київ стоїть давно",
        "київ стоїть давно",
    ]
    frame = pd.DataFrame(
        {
            "sentence_id": range(1, len(texts) + 1),
            "text": texts,
            "domain": ["news"] * 6 + ["blog", "news"],
        }
    )
    kept = validate(frame)
    assert kept["sentence_id"].tolist() == [1, 4, 8]
    assert list(kept.columns) == ["sentence_id", "text", "domain"]
    assert validate(frame.iloc[:0]).empty
    contract = from_yaml(DATA_CONTRACT_PATH.read_text(encoding="utf-8"))
    assert contract.validate(frame, lazy=True)["sentence_id"].tolist() == [1, 4, 8]
    assert (MIN_TOKENS, MAX_TOKENS) == (2, 60)


def test_data_contract_rejects_missing_and_extra_columns():
    with pytest.raises(pa.errors.SchemaErrors, match="domain"):
        from_yaml(DATA_CONTRACT_PATH.read_text(encoding="utf-8")).validate(
            _sentences().drop(columns="domain"), lazy=True
        )
    with pytest.raises(pa.errors.SchemaErrors, match="extra"):
        from_yaml(DATA_CONTRACT_PATH.read_text(encoding="utf-8")).validate(
            _sentences(extra=["x"]), lazy=True
        )


def test_transform_text_and_pipeline(tmp_path: Path):
    build_pipeline = _stage("02_engineer.py")["build_pipeline"]
    assert transform_text("Київ, 12 людей!") == "київ дванадцять людей"
    assert transform_text("а") is None
    raw = _raw()
    pipeline = build_pipeline()
    kept = pipeline.fit_transform(raw)
    assert not kept.empty
    assert list(kept.columns) == MODELING_COLUMNS
    assert kept["reference"].str.fullmatch(r"[a-zа-яіїєґ' -]+").all()
    assert (kept["reference"].str.split().str.len() >= 2).all()
    preprocessor_path = tmp_path / "speech_preprocessor.joblib"
    joblib.dump(pipeline, preprocessor_path)
    cold = joblib.load(preprocessor_path)
    assert list(cold.named_steps) == [
        "prepare",
        "clean_text",
        "unicode",
        "punctuation",
        "segment",
        "abbreviations",
        "numbers",
        "tokenize",
        "lowercase",
        "data_contract",
        "plain_text",
        "features",
    ]
    pd.testing.assert_frame_equal(cold.transform(raw), kept)
    assert build_pipeline().named_steps.keys() == cold.named_steps.keys()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("сайт https://reyestr. court. gov. ua/Review/94999578 сьогодні", "сайт сьогодні"),
        ("канал t.me/kanal та bit.ly/3cuDhGi тут", "канал та тут"),
        ("пишіть nataluga@ukr.net або @kanal сьогодні", "пишіть або сьогодні"),
        ("дзвоніть 8-050-684-21-76 або (066) 218-88-13 Тарасу", "дзвоніть або тарасу"),
        ("дзвоніть0501234567 або моб+38(067)123-45-67 зранку", "дзвоніть або моб зранку"),
        (
            "договір SAMDNWFD0070089716800 укладено",
            "договір samdnwfd нуль нуль сім нуль нуль вісім дев'ять сім один шість вісім нуль "
            "нуль укладено",
        ),
        ("довідка №902-Г видана", "довідка номер дев'ятсот два г видана"),
        ("Ernst&Young; оцінила акції &amp; облігації", "ernst young оцінила акції облігації"),
        ("інфор­мація про​ект", "інформація проект"),
        ("нариси\x94 культури <...> далі", "нариси культури далі"),
    ],
)
def test_clean_handles_contacts_links_and_markup(raw: str, expected: str):
    assert transform_text(raw) == expected


def test_normalization_steps_split_and_clean():
    build_pipeline = _stage("02_engineer.py")["build_pipeline"]
    assert transform_text("<b>Мо\u0301ва</b> —  «ЖИВА» https://x.ua") == "мова жива"
    assert transform_text("кафе \uff11\uff12 ’п’ять’ …") == "кафе дванадцять п'ять"
    assert transform_text("12 345") == "дванадцять триста сорок п'ять"
    assert transform_text("Родрігешем п ' ятирічний контракт") == "родрігешем п'ятирічний контракт"
    assert transform_text("м. Київ,сьогодні 12,5 р.") == "місто київ сьогодні дванадцять п'ять р"
    raw = pd.DataFrame(
        {
            "line_id": [1, 2],
            "text": [
                "Перше речення тут. Друге речення?! Ок",
                "м. Київ стоїть давно. Вул. Шевченка тиха",
            ],
            "domain": ["news", "news"],
        }
    )
    kept = build_pipeline().fit_transform(raw)
    assert kept["reference"].tolist() == [
        "перше речення тут",
        "друге речення",
        "місто київ стоїть давно",
        "вулиця шевченка тиха",
    ]
    assert kept["sentence_id"].tolist() == [1, 2, 4, 5]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("рік 2025 почався", "рік дві тисячі двадцять п'ять почався"),
        ("агент 007 тут", "агент нуль нуль сім тут"),
        ("купили 100 книг", "купили сто книг"),
        ("рахунок 0 балів", "рахунок нуль балів"),
        ("код " + "9" * 34 + " тут", "код " + " ".join(["дев'ять"] * 34) + " тут"),
    ],
)
def test_numbers_become_ukrainian_words(raw: str, expected: str):
    assert transform_text(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Говорить по-європейськи вільно", "говорить по-європейськи вільно"),
        ("будь-який вихід з-під контролю", "будь-який вихід з-під контролю"),
        ("Вайлдер — Ортіс: відео", "вайлдер ортіс відео"),
        ("слово - слово -кінець- тут", "слово слово кінець тут"),
        ("довідка №902-Г видана", "довідка номер дев'ятсот два г видана"),
    ],
)
def test_hyphen_kept_only_inside_words(raw: str, expected: str):
    assert transform_text(raw) == expected

def test_segmentation_keeps_and_expands_abbreviations():
    build_pipeline = _stage("02_engineer.py")["build_pipeline"]
    raw = pd.DataFrame(
        {
            "line_id": [1, 2],
            "text": [
                "Читав автореф. Петренка вчора. Друге речення тут",
                "Зібрали 5 млн. грн. на ремонт. Третє речення тут",
            ],
            "domain": ["news", "news"],
        }
    )
    kept = build_pipeline().fit_transform(raw)
    assert kept["reference"].tolist() == [
        "читав автореферат петренка вчора",
        "друге речення тут",
        "зібрали п'ять мільйон гривня на ремонт",
        "третє речення тут",
    ]
    assert transform_text("Журнали і т. д., зросло на 5%") == (
        "журнали і так далі зросло на п'ять відсоток"
    )
    # Initials and abbreviations with several meanings stay as written.
    assert transform_text("В. Петренко, проф., ст. 5") == "в петренко проф ст п'ять"


def _write_ua_asr_jsonl(path: Path) -> None:
    rows = [
        {
            "utt_id": "ua_title_0000",
            "reference": "сьогодні гарна погода у місті",
            "hypotheses": [
                "сьогодні гарна погода у місті",
                "сьогодні гарна погода в місті",
                "сьогодні гарна погода у мисті",
                "сьогодні гарна погода у місці",
                "сьогодні гарна погода",
                "сьогодні гарна погода у місті сьогодні",
                "сьогодні гарна погода у місці місті",
                "сьогодні гарна подгода у місті",
            ],
        },
        {
            "utt_id": "ua_title_0001",
            "reference": "київ є столицею україни",
            "hypotheses": [
                "київ є столицею україни",
                "київ є столицею україна",
                "київ є столиця україни",
                "київ є столицею украіни",
                "київ столицею україни",
                "київ є столицею україни київ",
                "київ є столицею",
                "київ є столициу україни",
            ],
        },
    ]
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_train_eval_roundtrip(tmp_path: Path):
    raw_path = tmp_path / "raw.jsonl"
    data_path = tmp_path / "sentences.jsonl"
    metadata_path = tmp_path / "corpus_metadata.json"
    model_path = tmp_path / "speech_kenlm.joblib"
    preprocessor_path = tmp_path / "speech_preprocessor.joblib"
    card_path = tmp_path / "training_card.json"
    test_metrics_path = tmp_path / "evaluation_test.json"
    val_path = tmp_path / "ua_asr_hypotheses.jsonl"
    write_jsonl_table(_raw(), raw_path)
    _write_ua_asr_jsonl(val_path)
    metadata_path.write_text(
        json.dumps(
            {
                "corpus": "UberText 2.0",
                "page": "https://lang.org.ua/en/ubertext/",
                "citation": "Chaplynskyi, 2023, Introducing UberText 2.0, UNLP",
                "layer": "sentenced text_only filter_rus_gcld+short",
                "published_sentences": 156_053_481,
                "published_tokens": 2_489_454_148,
                "published_sentenced_file_mb": {
                    "court": 300,
                    "fiction": 398,
                    "news": 3400,
                    "social": 87,
                    "wikipedia": 803,
                },
                "files": {},
                "fraction": 0.001,
                "sample_target_by_domain": {"court": 8, "news": 8},
                "scan_factor": 30,
            }
        ),
        encoding="utf-8",
    )
    _stage("02_engineer.py")["run"](raw_path, data_path, preprocessor_path)
    _stage("04_train.py")["run"](
        data_path,
        model_path,
        card_path=card_path,
        corpus_metadata_path=metadata_path,
        preprocessor_path=preprocessor_path,
        corpus_fraction=0.25,
    )
    plots_dir = tmp_path / "plots"
    _stage("05_eval.py")["run"](
        val_path,
        model_path,
        test_metrics_path,
        errors_test_path=tmp_path / "typical_errors_test.json",
        samples_test_path=tmp_path / "samples_test.jsonl",
        plots_dir=plots_dir,
        size_points=[{"ngram": 3, "n_sentences": 10, "accuracy": 0.5}],
    )
    assert sorted(path.name for path in plots_dir.iterdir()) == sorted(
        f"{name}_test.png" for name in PLOT_NAMES
    )
    for image in plots_dir.iterdir():
        assert image.read_bytes().startswith(b"\x89PNG")
    samples = [
        json.loads(line)
        for line in (tmp_path / "samples_test.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(samples) == 2
    for sample in samples:
        assert sample["correct"] == (sample["reference"] == sample["selected"])
        assert sample["correct_by_ngram"]["2"] == sample["correct"]
        assert sample["correct_by_ngram"]["3"] is None
        assert len(sample["perplexity_rejected"]) == 7
    card = json.loads(card_path.read_text(encoding="utf-8"))
    assert card["corpus"] == "UberText 2.0"
    assert card["downloaded_sentences"] == 16
    assert card["downloaded_by_domain"] == {"court": 8, "news": 8}
    assert card["published_tokens"] > card["tokens_after_preprocess"]
    assert card["dataset_features"] == {"min_tokens": 2, "max_tokens": 60}
    assert card["train_params"] == {
        "ngram": 2,
        "corpus_fraction": 0.25,
    }
    assert card["trainer"] == "kenlm"
    assert card["eval"] == {"n_candidates": 5}
    assert "kenlm" in card
    assert card["n_sentences"] > 0
    assert card["n_tokens"] > 0
    assert card["n_train"] > 0
    train_metrics = card["metrics"]["train"]
    assert set(train_metrics) == AGGREGATED
    assert 0.0 <= train_metrics["accuracy"] <= 1.0
    assert train_metrics["roc_auc"] is None or 0.0 <= train_metrics["roc_auc"] <= 1.0
    assert train_metrics["candidate_perplexity"] > 0
    assert train_metrics["candidate_logprob"] < 0
    assert train_metrics["accuracy_by_ngram"]["2"] == train_metrics["accuracy"]
    assert train_metrics["accuracy_by_ngram"]["3"] is None
    assert set(train_metrics["perplexity_by_ngram"]) == {"1", "2", "3"}
    assert isinstance(train_metrics["error_counts"], dict)
    assert train_metrics["runtime_seconds"] > 0
    assert train_metrics["runtime_ms_per_sample"] > 0
    assert train_metrics["memory_peak_mb"] is None or train_metrics["memory_peak_mb"] > 0
    assert train_metrics["memory_rss_mb"] is None or train_metrics["memory_rss_mb"] > 0
    assert train_metrics["memory_scoring_mb"] is None or train_metrics["memory_scoring_mb"] >= 0
    assert train_metrics["gpu_memory_mb"] is None
    assert "accuracy" not in card
    assert len(card["typical_errors@5"]["train"]) <= 5
    for item in card["typical_errors@5"]["train"]:
        assert item["reference"] != item["selected"]
    assert "experiments" not in card
    assert "orders" not in card
    assert "fractions" not in card
    assert "preprocessing" not in card
    model_bundle = joblib.load(model_path)
    assert "preprocessor" in model_bundle
    assert hasattr(model_bundle["preprocessor"], "transform")
    assert len(model_bundle["experiments"]) == 1
    assert model_bundle["n_train"] > 0
    metrics = json.loads(test_metrics_path.read_text(encoding="utf-8"))
    assert metrics["n_train"] > 0
    assert metrics["n_test"] > 0
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["roc_auc"] is None or 0.0 <= metrics["roc_auc"] <= 1.0
    assert set(metrics) == AGGREGATED | {"n_train", "n_test", "typical_errors@5"}
    errors = json.loads((tmp_path / "typical_errors_test.json").read_text(encoding="utf-8"))
    assert metrics["typical_errors@5"] == {"test": errors["errors"][:5]}
    for item in errors["errors"]:
        assert set(item) == {
            "sentence_id",
            "domain",
            "reference",
            "selected",
            "error_type",
            "perplexity_reference",
            "perplexity_selected",
        }
        assert item["reference"] != item["selected"]


def test_perplexity_formula_and_selection():
    class _Fixed:
        def score(self, sent: str, bos: bool = True, eos: bool = True) -> float:
            del bos, eos
            return {"а": -0.8, "<unk>": -1.3}[sent]

    model = KenLMModel(_Fixed())
    logp = model.logprob("а")
    assert logp == pytest.approx(-0.8)
    assert model.perplexity("а") == pytest.approx(10 ** (-logp / 1))
    choice, scores = model.select_best(["а", "<unk>"])
    assert choice == 0
    assert scores[0] < scores[1]


def test_truncated_order_matches_full_model_and_unigram(tmp_path: Path):
    sentences = [["сьогодні", "гарна", "погода", "у", "києві"] for _ in range(20)]
    sentences += [["у", "києві", "сьогодні", "дощ"] for _ in range(10)]
    trigram = KenLMModel.train(sentences, 3)
    trigram.save(tmp_path / "o3.klm")
    unigram = KenLMModel.train(sentences, 1)
    unigram.save(tmp_path / "o1.arpa")
    sent = "сьогодні гарна погода у києві"
    assert trigram.order == 3
    assert trigram.logprob(sent, 3) == pytest.approx(trigram.logprob(sent), abs=1e-4)
    # Order 1 ignores word order, the way a unigram model does.
    shuffled = "києві у погода гарна сьогодні"
    assert trigram.logprob(sent, 1) == pytest.approx(trigram.logprob(shuffled, 1), abs=1e-4)
    assert trigram.logprob(sent, 2) != pytest.approx(trigram.logprob(shuffled, 2), abs=1e-4)
    with pytest.raises(ValueError, match="order"):
        trigram.logprob(sent, 4)
    assert unigram.order == 1
    assert unigram.logprob(sent, 1) == pytest.approx(unigram.logprob(shuffled))


def test_trained_model_prefers_a_seen_sentence(tmp_path: Path):
    sentences = [["сьогодні", "гарна", "погода"] for _ in range(20)]
    path = tmp_path / "seen.klm"
    model = KenLMModel.train(sentences, 2)
    model.save(path)
    assert KenLMModel.trainer == "kenlm"
    assert path.is_file()
    reference = "сьогодні гарна погода"
    substituted = "сьогодні <unk> погода"
    assert model.perplexity(reference) < model.perplexity(substituted)
    assert error_type(reference, "сьогодні погода") == "deletion"
    assert error_type(reference, substituted) == "substitution"


def test_unigram_model_saves_as_arpa_and_reloads(tmp_path: Path):
    sentences = [["сьогодні", "гарна", "погода"] for _ in range(20)]
    path = tmp_path / f"seen{KenLMModel.suffix(1)}"
    model = KenLMModel.train(sentences, 1)
    model.save(path)
    assert path.suffix == ".arpa"
    joblib.dump(model, tmp_path / "bundle.joblib")
    cold = joblib.load(tmp_path / "bundle.joblib")
    reference = "сьогодні гарна погода"
    assert cold.score(reference) == pytest.approx(model.score(reference))
    assert cold.perplexity(reference) < cold.perplexity("сьогодні <unk> погода")
    # A unigram ignores order, unlike the bigram.
    assert cold.score("погода гарна сьогодні") == pytest.approx(cold.score(reference))


def test_tune_writes_a_folder_per_trial(tmp_path: Path):
    raw_path = tmp_path / "raw.jsonl"
    data_path = tmp_path / "sentences.jsonl"
    metadata_path = tmp_path / "corpus_metadata.json"
    preprocessor_path = tmp_path / "speech_preprocessor.joblib"
    test_path = tmp_path / "ua_asr_hypotheses.jsonl"
    test_table_path = tmp_path / "ua_asr_test.jsonl"
    experiments = tmp_path / "experiments"
    write_jsonl_table(_raw(), raw_path)
    _write_ua_asr_jsonl(test_path)
    metadata_path.write_text(json.dumps({"corpus": "UberText 2.0"}), encoding="utf-8")
    _stage("02_engineer.py")["run"](
        raw_path,
        data_path,
        preprocessor_path,
        test_path=test_path,
        test_out_path=test_table_path,
    )
    test_table = read_jsonl_table(test_table_path)
    assert len(test_table) == len(load_ua_asr_hypotheses(test_path))
    payload = _stage("03_tune.py")["run"](
        data_path,
        tmp_path / "best_params.json",
        test_table_path=test_table_path,
        storage_path=tmp_path / "tune.db",
        experiments_dir=experiments,
        history_path=tmp_path / "optimization_history.html",
        importances_path=tmp_path / "param_importances.html",
        parallel_path=tmp_path / "parallel_coordinate.html",
        slice_path=tmp_path / "parameter_slice.html",
        ngrams=(1, 2),
        sizes=(10, 20),
    )
    assert payload["n_trials"] == 4
    assert payload["n_test"] == len(test_table)
    assert {(item["ngram"], item["n_sentences_requested"]) for item in payload["trials"]} == {
        (1, 10),
        (1, 20),
        (2, 10),
        (2, 20),
    }
    assert payload["params"]["ngram"] in (1, 2)
    assert (tmp_path / "best_params.json").is_file()
    assert (tmp_path / "optimization_history.html").is_file()
    folders = sorted(path.name for path in experiments.iterdir())
    assert len(folders) == 4
    for folder in folders:
        trial_dir = experiments / folder
        for name in PLOT_NAMES:
            image = trial_dir / "plots" / f"{name}_test.png"
            assert image.read_bytes().startswith(b"\x89PNG")
        assert (trial_dir / "samples_test.jsonl").is_file()
        assert not (trial_dir / "training_card.json").exists()
        card = json.loads((trial_dir / "trial_card.json").read_text(encoding="utf-8"))
        assert card["tuning"]["experiment"] == folder
        assert f"_o{card['train_params']['ngram']}_" in folder
        assert set(card["metrics"]) == {"test"}
        assert set(card["metrics"]["test"]) == AGGREGATED
        assert card["train_params"]["n_sentences"] == card["tuning"]["n_sentences_requested"]
        metrics = json.loads((trial_dir / "evaluation_test.json").read_text(encoding="utf-8"))
        assert metrics["accuracy"] == card["metrics"]["test"]["accuracy"]
        errors = json.loads((trial_dir / "typical_errors_test.json").read_text(encoding="utf-8"))
        assert card["typical_errors@5"]["test"] == errors["errors"][:5]
        assert metrics["typical_errors@5"] == card["typical_errors@5"]
    assert not (tmp_path / "models").exists()

    model_path = tmp_path / "speech_kenlm.joblib"
    kenlm_dir = tmp_path / "kenlm"
    _stage("04_train.py")["run"](
        data_path,
        model_path,
        card_path=tmp_path / "training_card.json",
        corpus_metadata_path=metadata_path,
        preprocessor_path=preprocessor_path,
        params_path=tmp_path / "best_params.json",
        kenlm_dir=kenlm_dir,
    )
    best = payload["params"]
    chosen = joblib.load(model_path)["chosen"]
    assert chosen["order"] == best["ngram"]
    card = json.loads((tmp_path / "training_card.json").read_text(encoding="utf-8"))
    assert card["train_params"]["ngram"] == best["ngram"]
    assert abs(card["n_sentences"] - best["n_sentences"]) <= len(_DOMAINS)
    assert [path.suffix for path in kenlm_dir.iterdir()] == [KenLMModel.suffix(best["ngram"])]


def test_get_data_fraction_is_stratified_by_domain(tmp_path: Path, monkeypatch):
    stage = importlib.import_module("speech_recognition_model.01_get_data")
    requested: dict[str, int] = {}

    def fake_iter_domain(domain: str, cap: int, *, seed: int):
        requested[domain] = cap
        return (f"{domain} речення номер {index}" for index in range(cap))

    monkeypatch.setattr(stage, "iter_domain", fake_iter_domain)
    out = tmp_path / "raw.jsonl"
    metadata_path = tmp_path / "corpus_metadata.json"
    total = stage.load_data(out, metadata_path, fraction=0.0001)
    expected = {domain: round(0.0001 * n) for domain, n in stage.ESTIMATED_SENTENCES.items()}
    assert requested == expected
    raw = read_jsonl_table(out)
    assert total == len(raw) == sum(expected.values())
    assert raw["domain"].value_counts().to_dict() == expected
    assert raw["line_id"].tolist() == list(range(1, total + 1))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["fraction"] == 0.0001
    assert metadata["sample_target_by_domain"] == expected
    assert metadata["estimated_sentences_by_domain"] == stage.ESTIMATED_SENTENCES
    assert sum(stage.PUBLISHED_TOKENS.values()) == 3_274_175_948
    assert abs(sum(stage.ESTIMATED_SENTENCES.values()) - stage.PUBLISHED_SENTENCES) <= 2
    for bad in (0, -0.1, 1.5):
        with pytest.raises(ValueError, match="fraction"):
            stage.load_data(out, metadata_path, fraction=bad)


def test_trained_bundle_scores_raw_ukrainian_rows(tmp_path: Path):
    raw_path = tmp_path / "raw.jsonl"
    data_path = tmp_path / "sentences.jsonl"
    metadata_path = tmp_path / "corpus_metadata.json"
    preprocessor_path = tmp_path / "speech_preprocessor.joblib"
    model_path = tmp_path / "speech_kenlm.joblib"
    write_jsonl_table(_raw(), raw_path)
    metadata_path.write_text(json.dumps({"corpus": "UberText 2.0"}), encoding="utf-8")
    _stage("02_engineer.py")["run"](raw_path, data_path, preprocessor_path)
    _stage("04_train.py")["run"](
        data_path,
        model_path,
        card_path=tmp_path / "training_card.json",
        corpus_metadata_path=metadata_path,
        preprocessor_path=preprocessor_path,
        ngram=2,
        corpus_fraction=1.0,
    )
    bundle = joblib.load(model_path)
    fresh = pd.DataFrame(
        {
            "line_id": [1, 2],
            "text": [
                "Сьогодні у Києві повідомляють про подію. Суд ухвалив рішення у цій справі.",
                "Герой вийшов з дому рано вранці!",
            ],
            "domain": ["news", "fiction"],
        }
    )
    table = bundle["preprocessor"].transform(fresh)
    assert list(table.columns) == MODELING_COLUMNS
    assert table["reference"].tolist() == [
        "сьогодні у києві повідомляють про подію",
        "суд ухвалив рішення у цій справі",
        "герой вийшов з дому рано вранці",
    ]
    scored = score_model(bundle["model"], table)
    assert scored["metrics"]["n_samples"] == len(table) == len(scored["samples"])


def test_no_database_and_local_dvc():
    loader = (ROOT / "src" / "speech_recognition_model" / "01_get_data.py").read_text(
        encoding="utf-8"
    )
    remote = (ROOT / ".dvc" / "config").read_text(encoding="utf-8")
    assert "lang.org.ua" in loader
    assert "psycopg" not in loader
    assert "sqlite3" not in loader
    assert "s3://" not in remote
    assert "demo" in remote


def test_package_files_resolve_beside_the_module():
    import speech_recognition_model

    package = Path(speech_recognition_model.__file__).resolve().parent
    assert DATA_CONTRACT_PATH == package / "data_contract.yaml"
    assert DATA_CONTRACT_PATH.is_file()
    assert project_root() == ROOT
