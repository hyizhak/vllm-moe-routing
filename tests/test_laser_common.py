from experiments.utils.laser_common import (
    load_benchmark_records_from_dir,
    parse_benchmark_filename,
)


def test_parse_benchmark_filename_allows_decimal_dataset_tags() -> None:
    filename = (
        "bench_io256x256_mc512_np512_ar10.0_"
        "imbalanced-random_imb0.95.json"
    )
    parsed = parse_benchmark_filename(filename)
    assert parsed is not None
    assert parsed["arrival_rate"] == 10
    assert parsed["dataset"] == "imbalanced-random_imb0.95"


def test_load_benchmark_records_keeps_decimal_dataset_tag(tmp_path) -> None:
    filename = (
        "bench_io1x2_mc3_np4_ar5.5_imbalanced-random_imb0.95.json"
    )
    (tmp_path / filename).write_text(
        '{"dataset":"imbalanced-random_imb0.95",'
        '"mean_ttft_ms":1.5}',
        encoding="utf-8",
    )
    records = load_benchmark_records_from_dir(tmp_path)
    assert len(records) == 1
    assert records[0]["dataset"] == "imbalanced-random_imb0.95"
    assert records[0]["ttft"] == 1.5
