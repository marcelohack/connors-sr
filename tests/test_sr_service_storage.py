"""Storage round-trip and external-method loading tests for SRService.

These exercise the real filesystem under a temporary ``CONNORS_HOME`` rather
than mocking ``Path``/``open``, so that the save layout and the list/delete
layout are checked against each other.
"""

import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import pytest

from connors_sr.core.support_resistance import PivotPointsCalculator, SRResult
from connors_sr.services.sr_service import SRCalculationRequest, SRService


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    """Deterministic OHLCV frame with a ticker attribute."""
    dates = pd.date_range("2023-01-01", periods=40, freq="D")
    rng = np.random.default_rng(7)
    close = 100 + np.cumsum(rng.normal(0, 0.5, 40))
    data = pd.DataFrame(
        {
            "Open": close + rng.normal(0, 0.2, 40),
            "High": close + rng.uniform(0.2, 1.0, 40),
            "Low": close - rng.uniform(0.2, 1.0, 40),
            "Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, 40),
        },
        index=dates,
    )
    data.ticker = "TEST"
    return data


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SRService]:
    """SRService rooted at an isolated CONNORS_HOME."""
    monkeypatch.setenv("CONNORS_HOME", str(tmp_path))
    yield SRService()


@pytest.fixture
def sr_result(ohlcv: pd.DataFrame) -> SRResult:
    return PivotPointsCalculator().calculate(ohlcv)


class TestSavedResultRoundTrip:
    """What _save_results writes must be what list/load/delete can find."""

    def test_saved_result_is_listed(
        self, service: SRService, sr_result: SRResult
    ) -> None:
        request = SRCalculationRequest(
            ticker="TEST", method="pivot_points", market_config="america"
        )
        saved_path = service._save_results(sr_result, request)

        listed = service.list_saved_results()

        assert len(listed) == 1
        entry = listed[0]
        assert entry["file_path"] == saved_path
        assert entry["ticker"] == "TEST"
        assert entry["market"] == "america"
        assert entry["method"] == "pivot_points"
        assert entry["start_date"] == "2023-01-01"
        assert entry["end_date"] == "2023-02-09"

    def test_saved_result_can_be_loaded_back(
        self, service: SRService, sr_result: SRResult
    ) -> None:
        request = SRCalculationRequest(ticker="TEST", method="pivot_points")
        saved_path = service._save_results(sr_result, request)

        loaded = service.load_saved_result(saved_path)

        assert loaded is not None
        assert loaded["ticker"] == "TEST"
        assert loaded["method"] == "pivot_points"
        assert len(loaded["levels"]) == len(sr_result.levels)

    def test_delete_removes_result_and_its_plot(
        self, service: SRService, sr_result: SRResult
    ) -> None:
        request = SRCalculationRequest(ticker="TEST", method="pivot_points")
        saved_path = service._save_results(sr_result, request)
        plot_path = service._generate_plot(sr_result, request)

        assert service.delete_saved_result(saved_path) is True

        assert not Path(saved_path).exists()
        assert not Path(plot_path).exists()
        assert service.list_saved_results() == []

    def test_delete_missing_file_returns_false(self, service: SRService) -> None:
        missing = service.sr_base_dir / "pivot_points" / "NOPE_america_a_b.json"
        assert service.delete_saved_result(str(missing)) is False

    def test_load_missing_file_returns_none(self, service: SRService) -> None:
        assert service.load_saved_result("/no/such/result.json") is None


class TestListSavedResults:
    def test_empty_when_nothing_saved(self, service: SRService) -> None:
        assert service.list_saved_results() == []

    def test_reads_legacy_nested_layout(self, service: SRService) -> None:
        """Older runs wrote {method}/{market}/{ticker}_{start}_{end}.json."""
        legacy_dir = service.sr_base_dir / "vwap_zones" / "australia"
        legacy_dir.mkdir(parents=True)
        legacy_file = legacy_dir / "BHP_2023-09-12_2025-09-10.json"
        legacy_file.write_text(json.dumps({"ticker": "BHP"}))

        listed = service.list_saved_results()

        assert len(listed) == 1
        assert listed[0]["ticker"] == "BHP"
        assert listed[0]["market"] == "australia"
        assert listed[0]["method"] == "vwap_zones"
        assert listed[0]["start_date"] == "2023-09-12"
        assert listed[0]["end_date"] == "2025-09-10"

    def test_filters_by_method(self, service: SRService, sr_result: SRResult) -> None:
        service._save_results(
            sr_result, SRCalculationRequest(ticker="TEST", method="pivot_points")
        )
        fractal_dir = service.sr_base_dir / "fractal"
        fractal_dir.mkdir(parents=True)
        (fractal_dir / "AAA_america_2023-01-01_2023-02-09.json").write_text("{}")

        assert len(service.list_saved_results()) == 2
        assert len(service.list_saved_results(method="fractal")) == 1
        assert service.list_saved_results(method="fractal")[0]["ticker"] == "AAA"

    def test_filters_by_market(self, service: SRService) -> None:
        method_dir = service.sr_base_dir / "fractal"
        method_dir.mkdir(parents=True)
        (method_dir / "AAA_america_2023-01-01_2023-02-09.json").write_text("{}")
        (method_dir / "BHP_australia_2023-01-01_2023-02-09.json").write_text("{}")

        listed = service.list_saved_results(market="australia")

        assert [entry["ticker"] for entry in listed] == ["BHP"]

    def test_plots_directory_is_not_listed_as_results(
        self, service: SRService, sr_result: SRResult
    ) -> None:
        request = SRCalculationRequest(ticker="TEST", method="pivot_points")
        service._save_results(sr_result, request)
        service._generate_plot(sr_result, request)

        listed = service.list_saved_results()

        assert len(listed) == 1
        assert Path(listed[0]["file_path"]).parent.name == "pivot_points"

    def test_unparseable_filename_degrades_gracefully(self, service: SRService) -> None:
        method_dir = service.sr_base_dir / "fractal"
        method_dir.mkdir(parents=True)
        (method_dir / "weird.json").write_text("{}")

        listed = service.list_saved_results()

        assert len(listed) == 1
        assert listed[0]["ticker"] == "weird"
        assert listed[0]["start_date"] == "unknown"
        assert listed[0]["market"] == "unknown"


EXTERNAL_METHOD_SOURCE = '''
"""External SR method relying entirely on names injected by the loader.

It deliberately imports nothing: BaseSRCalculator/SRResult/SRLevel/SRMethod
and pd/np must be provided by SRService.load_external_method.
"""


class ProminenceSRCalculator(BaseSRCalculator):  # noqa: F821
    """External calculator used in tests."""

    def __init__(self):
        super().__init__(SRMethod.FRACTAL)  # noqa: F821

    def calculate(self, data, **params):
        lows = pd.Series(data["Low"])  # noqa: F821 - exercises injected pandas
        level = float(np.min(lows))  # noqa: F821 - exercises injected numpy
        return SRResult(  # noqa: F821
            ticker="EXT",
            data=data,
            levels=[
                SRLevel(  # noqa: F821
                    level=level,
                    level_type="support",
                    method=SRMethod.FRACTAL,  # noqa: F821
                    strength=1.0,
                    touches=1,
                    first_occurrence=data.index[0],
                    last_occurrence=data.index[-1],
                )
            ],
            method=SRMethod.FRACTAL,  # noqa: F821
            parameters=dict(params),
            calculation_time=0.0,
        )

    def get_default_parameters(self):
        return {}

    def get_parameter_info(self):
        return {}
'''


class TestLoadExternalMethod:
    def test_loads_method_using_injected_names(
        self, service: SRService, tmp_path: Path, ohlcv: pd.DataFrame
    ) -> None:
        method_file = tmp_path / "prominence_sr.py"
        method_file.write_text(EXTERNAL_METHOD_SOURCE)

        name = service.load_external_method(str(method_file))

        assert name == "prominencesrcalculator"
        assert name in service.calculators

        result = service.calculators[name].calculate(ohlcv)
        assert result.success
        assert result.levels[0].level == pytest.approx(ohlcv["Low"].min())

    def test_loaded_method_is_usable_through_calculate_sr(
        self, service: SRService, tmp_path: Path, ohlcv: pd.DataFrame, monkeypatch: Any
    ) -> None:
        method_file = tmp_path / "prominence_sr.py"
        method_file.write_text(EXTERNAL_METHOD_SOURCE)
        name = service.load_external_method(str(method_file))

        monkeypatch.setattr(SRService, "_download_data", lambda self, request: ohlcv)
        result = service.calculate_sr(SRCalculationRequest(ticker="TEST", method=name))

        assert result.success, result.error
        assert result.results is not None
        assert result.results.levels

    def test_missing_file_raises(self, service: SRService, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            service.load_external_method(str(tmp_path / "absent.py"))

    def test_non_python_file_raises(self, service: SRService, tmp_path: Path) -> None:
        not_python = tmp_path / "method.txt"
        not_python.write_text("nope")

        with pytest.raises(ValueError, match="Python"):
            service.load_external_method(str(not_python))

    def test_file_without_calculator_raises(
        self, service: SRService, tmp_path: Path
    ) -> None:
        empty = tmp_path / "empty_method.py"
        empty.write_text("VALUE = 1\n")

        with pytest.raises(ValueError, match="No SR method classes"):
            service.load_external_method(str(empty))


class TestDatasetFileLoading:
    def test_loads_title_case_csv(
        self, service: SRService, tmp_path: Path, ohlcv: pd.DataFrame
    ) -> None:
        csv_path = tmp_path / "data.csv"
        ohlcv.to_csv(csv_path)

        loaded = service._load_dataset_file(str(csv_path), "TEST")

        assert list(loaded.columns) == ["Open", "High", "Low", "Close", "Volume"]
        assert len(loaded) == len(ohlcv)

    def test_normalizes_lowercase_csv_columns(
        self, service: SRService, tmp_path: Path, ohlcv: pd.DataFrame
    ) -> None:
        csv_path = tmp_path / "lower.csv"
        ohlcv.rename(columns=str.lower).to_csv(csv_path)

        loaded = service._load_dataset_file(str(csv_path), "TEST")

        assert {"Open", "High", "Low", "Close", "Volume"} <= set(loaded.columns)

    def test_missing_file_raises(self, service: SRService, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            service._load_dataset_file(str(tmp_path / "absent.csv"), "TEST")

    def test_unsupported_extension_raises(
        self, service: SRService, tmp_path: Path
    ) -> None:
        bad = tmp_path / "data.parquet"
        bad.write_text("x")

        with pytest.raises(ValueError, match="Unsupported dataset file format"):
            service._load_dataset_file(str(bad), "TEST")

    def test_missing_columns_raises(self, service: SRService, tmp_path: Path) -> None:
        csv_path = tmp_path / "partial.csv"
        pd.DataFrame(
            {"Open": [1.0, 2.0], "Close": [1.5, 2.5]},
            index=pd.date_range("2023-01-01", periods=2, freq="D"),
        ).to_csv(csv_path)

        with pytest.raises(ValueError, match="missing required columns"):
            service._load_dataset_file(str(csv_path), "TEST")


class TestPrepareDataframe:
    def test_renames_lowercase_to_title_case(self, service: SRService) -> None:
        df = pd.DataFrame(
            {
                "open": [1.0],
                "high": [2.0],
                "low": [0.5],
                "close": [1.5],
                "volume": [100],
            }
        )

        prepared = service._prepare_dataframe_for_sr_calculation(df)

        assert list(prepared.columns) == ["Open", "High", "Low", "Close", "Volume"]
        assert list(df.columns) == ["open", "high", "low", "close", "volume"]
