"""
Test Support & Resistance Calculator CLI

Tests the CLI interface for SR calculation, including:
- Method selection (pivot_points, fractal, vwap_zones, volume_profile)
- Parameter parsing and validation
- File operations (dataset loading, result saving)
- Error handling and edge cases
"""

import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from connors_sr.core.support_resistance import SRLevel, SRMethod, SRResult
from connors_sr.services.sr_service import SRServiceResult


class TestSRCalculatorCLI:
    """Test SR Calculator CLI functionality"""

    def _create_test_data(self) -> pd.DataFrame:
        """Create synthetic OHLCV data for testing"""
        dates = pd.date_range(start="2024-01-01", periods=100, freq="D")
        return pd.DataFrame(
            {
                "Open": [100 + i for i in range(100)],
                "High": [105 + i for i in range(100)],
                "Low": [95 + i for i in range(100)],
                "Close": [102 + i for i in range(100)],
                "Volume": [1000000] * 100,
            },
            index=dates,
        )

    def test_import_cli_module(self) -> None:
        """Test that the CLI module can be imported"""
        from connors_sr import cli

        assert hasattr(cli, "main")
        assert callable(cli.main)

    @patch("connors_sr.cli.SRService")
    @patch("connors_sr.cli.argparse.ArgumentParser.parse_args")
    def test_cli_pivot_points_method(
        self, mock_parse_args: Mock, mock_service_class: Mock
    ) -> None:
        """Test CLI with pivot points method"""
        # Setup mock arguments
        mock_args = Mock()
        mock_args.ticker = "AAPL"
        mock_args.method = "pivot_points"
        mock_args.external_method = None
        mock_args.datasource = "yfinance"
        mock_args.dataset_file = None
        mock_args.start = "2024-01-01"
        mock_args.end = "2024-12-31"
        mock_args.timespan = None
        mock_args.interval = "1d"
        mock_args.market = "america"
        mock_args.method_params = None
        mock_args.show_method_params = False
        mock_args.save_results = False
        mock_args.plot = False
        mock_args.save_plot = False
        mock_args.list_methods = False
        mock_args.list_datasources = False
        mock_args.list_markets = False
        mock_args.list_saved = False
        mock_args.verbose = False
        mock_parse_args.return_value = mock_args

        # Setup mock service
        mock_service = Mock()
        mock_service_class.return_value = mock_service

        # Mock service methods
        mock_service.get_available_methods.return_value = ["pivot_points", "fractal"]
        mock_service.get_datasources.return_value = ["yfinance", "polygon"]
        mock_service.get_market_configs.return_value = ["america", "australia"]
        mock_service.get_available_timeframes.return_value = ["1M", "3M", "6M"]
        mock_service.get_market_config_info.return_value = {
            "name": "United States",
            "yf_ticker_suffix": "",
        }
        mock_service.get_default_dates.return_value = {
            "start": "2024-01-01",
            "end": "2024-12-31",
        }

        # Mock calculation result
        test_data = self._create_test_data()
        test_levels = [
            SRLevel(
                level=100.0,
                level_type="support",
                method=SRMethod.PIVOT_POINTS,
                strength=0.8,
                touches=3,
                first_occurrence=test_data.index[0],
                last_occurrence=test_data.index[-1],
            ),
            SRLevel(
                level=110.0,
                level_type="resistance",
                method=SRMethod.PIVOT_POINTS,
                strength=0.7,
                touches=2,
                first_occurrence=test_data.index[0],
                last_occurrence=test_data.index[-1],
            ),
        ]
        calc_result = SRResult(
            ticker="AAPL",
            levels=test_levels,
            data=self._create_test_data(),
            method="pivot_points",
            parameters={},
            calculation_time=1.5,
        )
        service_result = SRServiceResult(
            ticker="AAPL",
            method="pivot_points",
            success=True,
            results=calc_result,
            results_path="/tmp/results.json",
            plot_path="/tmp/plot.html",
        )
        mock_service.calculate_sr.return_value = service_result

        from connors_sr.cli import main

        with patch("builtins.print"):
            main()

        # Verify service was called
        mock_service.calculate_sr.assert_called_once()

    @patch("connors_sr.cli.SRService")
    @patch("connors_sr.cli.argparse.ArgumentParser.parse_args")
    def test_cli_parameter_parsing(
        self, mock_parse_args: Mock, mock_service_class: Mock
    ) -> None:
        """Test parameter parsing from command line"""
        mock_args = Mock()
        mock_args.ticker = "AAPL"
        mock_args.method = "fractal"
        mock_args.external_method = None
        mock_args.datasource = "yfinance"
        mock_args.dataset_file = None
        mock_args.start = None
        mock_args.end = None
        mock_args.timespan = None
        mock_args.interval = "1d"
        mock_args.market = "america"
        mock_args.method_params = "period:5;threshold:0.02"
        mock_args.show_method_params = False
        mock_args.save_results = False
        mock_args.plot = False
        mock_args.save_plot = False
        mock_args.list_methods = False
        mock_args.list_datasources = False
        mock_args.list_markets = False
        mock_args.list_saved = False
        mock_args.verbose = False
        mock_parse_args.return_value = mock_args

        # Setup mock service
        mock_service = Mock()
        mock_service_class.return_value = mock_service
        mock_service.get_available_methods.return_value = ["fractal"]
        mock_service.get_datasources.return_value = ["yfinance"]
        mock_service.get_market_configs.return_value = ["america"]
        mock_service.get_available_timeframes.return_value = ["1M"]
        mock_service.get_market_config_info.return_value = {
            "name": "US",
            "yf_ticker_suffix": "",
        }
        mock_service.get_default_dates.return_value = {
            "start": "2024-01-01",
            "end": "2024-12-31",
        }

        # Mock result
        calc_result = SRResult(
            ticker="AAPL",
            levels=[],
            data=self._create_test_data(),
            method="fractal",
            parameters={"period": 5, "threshold": 0.02},
            calculation_time=1.0,
        )
        service_result = SRServiceResult(
            ticker="AAPL", method="fractal", success=True, results=calc_result
        )
        mock_service.calculate_sr.return_value = service_result

        from connors_sr.cli import main

        with patch("builtins.print"):
            main()

        # Verify parameters were passed
        call_args = mock_service.calculate_sr.call_args
        request = call_args[0][0]
        assert request.parameters is not None
        assert request.parameters["period"] == 5
        assert request.parameters["threshold"] == 0.02

    @patch("connors_sr.cli.SRService")
    @patch("connors_sr.cli.argparse.ArgumentParser.parse_args")
    def test_cli_dataset_file_loading(
        self, mock_parse_args: Mock, mock_service_class: Mock
    ) -> None:
        """Test loading from dataset file"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("Date,Open,High,Low,Close,Volume\n")
            f.write("2024-01-01,100,105,95,102,1000000\n")
            f.write("2024-01-02,102,107,97,104,1100000\n")
            test_file = f.name

        try:
            mock_args = Mock()
            mock_args.ticker = "AAPL"
            mock_args.method = "pivot_points"
            mock_args.external_method = None
            mock_args.datasource = "yfinance"
            mock_args.dataset_file = test_file
            mock_args.start = None
            mock_args.end = None
            mock_args.timespan = None
            mock_args.interval = "1d"
            mock_args.market = "america"
            mock_args.method_params = None
            mock_args.show_method_params = False
            mock_args.save_results = False
            mock_args.plot = False
            mock_args.save_plot = False
            mock_args.list_methods = False
            mock_args.list_datasources = False
            mock_args.list_markets = False
            mock_args.list_saved = False
            mock_args.verbose = False
            mock_parse_args.return_value = mock_args

            # Setup mock service
            mock_service = Mock()
            mock_service_class.return_value = mock_service
            mock_service.get_available_methods.return_value = ["pivot_points"]
            mock_service.get_datasources.return_value = ["yfinance"]
            mock_service.get_market_configs.return_value = ["america"]
            mock_service.get_available_timeframes.return_value = ["1M"]
            mock_service.get_market_config_info.return_value = {
                "name": "US",
                "yf_ticker_suffix": "",
            }

            # Mock result
            calc_result = SRResult(
                ticker="AAPL",
                levels=[],
                data=pd.DataFrame(),
                method="pivot_points",
                parameters={},
                calculation_time=1.0,
            )
            service_result = SRServiceResult(
                ticker="AAPL", method="pivot_points", success=True, results=calc_result
            )
            mock_service.calculate_sr.return_value = service_result

            from connors_sr.cli import main

            with patch("builtins.print"):
                main()

            # Verify dataset file was used
            call_args = mock_service.calculate_sr.call_args
            request = call_args[0][0]
            assert request.dataset_file == test_file
            assert request.datasource == "file"

        finally:
            Path(test_file).unlink()

    @patch("connors_sr.cli.SRService")
    @patch("connors_sr.cli.argparse.ArgumentParser.parse_args")
    def test_cli_list_methods(
        self, mock_parse_args: Mock, mock_service_class: Mock
    ) -> None:
        """Test --list-methods flag"""
        mock_args = Mock()
        mock_args.list_methods = True
        mock_args.list_datasources = False
        mock_args.list_markets = False
        mock_args.list_saved = False
        mock_parse_args.return_value = mock_args

        # Setup mock service
        mock_service = Mock()
        mock_service_class.return_value = mock_service
        mock_service.get_available_methods.return_value = ["pivot_points", "fractal"]
        mock_service.get_datasources.return_value = ["yfinance"]
        mock_service.get_market_configs.return_value = ["america"]
        mock_service.get_available_timeframes.return_value = ["1M"]
        mock_service.get_all_methods_info.return_value = {
            "pivot_points": {
                "description": "Classical pivot points",
                "default_parameters": {},
            },
            "fractal": {
                "description": "Fractal-based levels",
                "default_parameters": {"period": 5},
            },
        }

        from connors_sr.cli import main

        with patch("builtins.print") as mock_print:
            main()

        # Verify methods were listed
        mock_service.get_all_methods_info.assert_called_once()
        mock_print.assert_called()

    @patch("connors_sr.cli.SRService")
    @patch("connors_sr.cli.argparse.ArgumentParser.parse_args")
    def test_cli_list_datasources(
        self, mock_parse_args: Mock, mock_service_class: Mock
    ) -> None:
        """Test --list-datasources flag"""
        mock_args = Mock()
        mock_args.list_methods = False
        mock_args.list_datasources = True
        mock_args.list_markets = False
        mock_args.list_saved = False
        mock_parse_args.return_value = mock_args

        # Setup mock service
        mock_service = Mock()
        mock_service_class.return_value = mock_service
        mock_service.get_available_methods.return_value = []
        mock_service.get_datasources.return_value = ["yfinance", "polygon", "finnhub"]
        mock_service.get_market_configs.return_value = []
        mock_service.get_available_timeframes.return_value = []

        from connors_sr.cli import main

        with patch("builtins.print") as mock_print:
            main()

        # Verify datasources were listed (called at least once; argparse setup
        # may call it too)
        assert mock_service.get_datasources.call_count >= 1
        mock_print.assert_called()

    @patch("connors_sr.cli.SRService")
    @patch("connors_sr.cli.argparse.ArgumentParser.parse_args")
    def test_cli_list_markets(
        self, mock_parse_args: Mock, mock_service_class: Mock
    ) -> None:
        """Test --list-markets flag"""
        mock_args = Mock()
        mock_args.list_methods = False
        mock_args.list_datasources = False
        mock_args.list_markets = True
        mock_args.list_saved = False
        mock_parse_args.return_value = mock_args

        # Setup mock service
        mock_service = Mock()
        mock_service_class.return_value = mock_service
        mock_service.get_available_methods.return_value = []
        mock_service.get_datasources.return_value = []
        mock_service.get_market_configs.return_value = [
            "america",
            "australia",
            "brazil",
        ]
        mock_service.get_available_timeframes.return_value = []
        mock_service.get_market_config_info.side_effect = lambda x: {
            "america": {"name": "United States", "yf_ticker_suffix": ""},
            "australia": {"name": "Australia", "yf_ticker_suffix": ".AX"},
            "brazil": {"name": "Brazil", "yf_ticker_suffix": ".SA"},
        }.get(x)

        from connors_sr.cli import main

        with patch("builtins.print") as mock_print:
            main()

        # Verify markets were listed (called at least once, may be called during argparse setup too)
        assert mock_service.get_market_configs.call_count >= 1
        assert mock_service.get_market_config_info.call_count >= 3
        mock_print.assert_called()

    @patch("connors_sr.cli.SRService")
    @patch("connors_sr.cli.argparse.ArgumentParser.parse_args")
    def test_cli_list_saved_results(
        self, mock_parse_args: Mock, mock_service_class: Mock
    ) -> None:
        """Test --list-saved flag"""
        mock_args = Mock()
        mock_args.list_methods = False
        mock_args.list_datasources = False
        mock_args.list_markets = False
        mock_args.list_saved = True
        mock_parse_args.return_value = mock_args

        # Setup mock service
        mock_service = Mock()
        mock_service_class.return_value = mock_service
        mock_service.get_available_methods.return_value = []
        mock_service.get_datasources.return_value = []
        mock_service.get_market_configs.return_value = []
        mock_service.get_available_timeframes.return_value = []
        mock_service.list_saved_results.return_value = [
            {
                "ticker": "AAPL",
                "method": "pivot_points",
                "market": "america",
                "start_date": "2024-01-01",
                "end_date": "2024-12-31",
                "file_path": "/tmp/results.json",
                "modified": "2024-11-01",
            }
        ]

        from connors_sr.cli import main

        with patch("builtins.print") as mock_print:
            main()

        # Verify saved results were listed
        mock_service.list_saved_results.assert_called_once()
        mock_print.assert_called()

    @patch("connors_sr.cli.SRService")
    @patch("connors_sr.cli.argparse.ArgumentParser.parse_args")
    def test_cli_show_method_params(
        self, mock_parse_args: Mock, mock_service_class: Mock
    ) -> None:
        """Test --show-method-params flag"""
        mock_args = Mock()
        mock_args.ticker = "AAPL"
        mock_args.method = "fractal"
        mock_args.external_method = None
        mock_args.show_method_params = True
        mock_args.list_methods = False
        mock_args.list_datasources = False
        mock_args.list_markets = False
        mock_args.list_saved = False
        mock_parse_args.return_value = mock_args

        # Setup mock service
        mock_service = Mock()
        mock_service_class.return_value = mock_service
        mock_service.get_available_methods.return_value = ["fractal"]
        mock_service.get_datasources.return_value = []
        mock_service.get_market_configs.return_value = []
        mock_service.get_available_timeframes.return_value = []
        mock_service.get_method_info.return_value = {
            "description": "Fractal-based support/resistance",
            "parameter_info": {
                "period": {
                    "type": "int",
                    "default": 5,
                    "min": 3,
                    "max": 20,
                    "description": "Lookback period for fractals",
                }
            },
            "default_parameters": {"period": 5},
        }

        from connors_sr.cli import main

        with patch("builtins.print") as mock_print:
            main()

        # Verify method info was retrieved
        mock_service.get_method_info.assert_called_once_with("fractal")
        mock_print.assert_called()

    @patch("connors_sr.cli.SRService")
    @patch("connors_sr.cli.argparse.ArgumentParser.parse_args")
    def test_cli_external_method_loading(
        self, mock_parse_args: Mock, mock_service_class: Mock
    ) -> None:
        """Test external method loading"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write("# Custom SR method\n")
            method_file = f.name

        try:
            mock_args = Mock()
            mock_args.ticker = "AAPL"
            mock_args.method = None
            mock_args.external_method = method_file
            mock_args.datasource = "yfinance"
            mock_args.dataset_file = None
            mock_args.start = None
            mock_args.end = None
            mock_args.timespan = None
            mock_args.interval = "1d"
            mock_args.market = "america"
            mock_args.method_params = None
            mock_args.show_method_params = False
            mock_args.save_results = False
            mock_args.plot = False
            mock_args.save_plot = False
            mock_args.list_methods = False
            mock_args.list_datasources = False
            mock_args.list_markets = False
            mock_args.list_saved = False
            mock_args.verbose = False
            mock_parse_args.return_value = mock_args

            # Setup mock service
            mock_service = Mock()
            mock_service_class.return_value = mock_service
            mock_service.get_available_methods.return_value = []
            mock_service.get_datasources.return_value = ["yfinance"]
            mock_service.get_market_configs.return_value = ["america"]
            mock_service.get_available_timeframes.return_value = ["1M"]
            mock_service.get_market_config_info.return_value = {
                "name": "US",
                "yf_ticker_suffix": "",
            }
            mock_service.get_default_dates.return_value = {
                "start": "2024-01-01",
                "end": "2024-12-31",
            }
            mock_service.load_external_method.return_value = "custom_method"

            # Mock result
            calc_result = SRResult(
                ticker="AAPL",
                levels=[],
                data=self._create_test_data(),
                method="custom_method",
                parameters={},
                calculation_time=1.0,
            )
            service_result = SRServiceResult(
                ticker="AAPL", method="custom_method", success=True, results=calc_result
            )
            mock_service.calculate_sr.return_value = service_result

            from connors_sr.cli import main

            with patch("builtins.print"):
                main()

            # Verify external method was loaded
            mock_service.load_external_method.assert_called_once_with(method_file)

        finally:
            Path(method_file).unlink()

    @patch("connors_sr.cli.SRService")
    @patch("connors_sr.cli.argparse.ArgumentParser.parse_args")
    def test_cli_calculation_failure(
        self, mock_parse_args: Mock, mock_service_class: Mock
    ) -> None:
        """Test handling of calculation failure"""
        mock_args = Mock()
        mock_args.ticker = "INVALID"
        mock_args.method = "pivot_points"
        mock_args.external_method = None
        mock_args.datasource = "yfinance"
        mock_args.dataset_file = None
        mock_args.start = None
        mock_args.end = None
        mock_args.timespan = None
        mock_args.interval = "1d"
        mock_args.market = "america"
        mock_args.method_params = None
        mock_args.show_method_params = False
        mock_args.save_results = False
        mock_args.plot = False
        mock_args.save_plot = False
        mock_args.list_methods = False
        mock_args.list_datasources = False
        mock_args.list_markets = False
        mock_args.list_saved = False
        mock_args.verbose = False
        mock_parse_args.return_value = mock_args

        # Setup mock service
        mock_service = Mock()
        mock_service_class.return_value = mock_service
        mock_service.get_available_methods.return_value = ["pivot_points"]
        mock_service.get_datasources.return_value = ["yfinance"]
        mock_service.get_market_configs.return_value = ["america"]
        mock_service.get_available_timeframes.return_value = ["1M"]
        mock_service.get_market_config_info.return_value = {
            "name": "US",
            "yf_ticker_suffix": "",
        }
        mock_service.get_default_dates.return_value = {
            "start": "2024-01-01",
            "end": "2024-12-31",
        }

        # Mock failure result
        service_result = SRServiceResult(
            ticker="INVALID",
            method="pivot_points",
            results=None,
            success=False,
            error="Failed to fetch data for INVALID",
        )
        mock_service.calculate_sr.return_value = service_result

        from connors_sr.cli import main

        with patch("builtins.print") as mock_print:
            main()

        # Verify error was printed
        mock_print.assert_called()
        error_calls = [
            call
            for call in mock_print.call_args_list
            if "Failed to fetch data" in str(call)
        ]
        assert len(error_calls) > 0

    def test_parameter_parsing_integers(self) -> None:
        """Test parsing integer parameters"""
        from connors_sr.cli import _parse_method_params

        params = _parse_method_params("period:5;lookback:10")
        assert params == {"period": 5, "lookback": 10}

    def test_parameter_parsing_floats(self) -> None:
        """Test parsing float parameters"""
        from connors_sr.cli import _parse_method_params

        params = _parse_method_params("threshold:0.02;strength:0.5")
        assert params == {"threshold": 0.02, "strength": 0.5}

    def test_parameter_parsing_booleans(self) -> None:
        """Test parsing boolean parameters"""
        from connors_sr.cli import _parse_method_params

        params = _parse_method_params("use_volume:true;enable_plot:false")
        assert params == {"use_volume": True, "enable_plot": False}

    def test_parameter_parsing_lists(self) -> None:
        """Test parsing list parameters"""
        from connors_sr.cli import _parse_method_params

        params = _parse_method_params("levels:[1.0, 2.0, 3.0]")
        assert params == {"levels": [1.0, 2.0, 3.0]}

    def test_parameter_parsing_strings(self) -> None:
        """Test parsing string parameters"""
        from connors_sr.cli import _parse_method_params

        params = _parse_method_params("method:custom;type:support")
        assert params == {"method": "custom", "type": "support"}

    def test_parameter_parsing_mixed_types(self) -> None:
        """Test parsing mixed parameter types"""
        from connors_sr.cli import _parse_method_params

        params = _parse_method_params(
            "period:5;threshold:0.02;enabled:true;name:fractal"
        )
        assert params == {
            "period": 5,
            "threshold": 0.02,
            "enabled": True,
            "name": "fractal",
        }


class TestParseMethodParams:
    """Test CLI method parameter string parsing"""

    def test_basic_parsing(self) -> None:
        from connors_sr.cli import _parse_method_params

        result = _parse_method_params("period:20;include_midpoints:true")
        assert result == {"period": 20, "include_midpoints": True}

    def test_list_parsing(self) -> None:
        from connors_sr.cli import _parse_method_params

        assert _parse_method_params("std_devs:[1.0,2.0,3.0]") == {
            "std_devs": [1.0, 2.0, 3.0]
        }
        assert _parse_method_params("values:[1,2,3,4]") == {"values": [1, 2, 3, 4]}
        assert _parse_method_params("mixed:[1.5,2,text]") == {"mixed": [1.5, 2, "text"]}

    def test_scalar_types(self) -> None:
        from connors_sr.cli import _parse_method_params

        assert _parse_method_params("flag:false") == {"flag": False}
        assert _parse_method_params("threshold:0.75") == {"threshold": 0.75}
        assert _parse_method_params("name:test_value") == {"name": "test_value"}

    def test_mixed_types(self) -> None:
        from connors_sr.cli import _parse_method_params

        result = _parse_method_params("period:20;threshold:0.5;enabled:true;name:test")
        assert result == {
            "period": 20,
            "threshold": 0.5,
            "enabled": True,
            "name": "test",
        }

    def test_edge_cases(self) -> None:
        from connors_sr.cli import _parse_method_params

        assert _parse_method_params("") == {}
        assert _parse_method_params("empty:") == {"empty": ""}
        assert _parse_method_params("single:42") == {"single": 42}
        assert _parse_method_params("spaced: 42 ; another : test ") == {
            "spaced": 42,
            "another": "test",
        }
