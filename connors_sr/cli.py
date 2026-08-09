#!/usr/bin/env python3
"""
CLI for Support & Resistance Calculator

Provides command-line interface for calculating Support & Resistance levels
using various methods with data integration and visualization capabilities.

Installed as the ``connors-sr`` console script; also runnable via
``python -m connors_sr.cli``.
"""

import argparse
from pathlib import Path
from typing import Any, Dict

from connors_sr.services.sr_service import SRCalculationRequest, SRService


def _parse_method_params(param_string: str) -> Dict[str, Any]:
    """Parse method parameter string into dictionary"""
    params: Dict[str, Any] = {}
    for pair in param_string.split(";"):
        if ":" in pair:
            key, value = pair.split(":", 1)
            key = key.strip()
            value = value.strip()

            # Handle different value types
            if value.startswith("[") and value.endswith("]"):
                # Parse list [1.0, 2.0]
                list_values: list[Any] = []
                for v in value[1:-1].split(","):
                    v = v.strip()
                    try:
                        if "." in v:
                            list_values.append(float(v))
                        else:
                            list_values.append(int(v))
                    except ValueError:
                        list_values.append(v)  # Keep as string
                params[key] = list_values
            else:
                # Try to convert to appropriate type
                try:
                    if "." in value:
                        params[key] = float(value)
                    elif value.isdigit():
                        params[key] = int(value)
                    elif value.lower() in ["true", "false"]:
                        params[key] = value.lower() == "true"
                    else:
                        params[key] = value
                except ValueError:
                    params[key] = value

    return params


def main() -> None:
    """Main entry point for Support & Resistance Calculator CLI"""

    # Initialize SR service
    sr_service = SRService()

    parser = argparse.ArgumentParser(
        prog="connors-sr",
        description="Calculate Support & Resistance levels using various methods.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Examples:
  # Built-in methods:
  connors-sr --ticker AAPL --method pivot_points
  connors-sr --ticker AAPL --method fractal --method-params "lookback:7;min_strength:0.4"
  connors-sr --ticker MSFT --method vwap_zones --timespan 6M --plot --save-plot

  # External methods:
  connors-sr --ticker AAPL --external-method my_method.py --timespan 3M
  connors-sr --ticker TSLA --external-method bollinger_sr.py --save-results --plot

  # Method parameters (for built-in methods):
  connors-sr --ticker AAPL --method volume_profile --dataset-file data.csv --save-results

Available built-in methods: {', '.join(sr_service.get_available_methods())}
Available datasources: {', '.join(sr_service.get_datasources())}
Available markets: {', '.join(sr_service.get_market_configs())}
Available timeframes: {', '.join(sr_service.get_available_timeframes())}
        """,
    )

    # Required arguments
    parser.add_argument(
        "--ticker",
        type=str,
        required=True,
        help="Stock ticker symbol to analyze (e.g., AAPL, MSFT, TSLA)",
    )

    # Create mutually exclusive group for method selection
    method_group = parser.add_mutually_exclusive_group(required=True)

    method_group.add_argument(
        "--method",
        type=str,
        choices=sr_service.get_available_methods(),
        help="Built-in Support & Resistance calculation method",
    )

    method_group.add_argument(
        "--external-method",
        type=str,
        help=(
            "Path to external Python file containing SR calculation method "
            "(must use @registry.register_sr_method decorator)"
        ),
    )

    # Data source options
    parser.add_argument(
        "--datasource",
        type=str,
        default="yfinance",
        choices=sr_service.get_datasources(),
        help="Data source for quotes (default: yfinance)",
    )

    parser.add_argument(
        "--dataset-file",
        type=str,
        default=None,
        help=(
            "CSV or JSON file path to use as dataset instead of downloading "
            "(must contain OHLCV data)"
        ),
    )

    # Date range options
    parser.add_argument(
        "--start", type=str, default=None, help="Start date for analysis (YYYY-MM-DD)"
    )

    parser.add_argument(
        "--end", type=str, default=None, help="End date for analysis (YYYY-MM-DD)"
    )

    # Get available timeframes from service
    available_timeframes = sr_service.get_available_timeframes()
    parser.add_argument(
        "--timespan",
        choices=available_timeframes,
        help=(
            "Pre-defined timespan instead of custom dates. "
            f"Available: {', '.join(available_timeframes)}"
        ),
    )

    parser.add_argument(
        "--interval",
        type=str,
        default="1d",
        choices=["1m", "5m", "15m", "30m", "1h", "4h", "1d", "1wk", "1mo"],
        help='Time interval for quotes (default: "1d")',
    )

    # Market configuration
    parser.add_argument(
        "--market",
        type=str,
        default="america",
        choices=sr_service.get_market_configs(),
        help="Market configuration (default: america)",
    )

    # Method parameters
    parser.add_argument(
        "--method-params",
        type=str,
        default=None,
        help='Override method parameters (format: "key1:value1;key2:value2")',
    )

    parser.add_argument(
        "--show-method-params",
        action="store_true",
        help="Show available parameters for the specified method",
    )

    # Output options
    parser.add_argument(
        "--save-results",
        action="store_true",
        help="Save calculation results to file",
    )

    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate and display interactive plot in browser",
    )

    parser.add_argument(
        "--save-plot",
        action="store_true",
        help="Save plot to file",
    )

    # Information options
    parser.add_argument(
        "--list-methods",
        action="store_true",
        help="List all available calculation methods and exit",
    )

    parser.add_argument(
        "--list-datasources",
        action="store_true",
        help="List all available datasources and exit",
    )

    parser.add_argument(
        "--list-markets",
        action="store_true",
        help="List all available market configurations and exit",
    )

    parser.add_argument(
        "--list-saved",
        action="store_true",
        help="List saved SR calculation results and exit",
    )

    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")

    args = parser.parse_args()

    # Handle information requests
    if args.list_methods:
        print("📋 Available Support & Resistance calculation methods:")
        methods_info = sr_service.get_all_methods_info()
        for method, info in methods_info.items():
            print(f"\n🔹 {method}:")
            print(
                f"   Description: {info.get('description', 'No description available')}"
            )
            print(f"   Default parameters: {info.get('default_parameters', {})}")
        return

    if args.list_datasources:
        print("📋 Available datasources:")
        for ds in sr_service.get_datasources():
            print(f"  - {ds}")
        return

    if args.list_markets:
        print("🌍 Available market configurations:")
        for market in sr_service.get_market_configs():
            config_info = sr_service.get_market_config_info(market)
            if config_info:
                suffix_info = (
                    f" (suffix: {config_info['yf_ticker_suffix']})"
                    if config_info["yf_ticker_suffix"]
                    else " (no suffix)"
                )
                print(f"  - {market}: {config_info['name']}{suffix_info}")
        return

    if args.list_saved:
        print("💾 Saved SR calculation results:")
        saved_results = sr_service.list_saved_results()
        if not saved_results:
            print("  No saved results found.")
            return

        for saved in saved_results[:20]:  # Show last 20 results
            print(
                f"  📊 {saved['ticker']} ({saved['method']}) - {saved['market']}"
                f" - {saved['start_date']} to {saved['end_date']}"
            )
            print(f"      File: {saved['file_path']}")
            print(f"      Modified: {saved['modified']}")

        if len(saved_results) > 20:
            print(f"  ... and {len(saved_results) - 20} more results")
        return

    # Handle show method parameters
    if args.show_method_params:
        if args.external_method:
            print(
                "❌ Cannot show parameters for external method before loading."
                " Please load the external method first."
            )
            return

        method_info = sr_service.get_method_info(args.method)
        if not method_info:
            print(
                f"❌ Method '{args.method}' not found."
                f" Available: {sr_service.get_available_methods()}"
            )
            return

        print(f"Method: {args.method}")
        print(
            f"Description: {method_info.get('description', 'No description available')}"
        )
        print("\n📊 Available Parameters:")

        param_info = method_info.get("parameter_info", {})
        if not param_info:
            print("  No configurable parameters for this method.")
        else:
            for param_name, param_details in param_info.items():
                print(f"  🔹 {param_name}:")
                print(f"      Type: {param_details.get('type', 'unknown')}")
                print(f"      Default: {param_details.get('default', 'N/A')}")
                if "min" in param_details and "max" in param_details:
                    print(
                        f"      Range: {param_details['min']} - {param_details['max']}"
                    )
                print(
                    f"      Description: {param_details.get('description', 'No description')}"
                )

        print(f"\nDefault parameters: {method_info.get('default_parameters', {})}")
        return

    # Validate dataset file if provided
    if args.dataset_file:
        dataset_path = Path(args.dataset_file)
        if not dataset_path.exists():
            print(f"❌ Dataset file not found: {args.dataset_file}")
            return

        print(f"📁 Using dataset file: {args.dataset_file}")
        print(
            "⚠️  Note: When using dataset file, start/end dates and datasource"
            " are ignored"
        )

    print("=" * 100)
    print("🧮 SUPPORT & RESISTANCE CALCULATOR")
    print("=" * 100)

    print(f"📊 Ticker: {args.ticker}")
    print(f"🔍 Method: {args.method}")

    if not args.dataset_file:
        print(f"📡 Data Source: {args.datasource}")
        print(f"⏱️  Interval: {args.interval}")

    # Get market configuration info
    market_config_info = sr_service.get_market_config_info(args.market)
    if market_config_info:
        print(f"🌍 Market: {market_config_info['name']}")
        if market_config_info.get("yf_ticker_suffix"):
            print(f"🏷️  Ticker Suffix: {market_config_info['yf_ticker_suffix']}")

    # Get date range
    if args.timespan and not args.dataset_file:
        date_result = sr_service.calculate_dates_from_timeframe(
            timeframe=args.timespan, start_date=args.start, end_date=args.end
        )
        start_str = date_result["start"]
        end_str = date_result["end"]
        timespan_desc = sr_service.get_timeframe_description(args.timespan)
        print(f"📅 Timespan: {args.timespan} ({timespan_desc})")
        print(f"📅 Analysis Period: {start_str} to {end_str}")
    elif args.start and args.end and not args.dataset_file:
        start_str = args.start
        end_str = args.end
        print(f"📅 Analysis Period: {start_str} to {end_str}")
    elif not args.dataset_file:
        # Use default dates
        default_dates = sr_service.get_default_dates()
        start_str = args.start or default_dates["start"]
        end_str = args.end or default_dates["end"]
        print(f"📅 Analysis Period: {start_str} to {end_str} (default)")

    # Parse method parameters
    method_params = None
    if args.method_params:
        try:
            method_params = _parse_method_params(args.method_params)
            print(f"⚙️  Method parameter overrides: {args.method_params}")
        except Exception as e:
            print(f"❌ Error parsing method parameters: {e}")
            return

    print("=" * 100)

    # Determine which method to use
    if args.external_method:
        try:
            loaded_method_name = sr_service.load_external_method(args.external_method)
            print(f"✅ Loaded external SR method: {loaded_method_name}")
            selected_method = loaded_method_name
        except Exception as e:
            print(f"❌ Failed to load external SR method: {e}")
            return
    else:
        selected_method = args.method

    # Create calculation request
    request = SRCalculationRequest(
        ticker=args.ticker,
        method=selected_method,
        parameters=method_params,
        datasource=args.datasource if not args.dataset_file else "file",
        dataset_file=args.dataset_file,
        start=start_str if not args.dataset_file else None,
        end=end_str if not args.dataset_file else None,
        interval=args.interval,
        market_config=args.market,
        timeframe=args.timespan if not args.dataset_file else None,
        save_results=args.save_results,
        save_plot=args.save_plot,
        show_plot=args.plot,
    )

    # Run calculation
    try:
        print(
            f"🔄 Calculating {selected_method.title()} Support & Resistance"
            f" levels for {args.ticker}..."
        )

        result = sr_service.calculate_sr(request)

        if not result.success:
            print(f"❌ Calculation failed: {result.error}")
            return

        sr_result = result.results
        if sr_result is None:
            print("❌ Calculation returned no results")
            return

        print(f"✅ Calculation completed in {sr_result.calculation_time:.2f} seconds")
        print(f"📊 Data points analyzed: {len(sr_result.data)}")
        print(f"🎯 Support & Resistance levels found: {len(sr_result.levels)}")

        # Display results
        if sr_result.levels:
            print("\n" + "=" * 80)
            print("📋 IDENTIFIED SUPPORT & RESISTANCE LEVELS")
            print("=" * 80)

            # Sort levels by strength (descending)
            sorted_levels = sorted(
                sr_result.levels, key=lambda x: x.strength, reverse=True
            )

            support_levels = [
                level for level in sorted_levels if level.level_type == "support"
            ]
            resistance_levels = [
                level for level in sorted_levels if level.level_type == "resistance"
            ]

            if support_levels:
                print("\n🟢 SUPPORT LEVELS:")
                print("-" * 50)
                for i, level in enumerate(
                    support_levels[:5], 1
                ):  # Top 5 support levels
                    print(
                        f"{i:2d}. Level: ${level.level:8.2f}"
                        f" | Strength: {level.strength:5.2f}"
                        f" | Touches: {level.touches:3d}"
                    )
                    if args.verbose and level.metadata:
                        print(f"     Metadata: {level.metadata}")

            if resistance_levels:
                print("\n🔴 RESISTANCE LEVELS:")
                print("-" * 50)
                for i, level in enumerate(
                    resistance_levels[:5], 1
                ):  # Top 5 resistance levels
                    print(
                        f"{i:2d}. Level: ${level.level:8.2f}"
                        f" | Strength: {level.strength:5.2f}"
                        f" | Touches: {level.touches:3d}"
                    )
                    if args.verbose and level.metadata:
                        print(f"     Metadata: {level.metadata}")

        else:
            print(
                "⚠️  No significant support or resistance levels found with current parameters"
            )
            print("💡 Try adjusting method parameters or using different data range")

        # Show file paths if results were saved
        if result.results_path:
            print(f"\n💾 Results saved to: {result.results_path}")

        if result.plot_path:
            print(f"📊 Plot saved to: {result.plot_path}")
            if args.plot:
                print("🌐 Opening plot in browser...")

        print("\n" + "=" * 100)

        # Display method parameters used
        if args.verbose:
            print(f"⚙️  Method parameters used: {sr_result.parameters}")

            print("📈 DataFrame columns added:")
            original_cols = ["Open", "High", "Low", "Close", "Volume"]
            new_cols = [
                col for col in sr_result.data.columns if col not in original_cols
            ]
            for col in new_cols:
                print(f"     - {col}")

    except Exception as e:
        print(f"❌ Calculation failed: {e}")
        if args.verbose:
            import traceback

            traceback.print_exc()
        return

    print("✨ Support & Resistance calculation completed!")


if __name__ == "__main__":
    main()
