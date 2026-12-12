import numpy as np
import pandas as pd
import pytest

from attribution import (
    attribute_tool_tokens_hybrid,
    main,
    summarize_attribution_report,
)


def test_direct_match_and_missing_tokens_are_distinguished():
    tools = pd.DataFrame(
        [
            {
                "tool_call_id": "known",
                "tool_name": "search",
                "start_time": "2026-12-13 10:00:00",
                "end_time": "2026-12-13 10:00:10",
            },
            {
                "tool_call_id": "missing",
                "tool_name": "fetch",
                "start_time": "2026-12-13 10:00:00",
                "end_time": "2026-12-13 10:00:10",
            },
        ]
    )
    usage = pd.DataFrame(
        [
            {
                "tool_call_id": "known",
                "timestamp": "2026-12-13 10:00:01",
                "total_tokens": 25,
            },
            {
                "tool_call_id": "missing",
                "timestamp": "2026-12-13 10:00:02",
                "total_tokens": np.nan,
            },
        ]
    )

    result = attribute_tool_tokens_hybrid(tools, usage).set_index("tool_call_id")

    assert result.loc["known", "attribution_status"] == "DIRECT_MATCHED"
    assert result.loc["known", "actual_tokens"] == 25
    assert pd.isna(result.loc["known", "time_allocated_tokens"])
    assert (
        result.loc["missing", "attribution_status"]
        == "DIRECT_MATCHED_MISSING_TOKENS"
    )
    assert pd.isna(result.loc["missing", "actual_tokens"])


def test_duplicate_ids_raise_or_conserve_actual_total_proportionally():
    tools = pd.DataFrame(
        [
            {
                "tool_call_id": "dup",
                "tool_name": "first",
                "start_time": "2026-12-13 10:00:00",
                "end_time": "2026-12-13 10:00:10",
            },
            {
                "tool_call_id": "dup",
                "tool_name": "second",
                "start_time": "2026-12-13 10:00:20",
                "end_time": "2026-12-13 10:00:50",
            },
        ]
    )
    usage = pd.DataFrame(
        [
            {
                "tool_call_id": "dup",
                "timestamp": "2026-12-13 10:00:15",
                "total_tokens": 400,
            }
        ]
    )

    with pytest.raises(ValueError, match="Duplicate"):
        attribute_tool_tokens_hybrid(tools, usage)

    result = attribute_tool_tokens_hybrid(
        tools, usage, duplicate_id_policy="proportional"
    )
    assert np.allclose(result["actual_tokens"], [100, 300])
    assert result["actual_tokens"].sum() == pytest.approx(400)


def test_zero_duration_duplicate_ids_are_split_equally():
    tools = pd.DataFrame(
        [
            {
                "tool_call_id": "instant",
                "tool_name": "cache",
                "start_time": "2026-12-13 10:00:05",
                "end_time": "2026-12-13 10:00:05",
            }
            for _ in range(3)
        ]
    )
    usage = pd.DataFrame(
        [
            {
                "tool_call_id": "instant",
                "timestamp": "2026-12-13 10:00:05",
                "total_tokens": 300,
            }
        ]
    )

    result = attribute_tool_tokens_hybrid(
        tools, usage, duplicate_id_policy="proportional"
    )
    assert np.allclose(result["actual_tokens"], [100, 100, 100])
    assert result["actual_tokens"].sum() == pytest.approx(300)


def test_unattributed_pool_is_allocated_by_overlap_and_row_id():
    tools = pd.DataFrame(
        [
            {
                "tool_call_id": None,
                "tool_name": "short",
                "start_time": "2026-12-13 10:00:00",
                "end_time": "2026-12-13 10:00:20",
            },
            {
                "tool_call_id": None,
                "tool_name": "long",
                "start_time": "2026-12-13 10:00:00",
                "end_time": "2026-12-13 10:00:40",
            },
        ]
    )
    usage = pd.DataFrame(
        [
            {
                "tool_call_id": None,
                "timestamp": "2026-12-13 10:00:10",
                "total_tokens": 90,
            },
            {
                "tool_call_id": "orphan",
                "timestamp": "2026-12-13 10:00:15",
                "total_tokens": 999,
            },
        ]
    )

    result = attribute_tool_tokens_hybrid(tools, usage)

    assert np.allclose(result["time_allocated_tokens"], [30, 60])
    assert result["time_allocated_tokens"].sum() == pytest.approx(90)
    assert (result["attribution_status"] == "UNATTRIBUTED_FALLBACK").all()


def test_fallback_status_uses_unrounded_allocation():
    tools = pd.DataFrame(
        [
            {
                "tool_call_id": None,
                "tool_name": "first",
                "start_time": "2026-12-13 10:00:00",
                "end_time": "2026-12-13 10:00:10",
            },
            {
                "tool_call_id": None,
                "tool_name": "second",
                "start_time": "2026-12-13 10:00:00",
                "end_time": "2026-12-13 10:00:10",
            },
        ]
    )
    usage = pd.DataFrame(
        [
            {
                "tool_call_id": None,
                "timestamp": "2026-12-13 10:00:05",
                "total_tokens": 0.001,
            }
        ]
    )

    result = attribute_tool_tokens_hybrid(tools, usage)
    assert (result["attribution_status"] == "UNATTRIBUTED_FALLBACK").all()
    assert np.allclose(result["time_allocated_tokens"], [0.0, 0.0])


def test_upper_boundary_usage_is_not_dropped():
    tools = pd.DataFrame(
        [
            {
                "tool_call_id": None,
                "tool_name": "boundary",
                "start_time": "2026-12-13 10:00:30",
                "end_time": "2026-12-13 10:01:30",
            }
        ]
    )
    usage = pd.DataFrame(
        [
            {
                "tool_call_id": None,
                "timestamp": "2026-12-13 10:01:00",
                "total_tokens": 120,
            }
        ]
    )

    result = attribute_tool_tokens_hybrid(tools, usage)
    assert result.loc[0, "time_allocated_tokens"] == pytest.approx(120)


def test_negative_unattributed_pool_is_rejected_or_conserved():
    tools = pd.DataFrame(
        [
            {
                "tool_call_id": None,
                "tool_name": "first",
                "start_time": "2026-12-13 10:00:00",
                "end_time": "2026-12-13 10:00:20",
            },
            {
                "tool_call_id": None,
                "tool_name": "second",
                "start_time": "2026-12-13 10:00:00",
                "end_time": "2026-12-13 10:00:40",
            },
        ]
    )
    usage = pd.DataFrame(
        [
            {
                "tool_call_id": None,
                "timestamp": "2026-12-13 10:00:10",
                "total_tokens": 100,
            },
            {
                "tool_call_id": None,
                "timestamp": "2026-12-13 10:00:50",
                "total_tokens": -250,
            },
        ]
    )

    with pytest.raises(ValueError, match="negative"):
        attribute_tool_tokens_hybrid(tools, usage)

    result = attribute_tool_tokens_hybrid(
        tools, usage, allow_negative_tokens=True
    )
    assert np.allclose(result["time_allocated_tokens"], [-50, -100])
    assert result["time_allocated_tokens"].sum() == pytest.approx(-150)


@pytest.mark.parametrize(
    ("start_time", "end_time"),
    [
        (pd.NaT, "2026-12-13 10:00:10"),
        ("2026-12-13 10:00:10", pd.NaT),
    ],
)
def test_missing_tool_timestamps_raise(start_time, end_time):
    tools = pd.DataFrame(
        [
            {
                "tool_call_id": "c1",
                "tool_name": "search",
                "start_time": start_time,
                "end_time": end_time,
            }
        ]
    )
    usage = pd.DataFrame(
        [
            {
                "tool_call_id": None,
                "timestamp": "2026-12-13 10:00:00",
                "total_tokens": 1,
            }
        ]
    )
    with pytest.raises(ValueError, match="NaT"):
        attribute_tool_tokens_hybrid(tools, usage)


def test_reversed_tool_interval_raises():
    tools = pd.DataFrame(
        [
            {
                "tool_call_id": "c1",
                "tool_name": "search",
                "start_time": "2026-12-13 10:00:20",
                "end_time": "2026-12-13 10:00:10",
            }
        ]
    )
    with pytest.raises(ValueError, match="earlier"):
        attribute_tool_tokens_hybrid(tools, pd.DataFrame())


def test_missing_usage_timestamp_and_invalid_bucket_frequency_raise():
    tools = pd.DataFrame(
        [
            {
                "tool_call_id": None,
                "tool_name": "search",
                "start_time": "2026-12-13 10:00:00",
                "end_time": "2026-12-13 10:00:10",
            }
        ]
    )
    usage = pd.DataFrame(
        [{"tool_call_id": None, "timestamp": pd.NaT, "total_tokens": 1}]
    )
    with pytest.raises(ValueError, match="NaT"):
        attribute_tool_tokens_hybrid(tools, usage)

    valid_usage = pd.DataFrame(
        [
            {
                "tool_call_id": None,
                "timestamp": "2026-12-13 10:00:05",
                "total_tokens": 1,
            }
        ]
    )
    with pytest.raises(ValueError, match="positive"):
        attribute_tool_tokens_hybrid(tools, valid_usage, bucket_freq="0min")


def test_empty_inputs_and_no_attribution():
    tools = pd.DataFrame(
        [
            {
                "tool_call_id": "c1",
                "tool_name": "search",
                "start_time": "2026-12-13 10:00:00",
                "end_time": "2026-12-13 10:00:10",
            }
        ]
    )
    empty_tools = attribute_tool_tokens_hybrid(pd.DataFrame(), pd.DataFrame())
    assert empty_tools.empty
    assert empty_tools.columns.tolist() == [
        "tool_call_id",
        "tool_name",
        "start_time",
        "end_time",
        "attribution_status",
        "actual_tokens",
        "time_allocated_tokens",
    ]

    empty_usage = attribute_tool_tokens_hybrid(tools, pd.DataFrame())
    assert empty_usage.loc[0, "attribution_status"] == "NO_ATTRIBUTION"
    assert pd.isna(empty_usage.loc[0, "actual_tokens"])
    assert pd.isna(empty_usage.loc[0, "time_allocated_tokens"])

    orphan_usage = pd.DataFrame(
        [
            {
                "tool_call_id": "orphan",
                "timestamp": "2026-12-13 10:00:05",
                "total_tokens": 10,
            }
        ]
    )
    no_pool = attribute_tool_tokens_hybrid(tools, orphan_usage)
    assert no_pool.loc[0, "attribution_status"] == "NO_ATTRIBUTION"


def test_column_mapping_id_normalization_and_mixed_timezones():
    tools = pd.DataFrame(
        [
            {
                "call_id": " call-1 ",
                "name": "search",
                "started": "2026-12-13T10:00:00-05:00",
                "finished": "2026-12-13T15:00:10Z",
            }
        ]
    )
    usage = pd.DataFrame(
        [
            {
                "call_id": "call-1",
                "event_time": "2026-12-13T15:00:05+00:00",
                "tokens": 42,
            }
        ]
    )

    result = attribute_tool_tokens_hybrid(
        tools,
        usage,
        tool_column_map={
            "tool_call_id": "call_id",
            "tool_name": "name",
            "start_time": "started",
            "end_time": "finished",
        },
        usage_column_map={
            "tool_call_id": "call_id",
            "timestamp": "event_time",
            "total_tokens": "tokens",
        },
    )

    assert result.loc[0, "tool_call_id"] == "call-1"
    assert result.loc[0, "attribution_status"] == "DIRECT_MATCHED"
    assert result.loc[0, "actual_tokens"] == 42
    assert str(result.loc[0, "start_time"].tz) == "UTC"
    assert result.loc[0, "start_time"] == pd.Timestamp("2026-12-13T15:00:00Z")


def test_blank_ids_are_normalized_to_unattributed():
    tools = pd.DataFrame(
        [
            {
                "tool_call_id": " ",
                "tool_name": "search",
                "start_time": "2026-12-13 10:00:00",
                "end_time": "2026-12-13 10:00:10",
            }
        ]
    )
    usage = pd.DataFrame(
        [
            {
                "tool_call_id": "",
                "timestamp": "2026-12-13 10:00:05",
                "total_tokens": 9,
            }
        ]
    )

    result = attribute_tool_tokens_hybrid(tools, usage)
    assert pd.isna(result.loc[0, "tool_call_id"])
    assert result.loc[0, "attribution_status"] == "UNATTRIBUTED_FALLBACK"
    assert result.loc[0, "time_allocated_tokens"] == 9


def test_summary_and_ledger_reconciliation_include_orphan_usage():
    tools = pd.DataFrame(
        [
            {
                "tool_call_id": "direct",
                "tool_name": "search",
                "start_time": "2026-12-13 10:00:00",
                "end_time": "2026-12-13 10:00:10",
            },
            {
                "tool_call_id": None,
                "tool_name": "fallback",
                "start_time": "2026-12-13 10:00:00",
                "end_time": "2026-12-13 10:00:10",
            },
        ]
    )
    usage = pd.DataFrame(
        [
            {
                "tool_call_id": "direct",
                "timestamp": "2026-12-13 10:00:05",
                "total_tokens": 10,
            },
            {
                "tool_call_id": "orphan",
                "timestamp": "2026-12-13 10:00:05",
                "total_tokens": 5,
            },
            {
                "tool_call_id": None,
                "timestamp": "2026-12-13 10:00:05",
                "total_tokens": 20,
            },
        ]
    )
    attributed = attribute_tool_tokens_hybrid(tools, usage)

    report = summarize_attribution_report(attributed, usage)

    assert report["summary"].loc[0, "execution_count"] == 2
    assert report["summary"].loc[0, "actual_tokens"] == 10
    assert report["summary"].loc[0, "time_allocated_tokens"] == 20
    direct = report["reconciliation"].set_index("ledger_category")
    assert direct.loc["direct_id_usage", "ledger_tokens"] == 15
    assert direct.loc["direct_id_usage", "difference"] == 5
    assert direct.loc["unattributed_usage", "difference"] == 0
    assert direct.loc["total", "difference"] == 5


def test_cli_reads_mapped_csv_and_writes_attribution(tmp_path):
    tools_path = tmp_path / "tools.csv"
    usage_path = tmp_path / "usage.csv"
    output_path = tmp_path / "result.csv"
    pd.DataFrame(
        [
            {
                "call_id": " c1 ",
                "name": "search",
                "started": "2026-12-13T10:00:00Z",
                "finished": "2026-12-13T10:00:10Z",
            }
        ]
    ).to_csv(tools_path, index=False)
    pd.DataFrame(
        [
            {
                "call_id": "c1",
                "event_time": "2026-12-13T10:00:05Z",
                "tokens": 12,
            }
        ]
    ).to_csv(usage_path, index=False)

    exit_code = main(
        [
            "--tools",
            str(tools_path),
            "--usage",
            str(usage_path),
            "--output",
            str(output_path),
            "--tool-column-map",
            '{"tool_call_id":"call_id","tool_name":"name","start_time":"started","end_time":"finished"}',
            "--usage-column-map",
            '{"tool_call_id":"call_id","timestamp":"event_time","total_tokens":"tokens"}',
        ]
    )

    output = pd.read_csv(output_path)
    assert exit_code == 0
    assert output.loc[0, "attribution_status"] == "DIRECT_MATCHED"
    assert output.loc[0, "actual_tokens"] == 12
