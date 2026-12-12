import argparse
import json
from collections.abc import Mapping

import numpy as np
import pandas as pd


OUTPUT_COLUMNS = [
    "tool_call_id",
    "tool_name",
    "start_time",
    "end_time",
    "attribution_status",
    "actual_tokens",
    "time_allocated_tokens",
]

TOOL_COLUMNS = ["tool_call_id", "tool_name", "start_time", "end_time"]
USAGE_COLUMNS = ["tool_call_id", "timestamp", "total_tokens"]


def _canonicalize_columns(frame, required_columns, column_map, frame_name):
    column_map = {} if column_map is None else column_map
    if not isinstance(column_map, Mapping):
        raise ValueError(f"{frame_name} column map must be a mapping.")

    if not all(
        isinstance(canonical, str) and isinstance(source, str)
        for canonical, source in column_map.items()
    ):
        raise ValueError(f"{frame_name} column map names must be strings.")

    unexpected = set(column_map) - set(required_columns)
    if unexpected:
        raise ValueError(
            f"{frame_name} column map has unknown canonical columns: "
            f"{sorted(unexpected)}"
        )

    rename_map = {
        source: canonical
        for canonical, source in column_map.items()
        if source != canonical
    }
    result = frame.rename(columns=rename_map).copy()
    if result.columns.duplicated().any():
        raise ValueError(f"{frame_name} column map creates duplicate columns.")
    missing = set(required_columns) - set(result.columns)
    if missing:
        raise ValueError(
            f"{frame_name} is missing required columns: {sorted(missing)}"
        )
    return result[required_columns].copy()


def _normalize_ids(series):
    def normalize(value):
        if isinstance(value, str):
            value = value.strip()
            return value if value else pd.NA
        return value

    return series.map(normalize)


def attribute_tool_tokens_hybrid(
    df_tools: pd.DataFrame,
    df_usage: pd.DataFrame,
    bucket_freq: str = "1min",
    duplicate_id_policy: str = "raise",
    allow_negative_tokens: bool = False,
    tool_column_map: Mapping[str, str] | None = None,
    usage_column_map: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Attribute usage directly by ID, then distribute unlinked usage by time.

    Column maps use canonical names as keys and input column names as values.
    All timestamps are normalized to UTC; naive timestamps are interpreted as UTC.
    """
    if duplicate_id_policy not in {"raise", "proportional"}:
        raise ValueError(
            "duplicate_id_policy must be 'raise' or 'proportional'."
        )

    if df_tools is None or df_tools.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    tools = _canonicalize_columns(
        df_tools, TOOL_COLUMNS, tool_column_map, "df_tools"
    ).reset_index(drop=True)
    tools["exec_row_id"] = np.arange(len(tools))
    tools["tool_call_id"] = _normalize_ids(tools["tool_call_id"])

    valid_ids = tools["tool_call_id"].dropna()
    if duplicate_id_policy == "raise" and valid_ids.duplicated().any():
        duplicates = valid_ids[valid_ids.duplicated()].unique().tolist()[:5]
        raise ValueError(f"Duplicate tool_call_id values in df_tools: {duplicates}")

    tools["start_time"] = pd.to_datetime(tools["start_time"], utc=True)
    tools["end_time"] = pd.to_datetime(tools["end_time"], utc=True)
    if tools["start_time"].isna().any() or tools["end_time"].isna().any():
        raise ValueError("df_tools start_time and end_time must not contain NaT.")
    if (tools["end_time"] < tools["start_time"]).any():
        raise ValueError("df_tools contains end_time earlier than start_time.")

    tools["adj_end_time"] = np.maximum(
        tools["end_time"],
        tools["start_time"] + pd.Timedelta(microseconds=1),
    )

    if df_usage is None or df_usage.empty:
        tools["attribution_status"] = "NO_ATTRIBUTION"
        tools["actual_tokens"] = np.nan
        tools["time_allocated_tokens"] = np.nan
        return tools[OUTPUT_COLUMNS]

    usage = _canonicalize_columns(
        df_usage, USAGE_COLUMNS, usage_column_map, "df_usage"
    )
    usage["tool_call_id"] = _normalize_ids(usage["tool_call_id"])
    usage["timestamp"] = pd.to_datetime(usage["timestamp"], utc=True)
    if usage["timestamp"].isna().any():
        raise ValueError("df_usage timestamp must not contain NaT.")

    usage["total_tokens"] = pd.to_numeric(usage["total_tokens"], errors="raise")
    token_values = usage["total_tokens"].dropna().to_numpy(dtype=float)
    if not np.isfinite(token_values).all():
        raise ValueError("df_usage total_tokens must contain finite values.")
    if not allow_negative_tokens and (token_values < 0).any():
        raise ValueError(
            "df_usage total_tokens contains negative values "
            "(allow_negative_tokens=False)."
        )

    freq_td = pd.Timedelta(bucket_freq)
    if freq_td <= pd.Timedelta(0):
        raise ValueError("bucket_freq must be a positive fixed duration.")

    matched_usage = usage[usage["tool_call_id"].notna()]
    if not matched_usage.empty:
        direct_agg = matched_usage.groupby("tool_call_id", as_index=False).agg(
            id_total_actual_tokens=(
                "total_tokens",
                lambda values: values.sum(min_count=1),
            ),
            direct_match_count=("tool_call_id", "size"),
        )
        tools = tools.merge(direct_agg, on="tool_call_id", how="left")
    else:
        tools["id_total_actual_tokens"] = np.nan
        tools["direct_match_count"] = 0

    has_valid_id = tools["tool_call_id"].notna()
    tools["direct_match_count"] = np.where(
        has_valid_id, tools["direct_match_count"].fillna(0), 0
    ).astype(int)
    tools["is_matched"] = tools["direct_match_count"].gt(0)

    if duplicate_id_policy == "proportional" and tools["is_matched"].any():
        raw_duration = (tools["end_time"] - tools["start_time"]).dt.total_seconds()
        id_duration = raw_duration.groupby(tools["tool_call_id"]).transform("sum")
        id_row_count = tools.groupby("tool_call_id")["exec_row_id"].transform("count")
        weights = np.where(
            id_duration > 0,
            raw_duration / id_duration,
            1.0 / id_row_count,
        )
        tools["actual_tokens"] = np.where(
            tools["is_matched"],
            tools["id_total_actual_tokens"] * weights,
            np.nan,
        )
    else:
        tools["actual_tokens"] = np.where(
            tools["is_matched"],
            tools["id_total_actual_tokens"],
            np.nan,
        )

    raw_min = min(tools["start_time"].min(), usage["timestamp"].min())
    raw_max = max(tools["adj_end_time"].max(), usage["timestamp"].max())
    min_ts = raw_min.floor(bucket_freq)
    max_ts = (raw_max + pd.Timedelta(nanoseconds=1)).ceil(bucket_freq)
    bins = pd.date_range(start=min_ts, end=max_ts, freq=bucket_freq)
    interval_idx = pd.IntervalIndex.from_breaks(bins, closed="left")

    usage["bucket"] = pd.cut(usage["timestamp"], bins=interval_idx)
    unattributed_usage = usage[usage["tool_call_id"].isna()]
    unattributed_pool = (
        unattributed_usage.groupby("bucket", observed=False)["total_tokens"]
        .sum(min_count=1)
        .fillna(0)
    )
    if not allow_negative_tokens:
        unattributed_pool = unattributed_pool.clip(lower=0)
    unattributed_pool = unattributed_pool.rename("unattributed_pool_tokens")

    unmatched_tools = tools[~tools["is_matched"]]
    overlap_records = []
    for row in unmatched_tools.itertuples(index=False):
        bucket_start = row.start_time.floor(bucket_freq)
        bucket_end = (row.adj_end_time - pd.Timedelta(nanoseconds=1)).floor(
            bucket_freq
        )

        current = bucket_start
        while current <= bucket_end:
            next_bucket = current + freq_td
            overlap_start = max(row.start_time, current)
            overlap_end = min(row.adj_end_time, next_bucket)
            overlap_seconds = (overlap_end - overlap_start).total_seconds()
            if overlap_seconds > 0:
                overlap_records.append(
                    {
                        "exec_row_id": row.exec_row_id,
                        "bucket": pd.Interval(current, next_bucket, closed="left"),
                        "overlap_sec": overlap_seconds,
                    }
                )
            current = next_bucket

    if overlap_records:
        overlaps = pd.DataFrame(overlap_records)
        unmatched_duration = (
            overlaps.groupby("bucket", observed=False)["overlap_sec"]
            .sum()
            .rename("total_unmatched_overlap_sec")
        )
        overlaps = overlaps.merge(unattributed_pool, on="bucket", how="left")
        overlaps = overlaps.merge(
            unmatched_duration, on="bucket", how="left"
        )

        if allow_negative_tokens:
            has_pool = overlaps["unattributed_pool_tokens"].ne(0)
        else:
            has_pool = overlaps["unattributed_pool_tokens"].gt(0)
        has_allocatable_pool = has_pool & overlaps[
            "total_unmatched_overlap_sec"
        ].gt(0)

        overlaps["allocated_part"] = np.where(
            has_allocatable_pool,
            overlaps["unattributed_pool_tokens"]
            * (
                overlaps["overlap_sec"]
                / overlaps["total_unmatched_overlap_sec"]
            ),
            np.nan,
        )
        allocated = overlaps.groupby("exec_row_id", as_index=False).agg(
            raw_allocated_tokens=(
                "allocated_part",
                lambda values: values.sum(min_count=1),
            )
        )
        tools = tools.merge(allocated, on="exec_row_id", how="left")
    else:
        tools["raw_allocated_tokens"] = np.nan

    tools.loc[tools["is_matched"], "raw_allocated_tokens"] = np.nan
    tools["attribution_status"] = np.select(
        [
            tools["is_matched"] & tools["actual_tokens"].notna(),
            tools["is_matched"] & tools["actual_tokens"].isna(),
            (~tools["is_matched"]) & tools["raw_allocated_tokens"].notna(),
        ],
        [
            "DIRECT_MATCHED",
            "DIRECT_MATCHED_MISSING_TOKENS",
            "UNATTRIBUTED_FALLBACK",
        ],
        default="NO_ATTRIBUTION",
    )
    tools["time_allocated_tokens"] = tools["raw_allocated_tokens"].round(2)

    return tools[OUTPUT_COLUMNS]


def summarize_attribution_report(
    attributed_tools: pd.DataFrame,
    df_usage: pd.DataFrame,
    usage_column_map: Mapping[str, str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Return KPI totals and a ledger-to-attribution reconciliation table."""
    required_result = set(OUTPUT_COLUMNS)
    missing = required_result - set(attributed_tools.columns)
    if missing:
        raise ValueError(
            f"attributed_tools is missing required columns: {sorted(missing)}"
        )
    usage = _canonicalize_columns(
        df_usage, USAGE_COLUMNS, usage_column_map, "df_usage"
    )
    usage["tool_call_id"] = _normalize_ids(usage["tool_call_id"])
    usage["total_tokens"] = pd.to_numeric(usage["total_tokens"], errors="raise")

    def total(values):
        return values.sum(min_count=1) if values.notna().any() else 0.0

    statuses = attributed_tools["attribution_status"]
    actual_tokens = total(attributed_tools["actual_tokens"])
    allocated_tokens = total(attributed_tools["time_allocated_tokens"])
    direct_ledger = total(
        usage.loc[usage["tool_call_id"].notna(), "total_tokens"]
    )
    unattributed_ledger = total(
        usage.loc[usage["tool_call_id"].isna(), "total_tokens"]
    )
    total_ledger = total(usage["total_tokens"])
    direct_count = int(statuses.eq("DIRECT_MATCHED").sum())
    missing_tokens_count = int(
        statuses.eq("DIRECT_MATCHED_MISSING_TOKENS").sum()
    )
    fallback_count = int(statuses.eq("UNATTRIBUTED_FALLBACK").sum())
    no_attribution_count = int(statuses.eq("NO_ATTRIBUTION").sum())
    attributed_total = actual_tokens + allocated_tokens

    summary = pd.DataFrame(
        [
            {
                "execution_count": len(attributed_tools),
                "direct_matched_count": direct_count,
                "direct_matched_missing_tokens_count": missing_tokens_count,
                "fallback_count": fallback_count,
                "no_attribution_count": no_attribution_count,
                "actual_tokens": actual_tokens,
                "time_allocated_tokens": allocated_tokens,
                "ledger_tokens": total_ledger,
                "attributed_tokens": attributed_total,
                "unattributed_difference": total_ledger - attributed_total,
            }
        ]
    )
    reconciliation = pd.DataFrame(
        [
            {
                "ledger_category": "direct_id_usage",
                "ledger_tokens": direct_ledger,
                "attributed_tokens": actual_tokens,
                "difference": direct_ledger - actual_tokens,
            },
            {
                "ledger_category": "unattributed_usage",
                "ledger_tokens": unattributed_ledger,
                "attributed_tokens": allocated_tokens,
                "difference": unattributed_ledger - allocated_tokens,
            },
            {
                "ledger_category": "total",
                "ledger_tokens": total_ledger,
                "attributed_tokens": attributed_total,
                "difference": total_ledger - attributed_total,
            },
        ]
    )
    return {"summary": summary, "reconciliation": reconciliation}


def _parse_column_map(value):
    try:
        mapping = json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(
            f"column map must be valid JSON: {error}"
        ) from error
    if not isinstance(mapping, dict) or not all(
        isinstance(key, str) and isinstance(column, str)
        for key, column in mapping.items()
    ):
        raise argparse.ArgumentTypeError(
            "column map must be a JSON object of string names."
        )
    return mapping


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Attribute tool token usage from two CSV files."
    )
    parser.add_argument("--tools", required=True, help="Tool executions CSV.")
    parser.add_argument("--usage", required=True, help="Token usage ledger CSV.")
    parser.add_argument("--output", required=True, help="Output CSV path.")
    parser.add_argument("--bucket-freq", default="1min")
    parser.add_argument(
        "--duplicate-id-policy",
        choices=("raise", "proportional"),
        default="raise",
    )
    parser.add_argument("--allow-negative-tokens", action="store_true")
    parser.add_argument(
        "--tool-column-map",
        type=_parse_column_map,
        default=None,
        help='JSON map from canonical names to CSV columns, e.g. {"tool_call_id":"call_id"}.',
    )
    parser.add_argument(
        "--usage-column-map",
        type=_parse_column_map,
        default=None,
        help='JSON map from canonical names to CSV columns, e.g. {"timestamp":"created_at"}.',
    )
    args = parser.parse_args(argv)

    result = attribute_tool_tokens_hybrid(
        pd.read_csv(args.tools),
        pd.read_csv(args.usage),
        bucket_freq=args.bucket_freq,
        duplicate_id_policy=args.duplicate_id_policy,
        allow_negative_tokens=args.allow_negative_tokens,
        tool_column_map=args.tool_column_map,
        usage_column_map=args.usage_column_map,
    )
    result.to_csv(args.output, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
