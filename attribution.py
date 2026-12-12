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
    renamed_columns = [rename_map.get(column, column) for column in frame.columns]
    if len(renamed_columns) != len(set(renamed_columns)):
        raise ValueError(f"{frame_name} column map creates duplicate columns.")
    source_columns = {
        canonical: column_map.get(canonical, canonical)
        for canonical in required_columns
    }
    missing = set(source_columns.values()) - set(frame.columns)
    if missing:
        raise ValueError(
            f"{frame_name} is missing required columns: {sorted(missing)}"
        )
    result = frame[list(source_columns.values())].copy()
    result.columns = required_columns
    return result


def _normalize_ids(series):
    def normalize(value):
        if isinstance(value, str):
            value = value.strip()
            return value if value else pd.NA
        return value

    return series.map(normalize)


def _to_ns_epoch(series: pd.Series) -> np.ndarray:
    """Return timestamps as nanosecond epoch integers, independent of resolution."""
    return series.dt.as_unit("ns").astype("int64").to_numpy()


def _expand_interval_chunk(
    start_ns: np.ndarray,
    end_ns: np.ndarray,
    bins_ns: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expand one bounded set of intervals into bucket positions and overlaps."""
    num_buckets = len(bins_ns) - 1
    start_bucket_idx = (
        np.searchsorted(bins_ns, start_ns, side="right") - 1
    )
    end_bucket_idx = (
        np.searchsorted(bins_ns, end_ns - 1, side="right") - 1
    )
    start_bucket_idx = np.clip(start_bucket_idx, 0, num_buckets - 1)
    end_bucket_idx = np.clip(end_bucket_idx, 0, num_buckets - 1)
    bucket_counts = np.maximum(end_bucket_idx - start_bucket_idx + 1, 0)
    pair_count = int(bucket_counts.sum())
    if pair_count == 0:
        empty_int = np.array([], dtype=np.int64)
        return empty_int, empty_int, np.array([], dtype=np.float64)

    row_positions = np.repeat(np.arange(len(start_ns)), bucket_counts)
    group_offsets = np.arange(pair_count) - np.repeat(
        np.cumsum(bucket_counts) - bucket_counts, bucket_counts
    )
    bucket_idx = start_bucket_idx[row_positions] + group_offsets
    overlap_seconds = np.maximum(
        0.0,
        (
            np.minimum(end_ns[row_positions], bins_ns[bucket_idx + 1])
            - np.maximum(start_ns[row_positions], bins_ns[bucket_idx])
        )
        / 1e9,
    )
    positive_overlap = overlap_seconds > 0
    return (
        row_positions[positive_overlap],
        bucket_idx[positive_overlap],
        overlap_seconds[positive_overlap],
    )


def attribute_tool_tokens_hybrid(
    df_tools: pd.DataFrame,
    df_usage: pd.DataFrame,
    bucket_freq: str = "1min",
    duplicate_id_policy: str = "raise",
    allow_negative_tokens: bool = False,
    tool_column_map: Mapping[str, str] | None = None,
    usage_column_map: Mapping[str, str] | None = None,
    chunk_size: int = 50_000,
) -> pd.DataFrame:
    """Attribute usage directly by ID, then distribute unlinked usage by time.

    Column maps use canonical names as keys and input column names as values.
    All timestamps are normalized to UTC; naive timestamps are interpreted as UTC.
    """
    if duplicate_id_policy not in {"raise", "proportional"}:
        raise ValueError(
            "duplicate_id_policy must be 'raise' or 'proportional'."
        )
    if (
        not isinstance(chunk_size, (int, np.integer))
        or isinstance(chunk_size, (bool, np.bool_))
        or chunk_size <= 0
    ):
        raise ValueError("chunk_size must be a positive integer.")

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

    tool_ids = tools["tool_call_id"]
    usage_ids = usage["tool_call_id"]
    tool_codes, unique_ids = pd.factorize(tool_ids, sort=False)
    usage_codes = unique_ids.get_indexer(usage_ids)
    matched_usage_codes = usage_codes >= 0
    num_unique_ids = len(unique_ids)

    usage_tokens = usage["total_tokens"].to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    direct_match_counts = np.bincount(
        usage_codes[matched_usage_codes], minlength=num_unique_ids
    )
    valid_token_mask = matched_usage_codes & ~np.isnan(usage_tokens)
    direct_token_sums = np.bincount(
        usage_codes[valid_token_mask],
        weights=usage_tokens[valid_token_mask],
        minlength=num_unique_ids,
    )
    direct_token_counts = np.bincount(
        usage_codes[valid_token_mask], minlength=num_unique_ids
    )
    id_total_actual_tokens = np.full(num_unique_ids, np.nan, dtype=np.float64)
    ids_with_tokens = direct_token_counts > 0
    id_total_actual_tokens[ids_with_tokens] = direct_token_sums[ids_with_tokens]

    direct_match_count = np.zeros(len(tools), dtype=np.int64)
    has_tool_id = tool_codes >= 0
    direct_match_count[has_tool_id] = direct_match_counts[tool_codes[has_tool_id]]
    tools["id_total_actual_tokens"] = np.nan
    tools.loc[has_tool_id, "id_total_actual_tokens"] = id_total_actual_tokens[
        tool_codes[has_tool_id]
    ]
    tools["direct_match_count"] = direct_match_count
    tools["is_matched"] = direct_match_count > 0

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
    bins_ns = bins.as_unit("ns").asi8
    num_buckets = len(bins_ns) - 1

    unattributed_usage = usage[usage["tool_call_id"].isna()]
    if not unattributed_usage.empty:
        usage_ns = _to_ns_epoch(unattributed_usage["timestamp"])
        usage_bucket_idx = np.searchsorted(bins_ns, usage_ns, side="right") - 1
        valid_usage = (
            (usage_bucket_idx >= 0) & (usage_bucket_idx < num_buckets)
        )
        usage_tokens = unattributed_usage["total_tokens"].fillna(0).to_numpy(
            dtype=np.float64
        )
        unattributed_pool = np.bincount(
            usage_bucket_idx[valid_usage],
            weights=usage_tokens[valid_usage],
            minlength=num_buckets,
        )
        if not allow_negative_tokens:
            unattributed_pool = np.maximum(unattributed_pool, 0.0)
    else:
        unattributed_pool = np.zeros(num_buckets, dtype=np.float64)

    unmatched_indices = np.flatnonzero(~tools["is_matched"].to_numpy())
    raw_allocated_tokens = np.full(len(tools), np.nan, dtype=np.float64)
    if len(unmatched_indices):
        start_ns = _to_ns_epoch(tools["start_time"])[unmatched_indices]
        end_ns = _to_ns_epoch(tools["adj_end_time"])[unmatched_indices]
        bucket_overlap_totals = np.zeros(num_buckets, dtype=np.float64)

        for chunk_start in range(0, len(unmatched_indices), chunk_size):
            chunk_end = min(chunk_start + chunk_size, len(unmatched_indices))
            _, bucket_idx, overlap_seconds = _expand_interval_chunk(
                start_ns[chunk_start:chunk_end],
                end_ns[chunk_start:chunk_end],
                bins_ns,
            )
            bucket_overlap_totals += np.bincount(
                bucket_idx,
                weights=overlap_seconds,
                minlength=num_buckets,
            )

        for chunk_start in range(0, len(unmatched_indices), chunk_size):
            chunk_end = min(chunk_start + chunk_size, len(unmatched_indices))
            chunk_len = chunk_end - chunk_start
            row_positions, bucket_idx, overlap_seconds = _expand_interval_chunk(
                start_ns[chunk_start:chunk_end],
                end_ns[chunk_start:chunk_end],
                bins_ns,
            )
            if not len(overlap_seconds):
                continue

            pool_tokens = unattributed_pool[bucket_idx]
            bucket_overlap = bucket_overlap_totals[bucket_idx]
            has_pool = (
                pool_tokens != 0.0
                if allow_negative_tokens
                else pool_tokens > 0.0
            ) & (bucket_overlap > 0.0)
            valid_rows = row_positions[has_pool]
            allocated_parts = pool_tokens[has_pool] * (
                overlap_seconds[has_pool] / bucket_overlap[has_pool]
            )
            if len(valid_rows):
                row_allocations = np.bincount(
                    valid_rows,
                    weights=allocated_parts,
                    minlength=chunk_len,
                )
                rows_with_allocations = (
                    np.bincount(valid_rows, minlength=chunk_len) > 0
                )
                raw_allocated_tokens[
                    unmatched_indices[
                        chunk_start:chunk_end
                    ][rows_with_allocations]
                ] = row_allocations[rows_with_allocations]

    tools["raw_allocated_tokens"] = raw_allocated_tokens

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


def _positive_int(value):
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("chunk_size must be a positive integer.") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError("chunk_size must be a positive integer.")
    return parsed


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
        "--chunk-size",
        type=_positive_int,
        default=50_000,
        help="Maximum unmatched tool rows expanded per pass (default: 50000).",
    )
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
        chunk_size=args.chunk_size,
    )
    result.to_csv(args.output, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
