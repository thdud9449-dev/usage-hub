# usage-hub

AI 사용량 일일 보고 모음. 보고 형식은 `usage/README.md` 참고.

## 도구 토큰 귀속 유틸리티

`attribution.py`는 도구 실행과 토큰 사용량을 `tool_call_id`로 직접 연결하고,
직접 연결되지 않은 사용량은 시간 버킷의 실행 구간 중첩 비율로 배분합니다.
`tool_column_map`과 `usage_column_map`으로 입력 컬럼명을 매핑할 수 있으며,
식별자 양쪽 끝 공백을 제거하고 빈 식별자를 미귀속 값으로 정규화합니다.
시간은 UTC로 표준화하며, 시간대가 없는 값은 UTC로 해석합니다.

Python 의존성과 테스트 도구 설치:

```sh
python -m pip install -e ".[test]"
python -m pytest
```

중복 `tool_call_id`는 기본적으로 오류입니다. 분할 실행 행을 처리해야 할 때만
`duplicate_id_policy="proportional"`을 사용하세요. 음수 토큰 로그는 기본적으로
거부되며, 보정 로그를 의도적으로 포함할 때 `allow_negative_tokens=True`를
지정합니다.

CSV 파일은 `python -m attribution --tools tools.csv --usage ledger.csv --output attributed.csv`
명령으로 처리할 수 있습니다. `--chunk-size`는 미연결 도구의 구간 전개에 사용할
청크 행 수이며 기본값은 `50000`입니다. 대용량 데이터에서 메모리 사용량을 조절하거나
작은 값으로 청크 처리 결과를 확인할 수 있습니다. CLI 컬럼 매핑은 canonical 이름에서
CSV 헤더로 가는 JSON 객체를 `--tool-column-map` 및 `--usage-column-map`에 전달합니다.
`summarize_attribution_report`는 상태별 KPI와 원장 대비 귀속 대사표를 반환합니다.

```sh
python -m attribution \
  --tools tools.csv \
  --usage ledger.csv \
  --output attributed.csv \
  --chunk-size 50000
```
