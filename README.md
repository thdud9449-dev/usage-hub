# usage-hub

AI 사용량 일일 보고 모음. 보고 형식은 `usage/README.md` 참고.

## 도구 토큰 귀속 유틸리티

`attribution.py`는 도구 실행과 토큰 사용량을 `tool_call_id`로 직접 연결하고,
직접 연결되지 않은 사용량은 시간 버킷의 실행 구간 중첩 비율로 배분합니다.

Python 의존성과 테스트 도구 설치:

```sh
python -m pip install -e ".[test]"
python -m pytest
```

중복 `tool_call_id`는 기본적으로 오류입니다. 분할 실행 행을 처리해야 할 때만
`duplicate_id_policy="proportional"`을 사용하세요. 음수 토큰 로그는 기본적으로
거부되며, 보정 로그를 의도적으로 포함할 때 `allow_negative_tokens=True`를
지정합니다.
