# A6-1 — NumPy Autograd 엔진 (미션 제출물)


<!-- codyssey-links:start -->
## 🔗 Codyssey 연결

| 항목 | 링크 |
|---|---|
| **과제** | **A6-1** — AI의 속 엔진(두뇌)을 내 손으로 직접 만들어보기 · 심화(Advanced) 「AI/SW 심화」 · 딥러닝 엔진·진단 · 80h |
| 미션 원문 (정의서) | [`A6-1/a6-1-description.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A6-1/a6-1-description.md) · [`A6-1-mission.jpg`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A6-1/a6-1-mission.jpg) · [`meta.json`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A6-1/meta.json) |
| 이 과제 연결 카드 | [`A6-1/links.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A6-1/links.md) |
| 전체 연결 대장 | [`LINKS.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/LINKS.md) · 진행 현황 [`PROGRESS.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/PROGRESS.md) · [원문 API URL 41개](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/codyssey-all-urls.md) |
| 과정 허브 | [codyssey-A-studylog-hub](https://github.com/giyeop-cody/codyssey-A-studylog-hub) `missions/A6-1/` · `repos/A6-1/` 서브모듈 |
| 통합 레포 | [codyssey](https://github.com/giyeop-cody/codyssey) → `A6-1/`(제출물) · `A6-1-studylog/`(학습기록) 서브모듈 |
| A→M 연결 | [codyssey-AI-Applied](https://github.com/giyeop-cody/codyssey-AI-Applied) '다음 단계 (M 과정 연결)' |
| 같은 과제의 다른 레포 | <sub>학습기록(스터디)</sub> [giyeop-cody/codyssey-A6-1-studylog](https://github.com/giyeop-cody/codyssey-A6-1-studylog) 🔒 |
| 같은 과목 다른 과제 | [A6-2](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A6-2/links.md) |

> 🔒 = 비공개 레포. 상태·pin 커밋은 연결 카드와 `PROGRESS.md` 에 있다. 이 표는 2026-09-27 기준이며 미션 원문 3종은 원본 데이터라 진행 상태를 쓰지 않는다.
<!-- codyssey-links:end -->

- 학습·계획·결정 기록: [codyssey-A6-1-studylog](https://github.com/giyeop-cody/codyssey-A6-1-studylog)
- 이 레포의 일정·게이트: [`docs/learning-map.md`](docs/learning-map.md) (hub에서 발췌·자동 생성)
- 과정 전체: [codyssey-A-studylog-hub](https://github.com/giyeop-cody/codyssey-A-studylog-hub)

## 실행

```bash
pip install -r requirements.txt
python -m pytest -q                 # 기본: 미구현 게이트는 skip
MISSION_STRICT=1 python -m pytest -q  # 제출 직전: skip도 실패로 본다
```

## 상태

- 태스크 12개 중 완료(☑) **0** · 진행(◐) **1** · 남은 것 **11**
- 게이트 4개 → `tests/test_gates.py` 가 1게이트 1함수다.

## 규칙

1. 리포트에 적는 숫자는 이 레포가 실행해 만든 파일에서만 복사한다.
2. 명세 최소치 미달은 감추지 않고 아래 표로 남긴다.
3. `git status`에 데이터(csv·원본 이미지)가 보이면 즉시 `.gitignore`로 보낸다.

## 갭 표 (명세 요구 vs 현재)

| 요구 | 현재 | 부족분 | 계획 |
|---|---|---|---|
| (구현하며 채운다. 비워두면 '미검증'으로 취급) | | | |

