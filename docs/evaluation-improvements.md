# A6-1 평가 항목에 맞춘 산출물 개선

작성일: 2026-10-11

기존 제출물과 evalmap을 대조한 차이를 코드·산출물·재실행 근거로 보완했다. 성능이 낮은 대조군도 보고하고, 과제 조건의 수학적 충돌이나 실기기 미검증을 성공으로 바꾸지 않는다.

## 검증

`python -m pytest -q` — 25 passed in 6.25s

실행 수치는 아래 재현 명령과 리포트에서 확인한다.

## Q1-02 — 과제 조건 재확인

**문항 Q1-02**: XOR 문제 또는 MNIST 분류가 에러 없이 수행되고, Loss가 정상적으로 감소하는가? (Loss \< 0.1 또는 정확도 95% 이상)

**수정 후 답변**: 평가의 XOR 또는 MNIST 조건에서 XOR 실측을 우선한다. 새 200epoch 동일 seed 비교에서 He XOR loss .02564/accuracy 100%를 확인했다. 기존 8×8 digits를 28×28 MNIST로 바꾸어 표기하지 않는다.

**근거**: [scripts/verify_zero_demo.py](../scripts/verify_zero_demo.py) · [reports/zero-demo-verification.json](../reports/zero-demo-verification.json) · [examples/xor.py](../examples/xor.py)

## Q4-04 — 실행 검증 완료

**문항 Q4-04**: 초기화 전략을 Zero Init으로 변경하고 학습을 실행하여 실패 현상을 직접 보여주세요.

**수정 후 답변**: Zero 초기화와 He 초기화를 같은 XOR·seed·200epoch로 직접 재실행했다. Zero loss .693147/accuracy 50%, He loss .025637/accuracy 100%다. 기존 실패 주장에 새 실행 증거를 추가했다.

**근거**: [scripts/verify_zero_demo.py](../scripts/verify_zero_demo.py) · [reports/zero-demo-verification.json](../reports/zero-demo-verification.json)
