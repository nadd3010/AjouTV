from pathlib import Path
from fpga_uart_verify import readmemh

path = Path(__file__).parent / "kit_e2e" / "e2e_z.mem"
scores = readmemh(path)

# 기존 argmax의 Q8.8 임계값 0.5
THRESHOLD = 0x0080

normal = []
abnormal = []

for i, raw in enumerate(scores):
    value = raw & 0xFFFF

    # signed 16-bit 변환
    if value & 0x8000:
        value -= 0x10000

    if value > THRESHOLD:
        abnormal.append(i + 1)
    else:
        normal.append(i + 1)

print(f"전체 윈도우: {len(scores)}")
print(f"정상 판정: {len(normal)}개")
print(f"이상 판정: {len(abnormal)}개")
print(f"정상 윈도우 번호: {normal}")