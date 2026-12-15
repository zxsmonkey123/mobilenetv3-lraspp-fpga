# AX7021B 分割测量

每次预热 100 帧，循环使用同一组 100 张预缩放 RGB。板端计时始于 DDR 输入就绪，止于掩膜写回。计入末帧排空，排除摄像头、JPEG 解码、缩放、JTAG 传输和测试后的 CRC 与串口输出。三帧可同时在处理，因此完成间隔小于单帧延迟。

| 实板记录 | 帧数 | 墙钟秒数 | FPS | 间隔 P95 ms | 延迟 P95 ms |
|---|---:|---:|---:|---:|---:|
| [1](../evidence/long1/performance.json) | 3,661 | 60.040311 | 60.9757 | 16.407 | 39.599 |
| [2](../evidence/long2/performance.json) | 3,661 | 60.042395 | 60.9736 | 16.407 | 39.601 |
| [3](../evidence/long3/performance.json) | 3,661 | 60.042424 | 60.9736 | 16.407 | 39.601 |
| 合并 | 10,983 | 180.125130 | **60.9743** | **16.407** | **39.600** |

每个 long_latency_us.bin 按小端无符号 32 位整数保存，每帧 12 列。列名见同目录 performance.json 的 telemetry_columns。每次首帧无前一帧，计算间隔时分别跳过。下面从仓库根目录直接复算吞吐及最近秩分位数。

~~~python
import json
from pathlib import Path
from math import ceil
import numpy as np

frames = wall = 0
intervals, delays = [], []
for directory in sorted(Path("evidence").glob("long[123]")):
    row = json.loads((directory / "performance.json").read_text())
    a = np.fromfile(directory / "long_latency_us.bin", "<u4").reshape(-1, 12)
    assert len(a) == row["completed_frames"] == row["submitted_frames"]
    assert np.array_equal(a[:, 0], np.arange(len(a)))
    assert np.array_equal(a[:, 1], a[:, 0] % 100)
    frames += len(a)
    wall += row["wall_us"]
    intervals.extend(a[1:, 3])
    delays.extend(a[:, 2])
print(frames * 1e6 / wall)
for values in intervals, delays:
    print([sorted(values)[ceil(p * len(values)) - 1] / 1000 for p in (.5, .95)])
~~~

end_to_end_ms.json 另含诊断检测头和规划计算。其三次单帧 P95 的平均值为 39.968 ms。检测头用于负载验证，未评估检测精度。四类分割精度来自主机 C 定点引擎对 1,000 张验证图的评估，板端逐字节验收覆盖固定百图。
