# v1.8 验收记录

| 项目 | 记录 |
|---|---|
| 发布与原始实测产物 | [发布清单](manifest.json) · [原实测清单](board_tested_manifest.json) |
| 持续吞吐与同板对照 | [v1.8](long/performance.json) · [首层读入与组窗重叠](stem_read_overlap_long/performance.json) · [v1.7 前测](v1.7_before/performance.json) · [v1.7 后测](v1.7_after/performance.json) |
| 逐字节一致性 | [首图](smoke/performance.json) · [批测一](batch_01/performance.json) · [批测二](batch_02/performance.json) |
| 驻留换模与回退 | [驻留首图](resident_smoke/performance.json) · [换入扰动模型](reload_perturbed/performance.json) · [恢复冻结模型](reload_frozen/performance.json) · [回退首图](rollback_smoke/performance.json) |
| 原实测时序与资源 | [独立签核](signoff_pass.txt) · [时序报告](final_timing.rpt) · [资源报告](final_utilization.rpt) · [布线报告](final_route_status.rpt) |
| 独立重建与首层仿真 | [重建签核](rebuild_signoff.txt) · [归档构建哈希](rebuild_artifacts.json) · [仿真输入哈希](rebuild_cosim_inputs.json) · [首层 C/RTL 报告](stem_cosim.rpt) |

原始测量记录保留测试时的包标识。发布包与原实测包的 bitstream、HDF、DDR 程序和权重哈希一致。发布 ELF 移除了含本机路径的调试节。原实测 ELF 的入口地址、装载段布局和装载内容哈希保持一致。 [ELF 装载段校验](firmware_load_equivalence.json)重建哈希记录对应当时的构建目录与源文件字节。公开时序报告的主机名和本机路径已脱敏。
