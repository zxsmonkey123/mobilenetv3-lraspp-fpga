# Extend the 10K VLTSeg pilot to 66,164 images

Use the checked AutoDL project and run this module in one new output root.
The three modes are separate: precheck, generate, audit. Precheck reads
and decodes remaining JPEGs, checks disk capacity plus a 10 GiB reserve,
writes the frozen plan/metadata, and records SHA-256 for the original pilot.
It does not perform GPU inference. Only generate starts inference.

The original Teacher implementation, YAML and weights are reused, with batch 2,
four workers, FP16 AMP and threshold 0.80. No pilot files are written. New masks
and confidence PNGs are stored in separate directories. The SQLite journal is
committed per batch and records both PNG hashes. A resumed invocation verifies
the saved pairs and only regenerates incomplete or invalid new pairs. Valid
orphan pairs from an interrupted commit are enrolled without rewriting them.
Invalid new files are retained in the new output quarantine rather than removed.

Audit verifies original-pilot SHA-256 again and decodes/checks all 66,164
pairs. The full manifest is emitted only after passing this audit. Its image,
mask and confidence columns are absolute AutoDL paths because the old and new
PNG sets live in different directories. The existing 10K-only trainer is
unchanged. Do not replace its original manifest with this full manifest.

Logs and performance CSV distinguish time spent on active generation from
wall-clock gaps between resumes. Scratch tests on Windows use synthetic
Teacher outputs; the full AutoDL precheck, inference and final audit are
operator-initiated.
