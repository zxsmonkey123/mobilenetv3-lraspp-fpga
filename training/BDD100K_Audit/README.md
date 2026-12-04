# BDD100K remote audit

Run from Windows PowerShell 5.1 or newer with Windows OpenSSH Client installed
(ssh.exe and scp.exe). The server needs bash, base64, Python 3.11+ (for
`hashlib.file_digest`), Pillow and NumPy 2+ with `bitwise_count`. Use an existing
SSH key when available. Otherwise respond to OpenSSH's interactive authentication
prompts. The script never takes a password argument.

For local execution on Linux/WSL2 without SSH, edit `audit_config.local.json` and run:

    mkdir -p ../runs/bdd100k_audit
    python audit_bdd100k_full.py audit_config.local.json

From this directory run the command below with your SSH connection values.

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\run_audit.ps1 -AutoDLHost '<host>' -SSHPort 22 -SSHUser root

Dataset paths in audit_config.json are Linux paths. Override them at launch with
-Images10K, -Images100K and -SegMaps. SegMaps accepts either the segmentation
directory or its labels folder. -RemoteProject sets the parent of the default
audit work directory. -RemoteWorkDir overrides the whole work directory.
-RemotePython selects the existing interpreter. -LocalOutput, -Workers,
-PHashThreshold and -NoCache override the local output, hashing worker count,
distance threshold and persistent remote hash cache settings.

The Windows script uploads only the Python source and effective configuration.
It checks exit statuses and retrieves the reports after successful execution.
Each invocation creates a new run directory and log. To repeat after a failure,
check the last step and log and rerun. Prior run directories remain available.

Reports include images.csv (all 100K image paths and matching mask splits),
summary.json, report.md, and phash_nearest.csv. Mask IDs are matched after
removing the _train_id suffix. pHash compares unmatched 100K train images
against labeled 10K train and val images, recording the nearest candidate in
each reference split when the Hamming distance passes the threshold. It is a
review signal and never deletes or reassigns images. Unreadable images are
recorded in summary.json. Enabled cache entries are validated by path, size
and modification time. Images and masks are read directly on AutoDL.

Use -SmokeSamples 32 -Workers 4 -NoCache for a smoke run. Exact filename counts cover the full dataset. The limit applies separately to the pHash query, train reference and val reference groups.
