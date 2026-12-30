# Decoder regression inputs

Default tests require no recordings or network access. The D-STAR generator
in `tests/benchmark_dstar.py` builds 50 seconds of synthetic frames in memory.
The input digest in `tests/regression_baseline.json` detects changes to the
generator or frame packing. PCM and metadata digests are exact. Only the
floating-point RMS comparison allows rounding differences.

To review an intentional baseline change, generate a separate file and inspect
the differences before updating the checked-in values.

```sh
PYTHONPATH=src python tests/generate_regression_digests.py --output /tmp/pymbelib-baseline.json
diff -u tests/regression_baseline.json /tmp/pymbelib-baseline.json
```

Run the optional checks below explicitly with `python -m pytest tests/check_recordings.py`.
Missing captures are skipped.

## Optional DMR and P25 recordings

The following external recordings are for local benchmarking only. They are
excluded from version control and are never downloaded by the test suite.
The two gateway projects include GPLv2 license files. The DSD sample repository
has no license file at the revision below.

| Source | Upstream files | Local directory |
| --- | --- | --- |
| [DMRGateway](https://github.com/g4klx/DMRGateway/tree/45135141068e2f3581806c5c1600237841daa93e/Audio) | `Audio/*.ambe` (11 announcement sets) | `.recordings/dmr/` |
| [P25Clients](https://github.com/g4klx/P25Clients/tree/b7f7ff6996b052fa398590bcbe7ee8fbc69f3e0a/P25Gateway/Audio) | `P25Gateway/Audio/*.imbe` (10 announcement sets) | `.recordings/p25/` |
| [dsd-samples](https://github.com/szechyjs/dsd-samples/tree/33170291d7d5185c73e06c3eb440513791c237b1/dmr) | `dmr/*_48000.raw` (two discriminator captures) | `.recordings/radio/` |

Run from the checkout with the package installed or `PYTHONPATH=src`.

```sh
python tests/benchmark_recordings.py .recordings/dmr/*.ambe .recordings/p25/*.imbe .recordings/radio/*.raw
```

The benchmark resets the decoder per file with seed 52. It times decoding
to float samples, excluding file I/O, demodulation, unpacking and validation.
Compare the printed SHA-256 digests on the same platform to check the exact
float samples and decoder metadata. Floating-point math can vary across platforms.

DMRGateway uses headerless 9-byte interleaved AMBE+2 frames. Each decoded
payload is re-encoded and checked against the input. P25Gateway supplies
11-byte MSB-first IMBE payloads without channel coding, so its timings exclude
P25 FEC. The gateways share announcement material across formats.

The raw input path accepts only the two pinned DSD files. It estimates symbol
timing and decision thresholds from mobile-station sync at 4,800 symbols/s,
then extracts up to six same-slot voice bursts per sync. The extracted frames
include any slicing errors. They provide no reference transcript, known clean
bits or calibrated soft decisions. Use these files for replay comparisons, not
for estimating a receiver's bit error rate.

## DMR reception failures

[SDRTrunk issue 1746](https://github.com/DSheirer/sdrtrunk/issues/1746)
contains real simplex receiver failures. Keep the original archives local in
`.recordings/reception/`. The script verifies their SHA-256 hashes before reading.

- [recordings.zip](https://github.com/DSheirer/sdrtrunk/files/13401662/recordings.zip) contains three receiver bitstreams.
- [new-recordings-inc-baseband.zip](https://github.com/DSheirer/sdrtrunk/files/13538108/new-recordings-inc-baseband.zip) includes a simultaneous 50 kHz I/Q recording.

```sh
PYTHONPATH=src python tests/benchmark_reception.py .recordings/reception/*.zip
```

Only complete A bursts with at most six differences from the 48-bit mobile
voice sync word are included. Each burst has three 72-bit frames. Missed syncs
and intervening B–F bursts are excluded. The three unpaired bitstreams can
include false detections. Decoder corrections count changes to protected data
bits and do not measure how many bits the transmitter sent incorrectly.

For the paired capture the script slices the original I/Q independently at
4,800 symbols/s and checks all 17 reference A bursts for exact sync and a
bit-exact FEC round trip. It matches receiver bursts by timing and requires
each to be the unique closest reference. Ten A bursts match, with 491 of
2,160 payload bits differing. Clock slips and demodulation errors contribute
to this disagreement. The reference is another demodulation of the same
recording. Neither transmitted ground truth nor calibrated SNR is available.
Use these as receiver failure cases, not as measured low-SNR channel BER.
