# Input example

`python scripts/download_example.py` fetches the two-person keypoint input already
shown on the public RBI project page. Its origin URL, geometry, and checksum are
in `manifest.json`; it is not an original RGB clip or a synthetic replacement for
an experiment. Dataset/source media retain their original terms.

```bash
python scripts/download_example.py
python -m rbi.infer examples/two-people.mp4 --width 416 --height 256 \
  --max-frames 81 --output outputs/two-people.mp4
```

The explicit frame cap makes this a short setup check. Omit it to use all 145
input frames. The published adapter was trained on NTU; this two-person
qualitative example is an illustration, not a benchmark accuracy measurement.
