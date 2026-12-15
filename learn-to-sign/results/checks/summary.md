# "Did they sign" checks on real and made-up clips (13 Dec 2026)

Made with `python -m evaluation.check_clips` (points with the training MediaPipe settings, then
`scorer/checks.py`). One row per clip in `checks.csv`.

| Clips | Passed the checks | Stopped because |
|---|---|---|
| 788 HFAD reference videos (real signs, one signer, studio) | 788 (100 %) | none |
| 20 of them re-encoded as webm (the browser's format) | 20 (100 %) | none |
| 30 made-up "standing still" clips (first frame of an HFAD video held for 2 s) | 0 | no hands found: 30 |
| 30 made-up "hands up, frozen" clips (middle frame of an HFAD video held for 2 s) | 0 | no movement: 29, never at rest: 1 |

What this shows: the checks do not block real signing in clean recordings, accept the browser's format, and
stop clips where nothing moves. What it does not show: how they do on learners at home (other cameras, light,
framing) and on real non-signs such as scratching or waving. The HFAD clips also start and end at rest, and the
cut rule was made on clips like them. Those are measured with test recording sessions (learn-to-sign/README.md).

Made-up clips: `ffmpeg -i <hfad video> -vf "select=eq(n\,K),loop=50:1:0,setpts=N/25/TB" -frames:v 50 -r 25`
with K = 0 (standing still) or the middle frame (hands up); webm: `ffmpeg -i <hfad video> -c:v libvpx -b:v 1M -an`.
30 videos chosen with Python `random.seed(7)`.
