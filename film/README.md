# Two pixels

[Watch the announcement](https://raw.githubusercontent.com/subtleGradient/bloodweave/main/film/bloodweave.mp4)
· 32 s · 1080p60 · H.264 with stereo AAC

One ticket screams about a logo. Another quietly mentions that every card
has been charged twice. Rank by panic, then rank by harm. Watch the red
and green faces trade places.

The five tickets are fictional. The rankings come from the `alarm` and
`impact` CUDA runs in [runs.js](../demos/runs.js). The film shortens the
ticket text and prompts for readability. The terminal animates the
[policy example](../README.md#run) and shows one field of the result.
The timing is editorial; see [measurements](../RESULTS.md) for actual runtime.

## Production notes

Kit Langton has used several code-driven approaches:

- The [Scrawl demo](https://github.com/kitlangton/scrawl/blob/bd41a280ed976e413ad04a40c147a66248aae682/video/src/lib.rs)
  uses Rust and FFrames to draw a dark interface at 1080p60. Five scenes
  walk through one task, with a separate audio track.
- [Psychopomp's intro](https://github.com/kitlangton/psychopomp/blob/9aaf4a60c7c5dc9519136e4e245c21a18f01c6b1/scenes/psychopomp-intro/README.md)
  gives an orb the lead role, blows it up and rewinds the action.
  Its narration pipeline can retime the pictures when spoken words change.
- [OpenCode Bloom](https://github.com/kitlangton/opencode-bloom#sound)
  turns actual session events into both animation and notes.
  [Bloodshot](https://github.com/anomalyco/bloodshot/tree/v0.1.1)
  brings deterministic frames, animation, sound and verification into Blood.

For this film, each ticket keeps its own face and color when it changes
rank or becomes a node in the graph. The five colors reappear in the
woven mark. The [picture](weave.blood.inc) and [original score](score.blood.inc)
share a 120 BPM clock. The story works with sound off. There is no voice-over
or borrowed footage. This is an independent Bloodweave production.

## Rebuild

The film was rendered on Apple silicon with Bloodshot v0.1.1. Its setup
installs Blood 0.0.23 in the studio checkout. Bloodweave itself uses 0.0.26,
so the two source fragments use `.blood.inc` to keep them out of that build.
See [Bloodshot prerequisites](https://github.com/anomalyco/bloodshot/blob/v0.1.1/docs/setup.md).
From the Bloodweave root, with Git, Node, FFmpeg and FFprobe available:

```sh
mkdir -p build
git clone --depth 1 --branch v0.1.1 https://github.com/anomalyco/bloodshot build/studio
cat film/weave.blood.inc film/score.blood.inc > build/studio/src/examples/flagship/weave.blood
(
  set -e
  cd build/studio
  ./scripts/bloodshot setup
  ./scripts/bloodshot verify weave
  ./target/weave --stills target/proof --at f140,f290,f556,f739,f1210,f1630,f1888
  ./target/weave -o target/weave.mp4 --preset master
)
ffmpeg -i build/studio/target/weave.mp4 -c copy -map_metadata -1 \
  -metadata title='Bloodweave — Two pixels' -metadata artist='subtleGradient' \
  -metadata copyright='CC BY-NC 4.0 · Weave-8B by Khaled Eltokhy' \
  -metadata comment='https://github.com/subtleGradient/bloodweave · Animated in Bloodshot' \
  -movflags +faststart build/bloodweave.mp4
node film/check.mjs build/bloodweave.mp4
```

The check compares the film's positions with the recorded rankings, checks
the stream formats and duration, and decodes the whole file. No weights
are required. [License and credits](../README.md#license-and-attribution).
