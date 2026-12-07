# Bellevue Home — materialize

Walk through an empty house with your hands, then make the home staging materialize around you
in a wave of particles. You stay in the same spot and keep the same view.

**Live demo:** https://paolotosolini.github.io/bellevue-home-materialize/

Two Gaussian-splat scans of the same house, one empty and one professionally staged, were
aligned into one coordinate frame. Because they line up, the viewer can switch between them
from the same viewpoint.

## Controls

Hand gestures, using your webcam with [MediaPipe](https://ai.google.dev/edge/mediapipe) hand
tracking. The video stays on your machine. Keep **both hands** in view to move:

| Gesture | Action |
| --- | --- |
| ✋ ✋ both hands open | walk forward (walls steer you around) |
| ✊ ✋ left fist + right open | turn right |
| ✋ ✊ left open + right fist | turn left |
| ✊ ✊ both fists, or hands down | stand still |
| 👍 hold a thumbs up (½ s) | switch empty ↔ staged |

The loading screen doubles as a short tutorial. Each gesture card ticks off when the camera
recognises it.

Keyboard works too: **↑/W** walk · **←/→** turn · drag to turn · double-click to glide ·
**Space** switch · **R/F** eye height · **H** hand control on/off.

Use a desktop browser with WebGL2 (Chrome recommended). The scans are about 250 MB, so the first
load takes a moment.

## Run locally

```bash
cd viewer
npm install
npm run dev        # http://localhost:5180
```

## How it was made

`align/` (Python) aligns the staged capture to the empty one and prepares the scans:

1. **Level both scans:** RANSAC finds the floor and ceiling planes to get the up vector.
2. **Find the rotation and offset:** an FFT search over 2D wall maps gives the yaw (about 92°)
   and the horizontal offset, and a height cross-correlation gives the vertical offset.
3. **Refine:** multi-scale point-to-plane ICP with a robust kernel. The fitted scale comes out
   at 0.9997, so scale is fixed at 1.
4. **Check:** median wall offset 0.34 cm, floor/ceiling offset 0.37 cm, floor normal within
   0.06°.
5. **Prepare for the web:** crop both scans to the house, write them as
   [SPZ](https://github.com/nianticlabs/spz) with our own encoder, and slim the staged scan to
   its 6M most visible splats (`slim_scans.py`).
6. **Bake the level of detail:** `viewer/bake-lod.html` builds Spark's LoD tree once and saves
   it inside the SPZ files, so visitors' browsers don't spend ~10 s building it at load. Each
   baked file is cut into parts under GitHub's 100 MB limit, and the viewer streams them back
   together (see the comment at the top of that file for the steps).

`viewer/make_scene.py` builds `scene.json`, which holds:

- the leveling rotation;
- the floor height;
- a 5 cm walkable map: walls and window sills; floor counts as indoor where it has a ceiling
  overhead and sits at main-floor height;
- the start pose.

The viewer is [three.js](https://threejs.org) + [Spark](https://sparkjs.dev) (World Labs),
with level-of-detail rendering. The materialize wave is a Spark `dyno` shader modifier: one
sphere grows from in front of you; inside it the incoming scan settles into place, and the
outgoing scan's splats break into glowing motes behind the front.

Python scripts need `align/requirements.txt` (see `align/setup_env.sh`). The original captures
are not included in this repository.

## Credits

- [Spark](https://github.com/sparkjsdev/spark) Gaussian splat renderer, [three.js](https://threejs.org)
- [MediaPipe Tasks Vision](https://ai.google.dev/edge/mediapipe) hand landmarker (model:
  `viewer/public/models/hand_landmarker.task`, Apache 2.0, © Google)
- Built with [Claude Code](https://claude.com/claude-code)

## License

[MIT](LICENSE), including the house scans in `viewer/public/scans/`. The MediaPipe hand
landmarker model is Google's, under Apache 2.0 (see [NOTICE](NOTICE)).
