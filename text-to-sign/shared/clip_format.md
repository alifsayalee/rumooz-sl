# PSL avatar clip format (version 1)

The contract between the **backend** (writes clips) and the **frontend player** (plays them).
Change it only together with `frontend/src/player/types.ts` and `backend/pipeline/retarget.py`,
and bump `version` when you do.

One clip = one sign (one dictionary video, one repetition), stored as JSON:
`data/clips/<category-folder>/<video-name>.json`, e.g. `101-english-alphabet/134-a_v1.json`.

```jsonc
{
  "format": "psl-avatar-clip",
  "version": 1,
  "id": "134-a_v1",              // source video name
  "gloss": "a",                  // dictionary key used for lookup
  "english": "A", "urdu": "اے", "roman_urdu": "A",
  "category": "English Alphabet",
  "variant": 1,                  // sign variant number from the dictionary (1, 2, ...)
  "handshape": "A",              // FESF tag of the dominant handshape (may be null)
  "source_video": "https://...mp4",
  "source_range_s": [1.16, 3.88],// part of the source video this clip covers (seconds)

  "fps": 30,
  "frames": 82,
  "active": [18, 65],            // frames where the sign itself happens;
                                 // before/after it the hands travel from/to rest

  "tracks": {                    // bone -> quaternions, 4 numbers per frame: x, y, z, w
    "rightUpperArm": [0.01, -0.62, 0.11, 0.77,  0.01, -0.61, 0.12, 0.77, ...],
    "rightIndexProximal": [...],
    ...
  },
  "expressions": {               // VRM expression -> weight per frame (0..1); may be empty
    "aa": [0.0, 0.02, ...],
    "surprised": [...]
  },
  "quality": { "reps_found": 2, "hand_coverage": 1.0 }
}
```

## Rotation convention

* Bone names are **VRM humanoid bone names** (`leftUpperArm`, `rightIndexIntermediate`, …).
* Rotations are **local rotations of three-vrm's normalized bones**: in the avatar's rest pose
  (T-pose) every bone has identity rotation, and the axes are the model axes
  (+X = character's left, +Y = up, +Z = character's front).
  Because of this, any VRM avatar can play any clip.
* A bone that is **missing from `tracks` stays at rest** (identity) for the whole clip.
* Consecutive quaternions have consistent sign, so linear interpolation / slerp between
  frames is safe.

## Bones currently written

`spine, chest, upperChest, neck, head`,
`left/right UpperArm, LowerArm, Hand`,
`left/right Thumb(Metacarpal, Proximal, Distal)`,
`left/right Index/Middle/Ring/Little(Proximal, Intermediate, Distal)`.

Not animated yet: hips, legs, shoulders (clavicles), eyes.

## Index file

`data/clips/clips_index.json` maps each gloss to its available clips:

```json
{ "a": [ { "file": "101-english-alphabet/134-a_v1.json", "english": "A", "urdu": "اے",
          "category": "English Alphabet", "variant": 1, "frames": 82,
          "quality": { "reps_found": 2, "hand_coverage": 1.0 } } ] }
```
