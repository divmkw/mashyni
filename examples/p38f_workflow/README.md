# Native Phase 3.8F character-to-shot workflow

This reference uses one authorized synthetic three-view calibrated fixture, native character fitting, topology, map baking, groom recipe construction, native rig authoring and validation, a linked native baked-normal scene export, a declarative native-character timeline and native CPU path tracing. It neither reconstructs a real person's photographs nor promises Blender parity.

Create a fresh approved workspace; copy these three files there (do not overwrite any original files):
- examples/p38b_character/calibrated_synthetic_spec.json
- examples/p38f_workflow/character_shot.timeline.json
- examples/p38f_workflow/character_to_shot.workflow.json

Use the existing native engine:
    meshyni capabilities
    meshyni workflow plan WORKSPACE character_to_shot.workflow.json @stdout --allow-write --allow-render
    meshyni workflow execute WORKSPACE character_to_shot.workflow.json character_run --allow-write --allow-render --max-stages=5
    meshyni workflow inspect WORKSPACE character_run
    meshyni workflow execute WORKSPACE @resume character_run --resume --allow-write --allow-render
    meshyni workflow inspect WORKSPACE character_run

ied to moving frames. The short 160x120 preview and three-frame 128x96 CPU-quality path-traced clip are bounded correctness smokes, not production resolutions. Use the separate native shot scheduler to resume longer bounded ranges in chunks; no MP4/audio export in this phase.
The native clip includes small authored head, eye, shoulder and elbow FK changes. The verification evaluates two editable scene frames and compares actual skin and scalp vertices independently of camera changes; the path-traced frames additionally validate the rendering path. These are bounded authored-pose checks, not a blanket collision guarantee.
