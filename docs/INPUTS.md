# Input contracts

## Feature manifest

`format` must be `skillcir.features.v1`; `encoder` identifies the shared embedding space. `provenance` is `user_features` (default), `synthetic_demo`, or `open_clip`. The gallery has unique nonempty `ids` and one feature row per ID. Each query has a unique ID, a `features` object with a required `target` vector and optional `instruction`, `reference`, `remove` vectors, and optional `active_skills` / `exclude_ids` / `relevant_ids` lists.

Vectors must be nonempty, finite, nonzero and share dimensionality. The core normalizes them; stored input magnitude does not become an implicit skill weight. EntityNeg takes one removal embedding per query.

TextSkill is always included; omitted `active_skills` means TextSkill only. Available optional names are InstSkill, RefSkill, EntityNeg. Duplicate or unknown names fail. Unknown excluded IDs fail; excluding all candidates returns an empty ranking. `top_k` must be positive and is capped to the available candidates.

`relevant_ids` are consulted only when `--evaluate` is requested. Every relevant ID must occur in the gallery and must not be excluded.

## Image manifest

Use `format: skillcir.images.v1`. `gallery` is a list of `{id, path}` records. Paths are resolved relative to the manifest directory. Every query needs `id` and `target_description`; active InstSkill needs `instruction`, active RefSkill needs `reference_image`, and active EntityNeg needs one `removal_phrase`. The same active-skill/exclusion/evaluation fields apply.

All images and text are encoded by the same OpenCLIP model. A local checkpoint is reported in the results as a short path digest.

The skill plan (target description, active skills, removal phrase) is supplied in the manifest, for example from an MLLM prompted with `examples/planner_prompt.txt`. Results contain candidate/query IDs and per-skill score traces.
