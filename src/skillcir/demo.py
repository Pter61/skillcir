"""Hand-constructed vectors for arithmetic/routing demonstration, not CLIP."""


def demo_manifest():
    # Three illustrative coordinates: subject, requested appearance, removed object.
    # Candidate vectors deliberately expose why a negative channel can change rank.
    return {
        "format": "skillcir.features.v1",
        "encoder": "synthetic-three-coordinate-demo",
        "provenance": "synthetic_demo",
        "gallery": {
            "ids": ["green_ray", "ray_with_shells", "blue_ray", "shells"],
            "features": [[0.8, 0.6, 0.0], [1.0, 0.0, 0.7],
                         [0.9, -0.5, 0.0], [0.2, 0.0, 1.0]],
        },
        "queries": [
            {
                "id": "remove_shells_keep_subject",
                "features": {"target": [1.0, 0.0, 0.0],
                             "reference": [1.0, 0.0, 0.7],
                             "remove": [0.0, 0.0, 1.0]},
                "active_skills": ["TextSkill", "RefSkill", "EntityNeg"],
                "relevant_ids": ["green_ray", "blue_ray"],
            },
            {
                "id": "emphasize_appearance",
                "features": {"target": [0.2, 1.0, 0.0],
                             "instruction": [0.0, 1.0, 0.0]},
                "active_skills": ["TextSkill", "InstSkill"],
                "relevant_ids": ["green_ray"],
            },
        ],
    }
