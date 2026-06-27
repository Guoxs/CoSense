import random
from typing import List, Dict, Any, Optional


def generate_worker_profiles(
    num_workers: int,
    seed: int = 42,
    worker_ids: Optional[List[str]] = None
) -> List[Dict[str, Any]]:
    """Generate worker profiles with optional custom worker IDs.

    Args:
        num_workers: Number of profiles to generate
        seed: Random seed for reproducibility
        worker_ids: Optional list of worker IDs. If provided, must have length == num_workers.
                    If None, profiles will not have 'worker_id' field (caller will set it).

    Returns:
        List of worker profile dictionaries
    """
    if worker_ids is not None and len(worker_ids) != num_workers:
        raise ValueError(f"worker_ids length ({len(worker_ids)}) must match num_workers ({num_workers})")

    random.seed(seed)

    genders = ["male", "female", "non-binary"]
    economic_levels = ["poor", "low", "middle", "high", "wealthy"]
    hobbies = [
        "jogging", "shopping", "photography", "reading", "cycling",
        "visiting parks", "socializing", "exploring new areas", "volunteering"
    ]

    age_groups = {
        "young": (18, 30),
        "middle_aged": (31, 50),
        "senior": (51, 70)
    }

    geo_preference_templates = {
        "eco_enthusiast": {
            "description": "Prefers green areas, open spaces, and quiet neighborhoods.",
            "preferences": {"vegetation_area": 0.9, "industrial_area": 0.1, "institutional_area": 0.2, "medical_area": 0.2, "residential_area": 0.4, "commercial_area": 0.3},
            "associated_traits": ["young", "middle_aged", "middle", "high"]
        },
        "city_dweller": {
            "description": "Enjoys vibrant urban life in mixed residential and commercial areas.",
            "preferences": {"vegetation_area": 0.4, "industrial_area": 0.2, "institutional_area": 0.3, "medical_area": 0.4, "residential_area": 0.7, "commercial_area": 0.9},
            "associated_traits": ["young", "middle_aged", "middle", "high"]
        },
        "industrial_worker": {
            "description": "Works around industrial zones and is less concerned with greenery.",
            "preferences": {"vegetation_area": 0.2, "industrial_area": 0.9, "institutional_area": 0.4, "medical_area": 0.4, "residential_area": 0.3, "commercial_area": 0.2},
            "associated_traits": ["middle_aged", "low", "middle"]
        },
        "community_helper": {
            "description": "Prefers areas near hospitals, schools, and community facilities.",
            "preferences": {"vegetation_area": 0.3, "industrial_area": 0.3, "institutional_area": 0.4, "medical_area": 0.7, "residential_area": 0.8, "commercial_area": 0.6},
            "associated_traits": ["senior", "middle", "high"]
        },
        "explorer": {
            "description": "Enjoys exploring diverse environments and new routes.",
            "preferences": {"vegetation_area": 0.7, "industrial_area": 0.4, "institutional_area": 0.6, "medical_area": 0.4, "residential_area": 0.4, "commercial_area": 0.5},
            "associated_traits": ["young", "middle_aged", "middle"]
        },
    }

    profiles = []
    for i in range(num_workers):
        gender = random.choice(genders)
        age_group = random.choice(list(age_groups.keys()))
        age = random.randint(*age_groups[age_group])
        econ = random.choice(economic_levels)
        hobby_sample = random.sample(hobbies, k=random.randint(2, 4))

        candidates = [
            k for k, v in geo_preference_templates.items()
            if any(t in v["associated_traits"] for t in [age_group, econ])
        ]
        geo_pref_key = random.choice(candidates)
        geo_pref = geo_preference_templates[geo_pref_key]

        profile = {
            "gender": gender,
            "age": age,
            "age_group": age_group,
            "economic_status": econ,
            "hobbies": hobby_sample,
            "type": geo_pref_key,
            "description": geo_pref["description"],
            "preferences": geo_pref["preferences"],
            "speed": round(random.uniform(0.8, 1.5), 2)
        }

        # Add worker_id only if provided
        if worker_ids is not None:
            profile["worker_id"] = worker_ids[i]

        profiles.append(profile)

    return profiles
