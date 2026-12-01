"""Stage-4 training sources and their published sample counts (Table B2)."""
import random


# Loader, prepared directory, training index, number of samples.
SOURCES = (
    ("Co3d", "co3d", "selected_seqs_train.json", 11445),
    ("ARKitScenes", "arkitscenes", "Training/all_metadata.npz", 21656),
    ("ScanNetpp", "scannetpp", "all_metadata.npz", 18122),
    ("BlendedMVS", "blendedmvs", "blendedmvs_pairs.npy", 27324),
    ("Habitat", "habitat", "Habitat_100000_scenes_train.txt", 16959),
    ("MegaDepth", "megadepth", "megadepth_pairs.npz", 27267),
    ("StaticThings3D", "staticthings3d", "staticthings_pairs.npy", 9089),
    ("WildRGBD", "wildrgbd", "selected_seqs_train.json", 9091),
    ("Waymo", "waymo_open_dataset_v_1_4_2", "waymo_pairs.npz", 17719),
    ("VirtualKitti2", "virtualkitti2", "virtualkitti2_pairs.npz", 464),
    ("OmniWorldGame", "omniworld_game_full_mf32_zfar72", "omniworld_game_train.npz", 20480),
)


def final_mix_expression(prepared):
    terms = []
    for name, directory, metadata, count in SOURCES:
        root = (prepared / directory).resolve()
        if not (root / metadata).is_file():
            if name == "OmniWorldGame":
                raise ValueError(f"Missing {root / metadata}; prepare the per-UID training split as described in "
                                 "scripts/precompute/OMNIWORLD_GAME.md")
            raise ValueError(f"{name}: missing prepared training metadata {root / metadata}")
        fields = ["100000"] if name == "Habitat" else []
        fields += [f"ROOT={str(root)!r}"]
        if name == "OmniWorldGame":
            fields.append(f"metadata_filename={metadata!r}")
        if name != "StaticThings3D":
            fields.append("split='train'")
        views = [3, 4, 5] if name == "Habitat" else [3, 4, 5, 6]
        fields += ["resolution=[(512,384),(512,336),(512,288),(512,240),(512,160)]",
                   f"num_views={views!r}", "n_corres=8192", "nneg=0.5",
                   "aug_crop='auto'", "transform=ColorJitter"]
        if name == "WildRGBD":
            fields.append("mask_bg='rand'")
        terms.append(f"{count} @ {name}({', '.join(fields)})")
    return " + ".join(terms)


def final_mix_indices(native_sampler, resolution_views, seed):
    """Keep every source index and every native batch shape, including six-view batches."""
    draw = list(native_sampler)
    start = 0
    for name, _, _, count in SOURCES:
        if name == "Habitat":
            break
        start += count
    stop = start + count
    # Without a swap, CatDataset redirects unsupported six-view Habitat slots to another source.
    misplaced = [i for i, (idx, f) in enumerate(draw) if start <= idx < stop and resolution_views[f][1] == 6]
    donors = [i for i, (idx, f) in enumerate(draw) if not start <= idx < stop and resolution_views[f][1] < 6]
    for i, j in zip(misplaced, random.Random(seed).sample(donors, len(misplaced))):
        a, fa = draw[i]
        b, fb = draw[j]
        draw[i], draw[j] = (b, fa), (a, fb)
    return draw


def check_final_counts(actual):
    # Three loaders use display names that differ from their class names in saved samples.
    labels = {"Co3d": "Co3d_v2", "ARKitScenes": "arkitscenes", "ScanNetpp": "ScanNet++"}
    expected = {labels.get(name, name): count for name, _, _, count in SOURCES}
    if actual != expected:
        raise ValueError(f"Final mixture differs from Table B2: expected {expected}, wrote {actual}")
