from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class DatasetSpec:
    rel_root: str
    unit: Tuple[str, float]
    auc: List[int]


DATASETS: Dict[str, DatasetSpec] = {
    "scannetpp_2": DatasetSpec("ind_data/scannetpp/2", ("cm", 100.0), [1, 5, 10]),
    "scannetpp_4": DatasetSpec("ind_data/scannetpp/4", ("cm", 100.0), [1, 5, 10]),
    "scannetpp_8": DatasetSpec("ind_data/scannetpp/8", ("cm", 100.0), [1, 5, 10]),
    "scannetpp_16": DatasetSpec("ind_data/scannetpp/16", ("cm", 100.0), [1, 5, 10]),
    "eth3d_2": DatasetSpec("ind_data/eth3d/2", ("cm", 100.0), [1, 5, 10]),
    "eth3d_4": DatasetSpec("ind_data/eth3d/4", ("cm", 100.0), [1, 5, 10]),
    "eth3d_8": DatasetSpec("ind_data/eth3d/8", ("cm", 100.0), [1, 5, 10]),
    "eth3d_16": DatasetSpec("ind_data/eth3d/16", ("cm", 100.0), [1, 5, 10]),
    "eth3d_32": DatasetSpec("ind_data/eth3d/32", ("cm", 100.0), [1, 5, 10]),
    "eth3d_50": DatasetSpec("ind_data/eth3d/50", ("cm", 100.0), [1, 5, 10]),
    "tandt_2": DatasetSpec("ind_data/tandt/2", ("cm", 100.0), [1, 5, 10]),
    "tandt_4": DatasetSpec("ind_data/tandt/4", ("cm", 100.0), [1, 5, 10]),
    "tandt_8": DatasetSpec("ind_data/tandt/8", ("cm", 100.0), [1, 5, 10]),
    "tandt_16": DatasetSpec("ind_data/tandt/16", ("cm", 100.0), [1, 5, 10]),
    "4ddress": DatasetSpec("ood_data/4ddress", ("cm", 100.0), [1, 5, 10]),
    "4ddress_2": DatasetSpec("ood_data/4ddress_2", ("cm", 100.0), [1, 5, 10]),
    "egobody_exo": DatasetSpec("ood_data/egobody_exo", ("cm", 100.0), [1, 5, 10]),
    "mvdvrk": DatasetSpec("ood_data/mvdvrk", ("mm", 100.0), [1, 5, 10]),  # data is already scaled up 10x
    "mvdvrk_2": DatasetSpec("ood_data/mvdvrk_2", ("mm", 100.0), [1, 5, 10]),  # data is already scaled up 10x
    "dexycb_4a": DatasetSpec("ood_data/dexycb_4a", ("cm", 100.0), [1, 5, 10]),
    "dexycb_4b": DatasetSpec("ood_data/dexycb_4b", ("cm", 100.0), [1, 5, 10]),
    "dexycb_4c": DatasetSpec("ood_data/dexycb_4c", ("cm", 100.0), [1, 5, 10]),
    "dexycb_lt2m_4a": DatasetSpec("ood_data/dexycb_lt2m_4a", ("cm", 100.0), [1, 5, 10]),
    "dexycb_lt2m_4b": DatasetSpec("ood_data/dexycb_lt2m_4b", ("cm", 100.0), [1, 5, 10]),
    "dexycb_lt2m_4c": DatasetSpec("ood_data/dexycb_lt2m_4c", ("cm", 100.0), [1, 5, 10]),
    "dexycb_lt2m_8": DatasetSpec("ood_data/dexycb_lt2m_8", ("cm", 100.0), [1, 5, 10]),
}
