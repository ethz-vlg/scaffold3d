import warnings

warnings.filterwarnings(
    "ignore",
    message=r"`torch\.cuda\.amp\.custom_fwd\(args\.\.\.\)` is deprecated\..*",
    category=FutureWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"`torch\.cuda\.amp\.custom_bwd\(args\.\.\.\)` is deprecated\..*",
    category=FutureWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"xformers\.components is deprecated.*",
    category=FutureWarning,
)

import dust3r.training
import mast3r.datasets as mast3r_datasets
from mast3r.losses import ConfMatchingLoss, MatchingLoss, APLoss, Regr3D, Regr3D_NormGTOnly, InfoNCE, \
    Regr3D_ScaleShiftInv, Regr3D_SfmScaleAnchored, PinholeIntrinsicsSelfConsistencyLoss, \
    PinholeIntrinsicsCrossViewConsistencyLoss, MatchedPoint3DConsistencyLoss
from mast3r.model import *

dust3r.training.AsymmetricMASt3R = AsymmetricMASt3R
dust3r.training.AsymmetricMASt3RWithPointsInput = AsymmetricMASt3RWithPointsInputV1
dust3r.training.AsymmetricMASt3RWithPointsInputV1 = AsymmetricMASt3RWithPointsInputV1
dust3r.training.AsymmetricMASt3RWithPointsInputV2 = AsymmetricMASt3RWithPointsInputV2
dust3r.training.AsymmetricMASt3RWithPointsInputV3 = AsymmetricMASt3RWithPointsInputV3
dust3r.training.AsymmetricMASt3RWithPointsInputV4 = AsymmetricMASt3RWithPointsInputV4
dust3r.training.AsymmetricMASt3RWithPointsInputV5 = AsymmetricMASt3RWithPointsInputV5
dust3r.training.AsymmetricMASt3RWithPointsInputV6 = AsymmetricMASt3RWithPointsInputV6
dust3r.training.Pow3RTrainingAdapter = Pow3RTrainingAdapter
dust3r.training.Regr3D = Regr3D
dust3r.training.Regr3D_NormGTOnly = Regr3D_NormGTOnly
dust3r.training.Regr3D_ScaleShiftInv = Regr3D_ScaleShiftInv
dust3r.training.Regr3D_SfmScaleAnchored = Regr3D_SfmScaleAnchored
dust3r.training.MatchingLoss = MatchingLoss
dust3r.training.ConfMatchingLoss = ConfMatchingLoss
dust3r.training.InfoNCE = InfoNCE
dust3r.training.APLoss = APLoss
dust3r.training.PinholeIntrinsicsSelfConsistencyLoss = PinholeIntrinsicsSelfConsistencyLoss
dust3r.training.PinholeIntrinsicsCrossViewConsistencyLoss = PinholeIntrinsicsCrossViewConsistencyLoss
dust3r.training.MatchedPoint3DConsistencyLoss = MatchedPoint3DConsistencyLoss

import os, glob
import dust3r.datasets

for _name in dir(mast3r_datasets):
    if _name.startswith("_"):
        continue
    _value = getattr(mast3r_datasets, _name)
    if isinstance(_value, type):
        setattr(dust3r.datasets, _name, _value)

from dust3r.training import get_args_parser as dust3r_get_args_parser  # noqa
from dust3r.training import train  # noqa
import resource

HORSE = """               .,,.
             ,;;*;;;;,
            .-'``;-');;.
           /'  .-.  /*;;
         .'    \\d    \\;;               .;;;,
        / o      `    \\;    ,__.     ,;*;;;*;,
        \\__, _.__,'   \\_.-') __)--.;;;;;*;;;;,
         `""`;;;\\       /-')_) __)  `\' ';;;;;;
            ;*;;;        -') `)_)  |\\ |  ;;;;*;
            ;;;;|        `---`    O | | ;;*;;;
            *;*;\\|                 O  / ;;;;;*
           ;;;;;/|    .-------\\      / ;*;;;;;
          ;;;*;/ \\    |        '.   (`. ;;;*;;;
          ;nan;'. ;   |          )   \\ | ;;;;;;
          ,injo;\\/   |.        /   /` | ';;;*;
           ;;;**;/    |/       /   /__/   ';;;
           '*;;;/     |       /    |      ;*;
                `""""`        `""""`     ;'"""


def nice_print(msg, last=False):
    """
    Print a message in a nice format.
    Parameters
    ----------
    msg : str
        The message to be printed
    last : bool, optional
        Whether to print a blank line at the end, by default False
    Returns
    -------
    None
    """
    print()
    print("\033[0;35m" + msg + "\033[0m")
    if last:
        print()


def get_args_parser():
    parser = dust3r_get_args_parser()
    # change defaults
    parser.prog = 'MASt3R training'
    parser.set_defaults(model="AsymmetricMASt3R(patch_embed_cls='ManyAR_PatchEmbed')")
    return parser


if __name__ == '__main__':
    nice_print("MASt3R Training")
    print(HORSE)

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    print("soft:", soft, "hard:", hard)
    target = min(65536, hard)
    if soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    print("new soft:", soft, "hard:", hard)

    pid = os.getpid()
    print("pid", pid)
    print("open_fds", len(glob.glob(f"/proc/{pid}/fd/*")))
    print()

    args = get_args_parser()
    args = args.parse_args()
    train(args)
