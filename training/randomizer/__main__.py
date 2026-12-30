"""python -m randomizer --profile igfx/profile.toml <step>"""

import argparse

from .profile import Profile


def main() -> None:
    a = argparse.ArgumentParser(prog="randomizer", description="Trains a preset randomizer for a synth.")
    a.add_argument("--profile", default="igfx/profile.toml")
    a.add_argument("--workers", type=int, default=0, help="harness processes, by default one per core up to 11")
    s = a.add_subparsers(dest="step", required=True)
    s.add_parser("check", help="test the harness, the parameter list and the profile")
    x = s.add_parser("search", help="find different good sounds; run again to go on")
    x.add_argument("--seconds", type=float, default=3600)
    x.add_argument("--seed", type=int, default=0)
    x.add_argument("--batch", type=int, default=1800)
    x = s.add_parser("breed", help="climb towards the checks of one category that search hardly meets")
    x.add_argument("category")
    x.add_argument("--seconds", type=float, default=120)
    x.add_argument("--seed", type=int, default=0)
    x.add_argument("--batch", type=int, default=1800)
    s.add_parser("bank", help="choose and prove the sounds to learn")
    x = s.add_parser("train", help="teach them to a network")
    x.add_argument("name")
    x.add_argument("--steps", type=int, default=0)
    x = s.add_parser("refine", help="swap the sounds that break and train on")
    x.add_argument("old")
    x.add_argument("name")
    x.add_argument("--steps", type=int, default=0)
    x = s.add_parser("evaluate", help="compare models on the same draws")
    x.add_argument("names", nargs="+")
    x.add_argument("--each", type=int, default=192)
    x = s.add_parser("install", help="copy a model to the plugin and print its Rust constants")
    x.add_argument("name")
    o = a.parse_args()
    p = Profile(o.profile)
    if o.step == "check":
        from . import check

        check.run(p)
    elif o.step == "search":
        from . import search

        search.run(p, o.seconds, o.seed, o.batch, o.workers)
    elif o.step == "breed":
        from . import breed

        breed.run(p, o.category, o.seconds, o.seed, o.batch, o.workers)
    elif o.step == "bank":
        from . import bank

        bank.run(p, workers=o.workers)
    elif o.step == "train":
        from . import train

        train.run(p, o.name, o.steps)
    elif o.step == "refine":
        from . import train

        train.refine(p, o.old, o.name, o.steps, o.workers)
    elif o.step == "evaluate":
        from . import evaluate

        evaluate.run(p, o.names, o.each, o.workers)
    else:
        from . import evaluate

        evaluate.install(p, o.name)


if __name__ == "__main__":
    main()
