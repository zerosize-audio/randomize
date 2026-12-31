# randomize

The preset randomizer shared by the Zerosize Audio synths. A click on **RANDOM** makes a new sound of the chosen type: a kick, a bass, a pad or one of 13 others. A network of up to 4 MB in the plugin makes it in under 2 ms, offline.

Every synth needs a model of its own, because the network only knows the parameters and the engine it was trained on. Everything else is the same for all of them and is in this repository. The plugin's code and the training are together because they have to do exactly the same: a change to one can need a change to the other.

| Folder | What it is |
|---|---|
| `src/` | The Rust crate `zerosize-randomize` for the plugin |
| `training/` | The Python package `randomizer`, which finds the sounds and trains the network |
| `example/` | A small synth connected to both, to copy from and to test with |

## In a plugin

```toml
[dependencies]
zerosize-randomize = { git = "https://github.com/zerosize-audio/randomize.git", branch = "main", features = ["ui"] }

[dev-dependencies]
zerosize-randomize = { git = "https://github.com/zerosize-audio/randomize.git", branch = "main", features = ["dev"] }
```

Without features the crate has no dependencies.

- `ui` has the controls for `zerosize-ui` and egui 0.37 (Rust 1.95): **AMOUNT**, **RANDOM**, **UNDO**, **TYPE** and **SCOPE**.
- `dev` has `harness`, which plays patches for the training, and `checks`, which are the tests of a trained model: hard kicks with nothing under them, deep basses, everything in tune, and fast enough.

A synth brings:

1. its parameter list, with functions that read the values from a patch and write them back (`example/src/igfx_map.rs`);
2. its trained model and an `IgfxSynth`, which has the tuning and the synth's own limits (`example/src/igfx.rs`);
3. a harness that plays a patch on the real engine (`example/examples/igfx_harness.rs`);
4. the tests (`example/tests/`).

[eight-rs](https://github.com/zerosize-audio/eight-rs) is a complete plugin that uses all of it.

A plugin keeps the version in its `Cargo.lock` until you run `cargo update -p zerosize-randomize`.

## Training

You need Python 3.11 or later with the packages in `training/pyproject.toml`. The first search downloads the CLAP audio model, about 600 MB.

Run the steps from the synth's repository, with this one next to it:

```sh
export PYTHONPATH=../randomize/training
python -m randomizer check                    # the harness, the parameter list and the profile
python -m randomizer search --seconds 3600    # find good sounds, again and again
python -m randomizer breed kick --seconds 120 # more of a type that has few
python -m randomizer bank                     # the best 128 of each type
python -m randomizer train m1
python -m randomizer refine m1 m2
python -m randomizer evaluate m1 m2
python -m randomizer install m2               # the model file, and the constants for igfx_map.rs
```

What is special about a synth is in its `igfx/profile.toml`. The training data goes to `.igfx-factory/`. Keep that out of git.

## Tests

```sh
cargo test --all-features
example/run.sh /tmp/example-synth python3
```

The second one takes a copy of the example synth through the whole training, small, in a few minutes. Run it after a change to the training.

## License

MIT or Apache-2.0, whichever you prefer: [LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE).
