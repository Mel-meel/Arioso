// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tests of the `arioso-bank` tool, run as a program.
//! A description goes in, and a bank that an engine loads comes out.
//! If the description has a mistake, the tool reports the mistake and the place of the mistake.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use arioso::{AudioEngine, Bank};

/// An empty folder that belongs to this test only.
fn folder(name: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_dir_all(&folder);
    fs::create_dir_all(&folder).expect("a folder to work in");
    folder
}

fn run(args: &[&Path]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_arioso-bank"))
        .args(args)
        .output()
        .expect("the tool runs")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[test]
fn the_example_description_makes_a_bank_that_loads() {
    let description = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/demo.ron");
    let bank = folder("demo").join("demo.bank");
    let made = run(&[&description, &bank]);
    assert!(made.status.success(), "{}", text(&made.stderr));
    assert!(
        text(&made.stdout).ends_with("3 sounds, 3 buses, 2 events, 1 parameter, 3 bindings\n"),
        "{}",
        text(&made.stdout)
    );

    // The file that the tool wrote is a bank, and an engine can understand this bank.
    let read = Bank::from_bytes(&fs::read(&bank).unwrap()).expect("a bank");
    assert_eq!(read, Bank::from_description_file(&description).unwrap());
    let engine = AudioEngine::without_output();
    engine.load_bank(&read).expect("a bank that loads");
    assert!(engine.find_event("call").is_some());
    assert!(engine.find_event("music").is_some());
    assert!(engine.find_bus("creatures").is_some());
    assert!(engine.find_parameter("depth").is_some());
    assert!(engine.open_stream("theme").is_some());

    // The tool also says what is in the bank.
    let listed = run(&[Path::new("--list"), &bank]);
    assert!(listed.status.success());
    let listed = text(&listed.stdout);
    for line in [
        "  sound \"theme\": Ogg Vorbis, 5254 bytes, streamed\n",
        "  bus \"creatures\": into \"world\", gain 1, 0 effect(s), 0 send(s)\n",
        "  parameter \"depth\": 0\n",
        "  event \"call\": [\"chirp\", \"sweep\"] on \"creatures\"\n",
        "  event \"music\": [\"theme\"] on the master\n",
        "  parameter \"depth\" drives FilterFrequency of effect 0 of bus \"world\"\n",
    ] {
        assert!(listed.contains(line), "no {line:?} in:\n{listed}");
    }
}

#[test]
fn a_mistake_is_reported_with_its_place_and_nothing_is_written() {
    let folder = folder("mistakes");
    let sound =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mono_8k_libvorbis_q2.ogg");
    fs::copy(sound, folder.join("chirp.ogg")).unwrap();
    let description = folder.join("game.ron");
    let bank = folder.join("game.bank");
    let attempt = |written: &str| {
        fs::write(&description, written).unwrap();
        let made = run(&[&description, &bank]);
        assert!(!made.status.success(), "accepted: {written}");
        assert!(!bank.exists(), "written all the same: {written}");
        assert_eq!(text(&made.stdout), "");
        text(&made.stderr)
    };
    let at = |place: &str| format!("{}:{place}: ", description.display());

    // A mistake in the text itself.
    // The tool reports the place as compilers do: file, line, column.
    let said = attempt("Bank(\n    events: [Event(name: \"e\", sounds: [], gian: 1.0)],\n)");
    assert!(said.starts_with(&at("2:43")), "{said}");
    assert!(said.contains("`gian` is not a field of `Event`"), "{said}");
    let said = attempt("Bank(sounds: [");
    assert!(said.starts_with(&at("1:15")), "{said}");
    // A file that does not exist.
    // The tool reports the place where the description names the file.
    let said = attempt("Bank(sounds: [\n  Sound(name: \"a\", file: \"nowhere.wav\"),\n])");
    assert!(said.starts_with(&at("2:26")), "{said}");
    assert!(said.contains("cannot read \"nowhere.wav\""), "{said}");

    // A mistake in what the text describes: a name that refers to nothing, or a sound that is not a sound.
    // The tool finds this mistake when it loads the bank, and reports the mistake without a place.
    let said = attempt(
        "Bank(sounds: [Sound(name: \"chirp\", file: \"chirp.ogg\")],\n\
         events: [Event(name: \"e\", sounds: [\"chrip\"])])",
    );
    assert_eq!(
        said,
        format!("{}: there is no \"chrip\"\n", description.display())
    );
    let said = attempt("Bank(sounds: [Sound(name: \"self\", file: \"game.ron\")])");
    assert!(
        said.contains("\"self\" is neither WAV nor Ogg Vorbis"),
        "{said}"
    );

    // When the description is correct, `--check` says so, and `--check` still writes nothing.
    fs::write(
        &description,
        "Bank(sounds: [Sound(name: \"chirp\", file: \"chirp.ogg\")],\n\
         events: [Event(name: \"e\", sounds: [\"chirp\"])])",
    )
    .unwrap();
    // Run the tool from the folder itself.
    // If the tool wrote anything, in any place that the tool chose, the test would find it in this folder.
    let checked = Command::new(env!("CARGO_BIN_EXE_arioso-bank"))
        .current_dir(&folder)
        .args(["--check", "game.ron"])
        .output()
        .expect("the tool runs");
    assert!(checked.status.success(), "{}", text(&checked.stderr));
    assert_eq!(
        text(&checked.stdout),
        "game.ron: 1 sound, 0 buses, 1 event, 0 parameters, 0 bindings\n"
    );
    let mut left: Vec<String> = fs::read_dir(&folder)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    left.sort();
    assert_eq!(left, ["chirp.ogg", "game.ron"]);
}

#[test]
fn asked_for_what_it_does_not_do_the_tool_says_what_it_does() {
    for args in [
        &[][..],
        &[Path::new("one")],
        &[Path::new("--list")],
        &[Path::new("--what"), Path::new("x")],
    ] {
        let run = run(args);
        assert!(!run.status.success());
        assert!(
            text(&run.stderr).starts_with("usage: arioso-bank"),
            "{}",
            text(&run.stderr)
        );
    }
    let missing = run(&[Path::new("no/such.ron"), Path::new("out.bank")]);
    assert!(!missing.status.success());
    assert!(text(&missing.stderr).starts_with("cannot read \"no/such.ron\""));
    let not_a_bank = run(&[
        Path::new("--list"),
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("Cargo.toml")
            .as_path(),
    ]);
    assert!(text(&not_a_bank.stderr).ends_with("not a sound bank\n"));
}
