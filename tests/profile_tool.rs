// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tests of the `arioso-profile` tool, run as a program.
//! The tool connects to an engine that serves its profile from this test program.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::Path;
use std::process::{Command, Output, Stdio};

use arioso::{AudioEngine, Bank};

fn tool() -> Command {
    Command::new(env!("CARGO_BIN_EXE_arioso-profile"))
}

fn run(args: &[&str]) -> Output {
    tool().args(args).output().expect("the tool runs")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// An address where nothing listens.
/// It is an address that was just released.
fn nowhere() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().to_string()
}

#[test]
fn it_prints_the_profile_of_an_engine_once_with_the_names_its_banks_gave() {
    let engine = AudioEngine::without_output();
    let description = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/demo.ron");
    engine
        .load_bank(&Bank::from_description_file(description).unwrap())
        .unwrap();
    let address = engine.serve_profile("127.0.0.1:0").unwrap().to_string();

    let printed = run(&["--once", &address]);
    assert!(printed.status.success(), "{}", text(&printed.stderr));
    let printed = text(&printed.stdout);
    let lines: Vec<&str> = printed.lines().collect();
    // An engine that has nothing to play to.
    // When the engine is asked, the engine measures, but the engine has nothing to measure.
    assert_eq!(lines[0], "no buffer filled yet", "{printed}");
    assert_eq!(
        lines[1],
        "0 voices, 0 heard, 0 streamed; commands waiting: 0"
    );
    assert!(lines[2].starts_with("bus "), "{printed}");
    assert!(lines[3].starts_with("master "), "{printed}");
    for bus in ["  world ", "    creatures ", "  room "] {
        assert!(
            lines.iter().any(|line| line.starts_with(bus)),
            "no {bus:?} in:\n{printed}"
        );
    }
    // The parameter, with the value of the parameter.
    // Then an empty line, for whatever comes after.
    assert_eq!(lines[9], "parameter                  value", "{printed}");
    assert_eq!(lines[10], "depth                      0.000", "{printed}");
    assert_eq!(lines.len(), 12, "{printed}");
    assert_eq!(lines[11], "");
    // Under each bus, the tool lists the effects of the bus.
    // The effects are there, but it is not yet known if they take any time.
    assert!(lines[4].starts_with("  world "), "{printed}");
    assert!(lines[5].starts_with("    - filter "), "{printed}");
    assert!(lines[8].starts_with("    - reverb "), "{printed}");
    for effect in [lines[5], lines[8]] {
        assert!(effect.ends_with(" 0.00 %"), "{printed}");
        assert_eq!(effect.len(), lines[2].len(), "{printed}");
    }
    assert!(
        !printed.contains('\x1b'),
        "not a terminal: nothing to clear"
    );
}

#[test]
fn it_watches_an_engine_until_the_engine_goes_away() {
    let engine = AudioEngine::without_output();
    let address = engine.serve_profile("127.0.0.1:0").unwrap().to_string();
    let mut watching = tool()
        .arg(&address)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the tool runs");

    // The tool prints one profile after another, with a blank line between them.
    let mut printed = BufReader::new(watching.stdout.take().unwrap());
    let mut profiles = 0;
    let mut line = String::new();
    while profiles < 3 {
        line.clear();
        assert!(printed.read_line(&mut line).unwrap() > 0, "it stopped");
        // A program reads this output, and no person looks at it.
        // So the tool clears nothing.
        assert!(!line.contains('\x1b'), "{line:?}");
        profiles += usize::from(line.starts_with("master "));
    }

    engine.stop_serving_profile();
    let ended = watching.wait_with_output().expect("the tool ends");
    assert!(
        ended.status.success(),
        "the end of the engine is no failure"
    );
    assert_eq!(
        text(&ended.stderr),
        format!("the engine at {address} is gone\n")
    );
}

/// A file that belongs to this test only, and that does not exist yet.
fn file(name: &str) -> String {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_file(&path);
    path.to_string_lossy().into_owned()
}

#[test]
fn it_keeps_what_it_watches_in_a_file_and_says_what_that_comes_to() {
    let engine = AudioEngine::without_output();
    let description = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/demo.ron");
    engine
        .load_bank(&Bank::from_description_file(description).unwrap())
        .unwrap();
    let address = engine.serve_profile("127.0.0.1:0").unwrap().to_string();
    let kept = file("session.profiles");

    // The tool shows the profiles in the same way as without recording, and the tool keeps each profile when it arrives.
    let mut recording = tool()
        .args(["--record", &kept, &address])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the tool runs");
    let mut printed = BufReader::new(recording.stdout.take().unwrap());
    let mut profiles = 0;
    let mut line = String::new();
    while profiles < 3 {
        line.clear();
        assert!(printed.read_line(&mut line).unwrap() > 0, "it stopped");
        profiles += usize::from(line.starts_with("master "));
    }
    // If anything stopped the tool at this point, the file would already be a capture.
    // Each profile is in the file as soon as the profile arrives.
    let so_far = std::fs::read_to_string(&kept).unwrap();
    assert!(
        so_far.starts_with("arioso-profile-capture 1\nat "),
        "{so_far}"
    );
    assert!(so_far.matches("\nprofile ").count() >= 3);

    engine.stop_serving_profile();
    let ended = recording.wait_with_output().expect("the tool ends");
    assert!(ended.status.success());
    let said = text(&ended.stderr);
    let recorded = std::fs::read_to_string(&kept).unwrap();
    let count = recorded.matches("\nprofile ").count();
    assert!(count >= 3);
    assert_eq!(
        said,
        format!("the engine at {address} is gone\n{count} profiles kept in {kept}\n")
    );

    // The summary: one table like the table of a profile, for all the profiles together.
    let summed = run(&["--summary", &kept]);
    assert!(summed.status.success(), "{}", text(&summed.stderr));
    let summed = text(&summed.stdout);
    let lines: Vec<&str> = summed.lines().collect();
    assert!(
        lines[0].starts_with(&format!("{count} profiles over ")),
        "{summed}"
    );
    assert_eq!(
        lines[1],
        "0 to 0 voices, 0 heard at most, 0 streamed at most; commands waiting: 0 at most"
    );
    assert_eq!(
        lines[3],
        "master                         0      0          -          -"
    );
    for expected in [
        "  world ",
        "    - filter ",
        "    creatures ",
        "  room ",
        "    - reverb ",
    ] {
        assert!(
            lines.iter().any(|line| line.starts_with(expected)),
            "no {expected:?} in:\n{summed}"
        );
    }
    assert_eq!(
        lines[lines.len() - 2],
        "parameter                       from          to"
    );
    assert_eq!(
        lines[lines.len() - 1],
        "depth                          0.000       0.000"
    );

    // Then the profiles themselves, each one under the time at which it arrived, in the order in which they arrived.
    let replayed = run(&["--replay", &kept]);
    assert!(replayed.status.success(), "{}", text(&replayed.stderr));
    let replayed = text(&replayed.stdout);
    let times: Vec<f64> = replayed
        .lines()
        .filter_map(|line| line.strip_prefix("at ")?.strip_suffix(" s")?.parse().ok())
        .collect();
    assert_eq!(times.len(), count, "{replayed}");
    assert!(times.windows(2).all(|pair| pair[0] <= pair[1]), "{times:?}");
    assert_eq!(replayed.matches("\nmaster ").count(), count);
    assert_eq!(replayed.matches("\n    creatures ").count(), count);
}

#[test]
fn a_file_that_is_not_a_capture_or_cannot_be_written_is_said_to_be() {
    // The file does not exist, or the file is something else.
    let nowhere = file("no-such.profiles");
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let manifest = manifest.to_string_lossy();
    for mode in ["--summary", "--replay"] {
        let failed = run(&[mode, &nowhere]);
        assert!(!failed.status.success());
        assert_eq!(text(&failed.stdout), "");
        let said = text(&failed.stderr);
        assert!(
            said.starts_with(&format!("cannot read {nowhere}: ")),
            "{said}"
        );
        let failed = run(&[mode, &manifest]);
        assert!(!failed.status.success());
        let said = text(&failed.stderr);
        assert!(said.contains("not a capture of profiles"), "{said}");
    }
    // A capture that holds nothing is still a capture.
    let empty = file("empty.profiles");
    std::fs::write(&empty, "arioso-profile-capture 1\n").unwrap();
    let summed = run(&["--summary", &empty]);
    assert!(summed.status.success());
    assert_eq!(text(&summed.stdout), "no profile\n");
    let replayed = run(&["--replay", &empty]);
    assert!(replayed.status.success());
    assert_eq!(text(&replayed.stdout), "");

    // There is no place to keep the capture.
    // The tool says so, and the tool watches nothing.
    let engine = AudioEngine::without_output();
    let address = engine.serve_profile("127.0.0.1:0").unwrap().to_string();
    let nowhere = Path::new(env!("CARGO_TARGET_TMPDIR")).join("no/such/folder/x.profiles");
    let nowhere = nowhere.to_string_lossy();
    let failed = run(&["--record", &nowhere, &address]);
    assert!(!failed.status.success());
    assert_eq!(text(&failed.stdout), "");
    let said = text(&failed.stderr);
    assert!(
        said.starts_with(&format!("cannot write {nowhere}: ")),
        "{said}"
    );
}

#[test]
fn where_there_is_no_engine_it_says_so() {
    // There is nothing at all at this address.
    let address = nowhere();
    for args in [&[address.as_str()][..], &["--once", address.as_str()]] {
        let failed = run(args);
        assert!(!failed.status.success());
        assert_eq!(text(&failed.stdout), "");
        let said = text(&failed.stderr);
        let expected = format!("cannot connect to an engine at {address}: ");
        assert!(said.starts_with(&expected), "{said}");
    }

    // There is something at this address, but it is not an engine.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap().to_string();
    let other = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream.write_all(b"220 mail.example.org ESMTP\r\n").unwrap();
    });
    let failed = run(&["--once", &address]);
    other.join().unwrap();
    assert!(!failed.status.success());
    let said = text(&failed.stderr);
    assert!(said.contains("not a profile"), "{said}");

    // An engine that goes away before it sends anything.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap().to_string();
    let other = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream.write_all(b"arioso-profile 1\n").unwrap();
    });
    let failed = run(&[&address]);
    other.join().unwrap();
    assert!(!failed.status.success(), "it never showed anything");
    assert_eq!(text(&failed.stdout), "");
}

#[test]
fn asked_for_what_it_does_not_do_it_says_what_it_does() {
    let all = [
        &["--what"][..],
        &["--once", "--once"],
        &["a", "b"],
        &["--once", "a", "b"],
        &["-x"],
        &["--record"],
        &["--record", "--once"],
        &["--record", "a", "b", "c"],
        &["--record", "a", "--b"],
        &["--summary"],
        &["--summary", "a", "b"],
        &["--summary", "--replay"],
        &["--replay"],
        &["--replay", "a", "b"],
    ];
    for args in all {
        let refused = run(args);
        assert!(!refused.status.success(), "{args:?}");
        assert!(
            text(&refused.stderr).starts_with("usage: arioso-profile"),
            "{args:?}: {}",
            text(&refused.stderr)
        );
        assert_eq!(text(&refused.stdout), "");
    }
}
