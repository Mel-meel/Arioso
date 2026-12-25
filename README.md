# Arioso

`arioso` is an audio middleware for games.
It is written in Rust, and it does all of its work itself: file parsing, decoding, resampling and mixing are all in this crate.
The only dependency is [`cpal`](https://crates.io/crates/cpal), which the crate uses to reach the output device of the system.

The goal is an open-source audio middleware like Wwise or FMOD.
Today, the crate has the things that a game uses to talk to such a middleware: events, parameters and sound banks.
These things work on top of a real-time mixer with buses, effects and spatialization.
The crate also has what is needed to look at a game from outside while the game runs, and to tune the game.

The crate is young, and its version number shows this: 0.0.x.
With such a version number, the interface that programs use can change from any version to the next version.
The crate was run and listened to on Linux, through ALSA and PipeWire.
The other systems that `cpal` reaches should work, but the crate was not tested on them.

## What it does

- **Formats**: WAV (PCM of 8, 16, 24 or 32 bits and 32-bit float, mono or stereo) and Ogg Vorbis (any number of channels, mixed down to stereo).
  The crate has its own OGG demuxer and its own Vorbis decoder.
  On the reference files in `tests/fixtures`, the decoded output matches the output of `ffmpeg` and `libvorbis`, sample by sample.
- **Clips and streams**: the engine keeps short sounds decoded in memory.
  A background thread decodes long sounds while they play.
- **Any sample rate**: when a sound does not have the sample rate of the device, the engine resamples the sound (windowed sinc) before the mixer gets the sound.
- **Spatialization**: the engine does constant-power stereo panning, relative to the pose of a listener, and attenuation by distance.
  The attenuation has a minimum distance, a maximum distance, and a rule for how the sound gets quieter between the two distances: in an even way, in a squared way, or by half each time the distance doubles.
  The game can set the attenuation for every sound, for the sounds of one event, or for one sound.
  Distance can also make a sound duller, as air does: the high frequencies go away first.
  The thing that makes a sound has a size.
  This size is the minimum distance of the sound, or a size that the game gives separately from how loud the sound is.
  A listener inside this size hears the sound all around.
  The nearer the listener is to the middle, the less the sound is on one side.
  So when the thing that makes the sound goes through the listener, the sound moves from one side to the other side over the width of the thing, and not in one sudden step.
- **Pitch**: the engine can play any voice faster or slower, up to three octaves in each direction.
  The pitch moves smoothly from one value to the next value.
- **Fades**: a sound comes in or goes out over the time that the game gives.
  The fade uses equal power, so two pieces of music can cross with no drop of loudness between them.
  An event says how its own instances fade.
- **Ends of sounds**: the engine tells the game which sounds have ended since the last time it asked, and why.
  A sound can have played to its end, or it was stopped, or it was cut off for a sound that matters more, or it never played.
  So a game can say one line of a dialogue after another.
- **Any place in a sound**: a sound can start from its middle, and go to another place while it plays.
  So music goes on from the place where it was when the player comes back.
  This is exact to one frame, also for Ogg Vorbis that is decoded while it plays.
- **Loops with an introduction**: a sound plays its introduction one time, and then repeats only the part between two points, with no gap.
- **Progress of a sound**: the engine says how far a sound has come and how long it is, for subtitles, lips or the bar of a music player.
  This also works for music that is decoded while it plays, and for music that loops.
- **Buses**: the engine mixes sounds through a graph of sub-mixes ("music", "effects", ...).
  Each sub-mix is a bus and has its own gain.
  The buses are nested down to a master bus, and there are sends between buses.
- **Pause**: the game can put a bus on pause.
  Everything that plays into the bus then waits: the sounds, the fades, the streams and the tails of the effects.
  All of it continues later from the same place, and the other buses play on.
  So a game on pause stops the sounds of its world and keeps the sounds of its menu.
- **Effects**: each bus has a chain of effects, and the chain processes everything that is mixed into the bus.
  The effects are a filter (low-pass, high-pass, band-pass, notch, peak, shelves), a delay, a reverb, a compressor and a look-ahead limiter.
  An effect can also be your own code.
  The game can change the settings while the sound plays, at every frame if needed.
  The engine moves smoothly to each new setting.
- **Voice management**: one thousand sounds can play at the same time.
  Each bus limits how many of the sounds that play into the bus are heard (64 in total by default).
  A clip can limit how many times the clip is heard at the same time.
  When a limit is passed, the most important sounds are heard: the engine chooses by priority, then by loudness at the place of the listener, then the most recent sound.
  The other sounds continue to play in silence, at almost no cost.
  When there is room again, these sounds are heard again, from the point that they have reached.
- **Events**: the game says what happened ("a footstep, there"), and an event says how that sounds.
  The event picks one of several recordings at random, and never picks the same recording two times in a row.
  The event plays the recording with a gain and a pitch that vary, on the bus of the event, with the priority of the event, and with the event's own limit on instances.
  Music is an event like any other event: the sound of this event is decoded while it plays.
- **Game parameters**: parameters are numbers that the game keeps up to date (a speed, a depth).
  Through curves, the parameters control the gains of buses, the gain and the pitch of events, and the settings of effects.
- **Emitters**: a thing in the world that makes sound has one position for all its sounds.
  The thing also has its own values for the parameters: each vehicle has its own motor speed (revs).
- **Occlusion and obstruction**: the game says how much a sound is hidden from the listener: behind a wall, a door or a corner.
  The engine makes the sound quieter and duller by that amount, over a tenth of a second.
  A thing that is only in the way, in the same room, removes the sound that comes directly from the source, and keeps the sound that the room makes from it.
- **Sends**: a voice can send to a second bus, in addition to the bus that the voice plays into, as a bus can.
  An example is the reverberation of the room that the voice is in.
- **Doppler effect**: a sound that moves towards the listener is heard higher, and is heard lower after the sound has passed.
  The same is true when the listener moves towards the sound.
  The engine uses the velocities that the game gives to its emitters, its voices and its listener, and a speed of sound that the game can set (`doppler` says how strong the effect is).
  Only the movement of the sound and of the listener relative to each other counts.
  So a world that itself moves, at thirty kilometres per second around a sun, gives its velocities as they are in that world.
- **Sound banks**: a bank holds the recordings, the buses and their effects, the events, the parameters and the things that the parameters control, all in one file.
  Each of them has a name.
  The game loads the file and then uses the names.
  The format is the crate's own format, and this crate reads and writes it.
- **Banks described in text**: a person writes a bank by hand as a RON file, and the `arioso-bank` tool makes the bank from this file.
  The tool says what is wrong with a description, with the line and the column.
  The RON reader is also the crate's own.
- **Descriptions changed where they stand**: a tool can change a value of a description, add an item to one of its lists, remove an item, or put the items in another order (`Description`).
  The rest of the text stays as it was written, with its comments and its layout.
  So the file stays the file of the person who wrote it.
- **Without a device**: the program can play an engine itself, in place of a device (`AudioEngine::offline`, then `render`).
  This is useful to write the sound of a game to a file, or to test the output.
- **A device that comes and goes**: with no output device, the engine continues as it would with a device, but nobody hears it: sounds start, loop and end.
  When there is a device, the engine is heard from the point that it has reached.
  The engine lets go of a device that is unplugged while the program runs, that the system holds back, or that stops asking for sound.
  The engine then takes the next device, and the sound rises from silence over a fiftieth of a second.
- **A real-time-safe audio callback**: the audio callback takes no lock.
  The audio callback does not allocate memory and does not free memory.
  The audio callback is never the first to touch the memory that it works in.
- **Untrusted files**: a file that is cut short, damaged, or malformed on purpose gives an error (or silence).
  Such a file never causes a panic, never makes the program wait for ever, and never puts a NaN on the output.

- **Profiling**: when the program asks for it, the engine measures itself and prints the result as a table.
  The engine measures the time that the audio thread takes and how much of this time goes to each effect, the number of voices that exist and the number of voices that are heard, and how loud the output of each bus is.
  When the program asks for it, the engine also serves this information to the `arioso-profile` tool, which watches a game from outside while the game runs.
- **Tuning a game as it runs**: when the program asks for it, and only then, the engine accepts some values from outside the program: the gain of a bus, whether a bus is on pause, whether an effect is on, the settings of an effect, and the value of a parameter (`serve_tuning`, and a `Tuner` at the other end: `arioso-studio` has one).
  The engine also says what the settings of its effects are.
  Nothing else can be done to the engine in this way.
  The engine treats what it receives as data that a stranger could send.

A graphical tool, `arioso-studio`, grows together with this crate.
The tool is in its own repository, which is not published yet.
The tool opens the description of a bank, plays the events of the bank, moves the parameters of the bank, and shows what the engine does with them.
The tool also changes the description: the settings of its buses, its events and its parameters, which of them exist, and their names.

One thing is not done yet: reading a bank from disk part by part, when each part is needed, and not as a whole.

## Using it

```rust
use std::sync::Arc;
use arioso::{AudioEngine, Listener, Position, VoicePosition};

let engine = AudioEngine::new();
let clip = Arc::new(arioso::parse_wav(&std::fs::read("thud.wav")?)?);

// Once per frame: tell the engine where the listener is.
engine.set_listener(Listener::default());
// A sound ten units in front of the listener, at full gain.
let at = VoicePosition::Spatial(Position::new(10.0, 0.0, 0.0));
engine.play_one_shot(clip, at, 1.0);
```

`AudioEngine::new` never fails.
On a machine with no output device, the engine still runs, but nobody hears it.
The engine takes a device when one appears (`has_output_device` says whether a device is playing).
`AudioEngine::new` also does not wait for a long time.
The system can hold a device back: a sound server can keep a stream waiting until there is something to play the stream to.
The engine gives such a device five seconds to open.
After that, the engine continues without the device until the device opens, and says so in a warning.
To make an engine that mixes nothing at all, use `AudioEngine::without_output`.

A sound plays into the master bus, unless the game gives the sound another bus:

```rust
let music = engine.create_bus(BusId::MASTER)?;
// Give the bus a name, to find the bus later, and so that a sound bank can play into the bus.
// (Events and parameters get names in the same way.)
engine.name_bus(music, "music")?;
engine.play_stream_on(music, decoder, VoicePosition::Fixed, true, 1.0);
// Later: make everything on that bus quieter, down to one third.
engine.set_bus_gain(music, 0.33);
```

A bus can have effects, and the effects process everything that plays into the bus:

```rust
// On the master: no sound leaves the engine above the ceiling.
engine.add_effect(BusId::MASTER, Limiter::default())?;

// One room for the whole world: this bus holds only the reverberation.
// The other buses send to this bus.
let world = engine.create_bus(BusId::MASTER)?;
let room = engine.create_bus(BusId::MASTER)?;
engine.add_effect(room, Reverb { dry: 0.0, wet: 1.0, ..Reverb::default() })?;
engine.set_bus_send(world, room, 0.4)?;

// Under water, the sound of the world is muffled.
let muffle = engine.add_effect(world, Filter::low_pass(20_000.0))?;
engine.set_effect(muffle, Filter::low_pass(500.0))?;

// The game is on pause: the sounds of the world wait, and the sounds on the other buses play on.
engine.set_bus_paused(world, true);
// The game goes on: each sound of the world continues from the place where it stopped.
engine.set_bus_paused(world, false);
```

Start as many sounds as the game has.
Then say how many sounds can be heard, and which sounds are important:

```rust
// The engine never mixes more than 32 voices, and never more than 4 of them are footsteps.
engine.set_bus_voice_limit(BusId::MASTER, Some(32));
engine.set_bus_voice_limit(footsteps, Some(4));
// However fast the game starts this clip, the last three shots are heard.
engine.set_clip_voice_limit(&shot, Some(3));

// A line of dialogue is always heard, whatever else plays.
let line = Playback { priority: Priority::HIGHEST, ..Playback::default() };
engine.play_clip_with(clip, line);
```

Describe the sounds one time, separately from the logic of the game.
Then the game says what happens, and does not say what to play:

```rust
// A footstep: one of four recordings, a little quieter and a little higher or lower each time.
// Never more than four footsteps are heard at the same time.
let footstep = engine.create_event(Event {
    gain_variation: 0.3,
    pitch_variation: 1.5, // in semitones, up and down
    limit: Some(4),
    ..Event::new(recordings)
});
engine.post_event(footstep, VoicePosition::Spatial(at));

// How deep the camera is under water: the deeper the camera is, the more muffled the sound is.
let depth = engine.create_parameter(0.0);
let cutoff = Curve::new([(0.0, 20_000.0), (0.1, 2000.0), (1.0, 300.0)]);
engine.bind(depth, Target::Effect(muffle, Setting::FilterFrequency), cutoff)?;
engine.set_parameter(depth, 0.35); // the game does this at every frame

// Each car has a position, and has its own motor speed (revs).
let car = engine.create_emitter(Position::new(30.0, 0.0, 0.0));
engine.post_event_on(car, engine_sound);
engine.set_emitter_position(car, Position::new(31.0, 0.5, 0.0));
engine.set_emitter_parameter(car, revs, 0.6);
// The car also moves: the sound of its motor is heard to get lower when the car passes.
engine.set_emitter_velocity(car, Velocity::new(25.0, 12.0, 0.0));

// The car is in the next room, and the door is half open.
engine.set_emitter_occlusion(car, 0.5);
// Or the car is in this room, behind a pillar: the listener hears more of the sound of the room than of the direct sound.
engine.set_emitter_send(car, Some(VoiceSend::new(room, 0.4)));
engine.set_emitter_obstruction(car, 1.0);

// Set how far all sounds travel, and how muffled they become at that distance.
// Then make one sound that travels less far.
engine.set_attenuation(Attenuation::inverse(1.0, 80.0).with_far_cutoff(2000.0));
let whisper = engine.create_event(Event {
    attenuation: Some(Attenuation::linear(6.0)),
    ..Event::new(whispers)
});
```

Or keep all of that outside the program, in a sound bank.
A sound bank is a file that the game loads, and the game then uses the names in the file.

```rust
let bank = Bank::from_bytes(&std::fs::read("game.bank")?)?;
engine.load_bank(&bank)?;

let footstep = engine.find_event("footstep").expect("in the bank");
engine.post_event(footstep, VoicePosition::Spatial(at));
```

A text file describes a bank, and the tool that comes with the crate makes the bank:

```ron
// game.ron
Bank(
    sounds: [
        Sound(name: "step_1", file: "audio/step_1.wav"),
        Sound(name: "step_2", file: "audio/step_2.wav"),
        Sound(name: "theme", file: "audio/theme.ogg", streamed: true),
    ],
    buses: [
        Bus(name: "world", effects: [Filter(kind: LowPass, frequency: 20000.0)]),
        Bus(name: "footsteps", output: "world", voice_limit: 4),
    ],
    parameters: [Parameter(name: "depth", value: 0.0)],
    events: [
        Event(
            name: "footstep",
            sounds: ["step_1", "step_2"],
            bus: "footsteps",
            gain_variation: 0.3,
            pitch_variation: 1.5,
            limit: 4,
        ),
        // This event is decoded while it plays, because its sound says so.
        Event(name: "music", sounds: ["theme"], looping: true, fade_in: 2.0, fade_out: 4.0),
    ],
    bindings: [
        Binding(
            parameter: "depth",
            target: EffectSetting(bus: "world", effect: 0, setting: FilterFrequency),
            curve: [(0.0, 20000.0), (0.1, 2000.0), (1.0, 300.0)],
        ),
    ],
)
```

```sh
cargo run --release --bin arioso-bank -- game.ron game.bank   # make the bank
cargo run --release --bin arioso-bank -- --check game.ron     # only check the description
cargo run --release --bin arioso-bank -- --list game.bank     # list what is in the bank
```

The tool reports a mistake in the same way as a compiler does, and the tool writes nothing:

```text
game.ron:17:13: `gian` is not a field of `Event`, which has `name`, `sounds`, `bus`, `gain`, ...
```

`examples/demo.ron` is a description that you can start from.
The documentation of `Bank::from_description` has every field.

To see what the engine does while the game runs, make the game serve its profile, and watch the profile from a terminal:

```rust
// In a build for the people who make the game:
engine.serve_profile(DEFAULT_PROFILE_ADDRESS)?;
// Or use this, so that the engine can be tuned from outside and also watched.
// Anyone who can reach the address can do this, and only this machine can reach the address:
engine.serve_tuning(DEFAULT_PROFILE_ADDRESS)?;
```

```sh
cargo run --release --bin arioso-profile          # watch the game on this machine
cargo run --release --bin arioso-profile -- --once  # print the profile one time, as text
# Watch the game and keep the profiles in a file.
# Then show the summary of the session, and then the profiles one by one:
cargo run --release --bin arioso-profile -- --record session.profiles
cargo run --release --bin arioso-profile -- --summary session.profiles
cargo run --release --bin arioso-profile -- --replay session.profiles
```

```text
48000 Hz, buffers of 512 frames, 931 filled; mixing takes 1.9 % of the time, 3.4 % at worst
212 voices, 16 heard, 1 streamed; commands waiting: 0
bus                       gain  voices  heard       left      right  effects
master                    1.00       1      1    -6.2 dB    -5.8 dB        1
  - limiter                                                           0.08 %
  world                   0.50     200     12   -11.4 dB   -12.0 dB        2
    - filter                                                          0.02 %
    - compressor                                                      0.11 %
    footsteps             1.00      11      3   -19.7 dB   -21.3 dB        0
event                    playing
footstep                      11
```

The same information is available from inside the game, without serving anything: call `engine.set_profiling(true)`, then `engine.profile()`.
A profile describes one moment, and a `ProfileHistory` describes a period of time: the worst buffer of the last minute, the loudest level that a bus reached, and the cost of each effect on average and at most.

Positions and directions are the crate's own `Position` and `Direction`.
These types convert from arrays (`[x, y, z].into()`), so the crate does not force you to use a maths library.
The world can use any right-handed coordinate frame.
The `up` of the listener says which axis is up.

## Trying it

```sh
# A built-in hum that moves in a circle around the listener for eight seconds:
cargo run --release --example play
# A file, .ogg or .wav, with a gain if you give one:
cargo run --release --example play -- music.ogg 0.5
# Each effect, one after the other, on built-in sounds or on a file:
cargo run --release --example effects
cargo run --release --example effects -- music.ogg 0.5
# 200 sounds along a road, 16 heard at the same time, and a listener that walks along the road:
cargo run --release --example crowd
# One sound started 25 times per second, then limited to two at the same time:
cargo run --release --example burst
# Events and a parameter: footsteps and a hum that go under water and come back:
cargo run --release --example dive
# Music with an introduction and a loop: a pause, another place, and a dialogue whose lines follow each other:
cargo run --release --example music
# Two motors, one on the left and one on the right, each with its own motor speed (revs):
cargo run --release --example revs
# A car that drives past, with the Doppler effect and without the Doppler effect:
cargo run --release --example flyby
# A thing that hums in the next room, and a door that opens and closes.
# Then a thing that is in the way:
cargo run --release --example door
# A busy scene, and what the engine says it does, one time per second.
# Or see this all the time, from another terminal, with `arioso-profile`:
cargo run --release --example profile
# A sound bank that is written to a file, read back, and played by its names:
cargo run --release --example bank
```

`examples/vorbis_probe.rs` decodes an `.ogg` file to raw floats, so that you can compare the result with another decoder.

## Tests

```sh
cargo test
```

No test needs a sound card except if you wanna hear it (yeah, i know, i'm a genius).
`tests/vorbis_corruption.rs` decodes damaged streams.
`ARIOSO_VORBIS_CORRUPTION_ROUNDS=3000` runs a longer series of these tests.
`ARIOSO_BANK_CORRUPTION_ROUNDS=20000` runs a longer series of tests on damaged sound banks.
`tests/fixtures/generate.py` records how the reference files were made.

## License

The license is the [Mozilla Public License 2.0](LICENSE).
In short: you can use the crate in any program, open or closed.
If you change the files of this crate, you must publish these changes under the same license.

## Personnal note

Sure a powerfull agent can make it in few minutes. Anyway, Arioso is made with love.
